"""WebSocket voice endpoint (WS /ws) for AeroVoiceAI Milestone 1.2.

Rejection & close semantics:
- Before accept:
  - Missing, ``null``, malformed, or unauthorized ``Origin`` -> calls
    ``websocket.close(code=1008, reason="Origin not allowed")``. Under Starlette/Uvicorn,
    closing before ``accept()`` surfaces to HTTP/WS clients as a handshake rejection
    (HTTP ``403 Forbidden``) rather than an established WebSocket close frame.
    Starlette's in-process ``TestClient`` surfaces it as ``WebSocketDisconnect(code=1008)``.
- After accept (so the client receives a structured JSON ``error`` frame):
  - Missing provider credentials -> ``error`` (``provider_unavailable``) + close ``1011``.
  - Server busy (``SessionLimitError``) -> ``error`` (``server_busy``) + close ``1013``.
  - Shutting down (``SessionShuttingDownError``) -> ``error`` (``server_shutting_down``) + close ``1001``.
  - Session timeout -> ``error`` (``session_timeout``) + ``session_end`` (``reason="timeout"``) + close ``1000``.
  - Provider / pipeline error -> ``error`` (sanitized) + ``session_end`` (``reason="error"``) + close ``1011``.

Note: Origin validation is browser CSRF defense only, NOT user authentication.
Authentication is scheduled for Milestone 2.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.config import Settings
from app.session_manager import (
    SessionLimitError,
    SessionManager,
    SessionShuttingDownError,
)
from app.voice.metrics import SessionMetrics
from app.voice.serializer import (
    AUDIO_FRAMING,
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_SAMPLE_RATE,
    PROTOCOL_VERSION,
    make_control_event,
)

logger = logging.getLogger(__name__)
router = APIRouter()

CLEANUP_TIMEOUT_SECONDS = 5.0
WS_POLICY_VIOLATION = 1008
WS_GOING_AWAY = 1001
WS_INTERNAL_ERROR = 1011
WS_TRY_AGAIN_LATER = 1013
WS_NORMAL_CLOSURE = 1000


async def _send_json_safe(websocket: WebSocket, payload: dict[str, Any]) -> None:
    if websocket.client_state != WebSocketState.CONNECTED:
        return
    try:
        await websocket.send_text(json.dumps(payload, separators=(",", ":")))
    except Exception:
        pass


async def _close_ws_safe(websocket: WebSocket, code: int = WS_NORMAL_CLOSURE, reason: str = "") -> None:
    if websocket.client_state == WebSocketState.DISCONNECTED:
        return
    try:
        await websocket.close(code=code, reason=reason)
    except Exception:
        pass


def classify_provider_error(
    exc: BaseException,
    *,
    component: str | None = None,
) -> tuple[str, str, bool]:
    """Map an exception into ``(code, safe_message, retryable)``.

    Never includes credentials, headers, raw provider bodies, or tracebacks.
    """
    if isinstance(exc, TimeoutError):
        return (
            "provider_timeout" if component else "session_timeout",
            "The voice service timed out. Please try again."
            if component
            else "Session duration limit reached.",
            bool(component),
        )
    if isinstance(exc, asyncio.CancelledError):
        return ("connection_lost", "Session cancelled.", True)

    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)

    exc_name = type(exc).__name__.lower()
    raw_msg = str(exc).lower()

    if status in (401, 403) or "auth" in exc_name or "unauthorized" in raw_msg or "invalid api key" in raw_msg:
        return (
            "provider_authentication_failed",
            "Voice service authentication failed. Please contact support.",
            False,
        )
    if status == 429 or "ratelimit" in exc_name or "rate limit" in raw_msg or "quota" in raw_msg:
        return (
            "provider_rate_limited",
            "The voice service is temporarily rate limited. Please try again shortly.",
            True,
        )
    if "timeout" in exc_name or "timed out" in raw_msg:
        return (
            "provider_timeout",
            "The voice service timed out. Please try again.",
            True,
        )
    if isinstance(exc, (ConnectionError, OSError)) or (isinstance(status, int) and status >= 500):
        if component == "stt":
            return ("stt_unavailable", "Speech recognition is temporarily unavailable.", True)
        if component == "llm":
            return ("llm_unavailable", "The response service is temporarily unavailable.", True)
        if component == "tts":
            return ("tts_unavailable", "Speech synthesis is temporarily unavailable.", True)
        return (
            "provider_unavailable",
            "The voice service is temporarily unavailable.",
            True,
        )
    if component == "stt":
        return ("stt_unavailable", "Speech recognition is temporarily unavailable.", True)
    if component == "llm":
        return ("llm_unavailable", "The response service is temporarily unavailable.", True)
    if component == "tts":
        return ("tts_unavailable", "Speech synthesis is temporarily unavailable.", True)
    return ("pipeline_error", "Voice pipeline error.", False)


def sanitize_error_message(exc: BaseException, default: str = "Voice pipeline error.") -> str:
    """Return a safe, generic error message without credentials or provider bodies."""
    if isinstance(exc, TimeoutError):
        return "Session duration limit reached."
    if isinstance(exc, asyncio.CancelledError):
        return "Session cancelled."
    _, safe_message, _ = classify_provider_error(exc)
    return safe_message if safe_message != "Voice pipeline error." else default


def _build_default_pipeline(**kwargs: Any) -> Any:
    """Lazy import wrapper so GET /health does not import Pipecat or providers."""
    from app.voice.pipeline import build_voice_pipeline

    return build_voice_pipeline(**kwargs)


async def _cleanup_bundle(
    bundle: Any,
    background_tasks: set[asyncio.Task[Any]],
    *,
    timeout_seconds: float = CLEANUP_TIMEOUT_SECONDS,
) -> tuple[float, float]:
    """Idempotently cancel the pipeline task, close providers, and clear context.

    Returns ``(pipeline_shutdown_duration_ms, provider_cleanup_duration_ms)``.
    """
    for task in list(background_tasks):
        if not task.done():
            task.cancel()
    if background_tasks:
        await asyncio.gather(*background_tasks, return_exceptions=True)
        background_tasks.clear()

    if bundle is None:
        return 0.0, 0.0

    pipeline_ms = 0.0
    provider_ms = 0.0
    try:
        async with asyncio.timeout(timeout_seconds):
            pipeline_start = time.perf_counter()
            try:
                await bundle.task.cancel()
            except Exception as exc:
                logger.warning(
                    "pipeline_cancel_error",
                    extra={
                        "session_id": bundle.session_id,
                        "exception_type": type(exc).__name__,
                    },
                )
            pipeline_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)

            provider_start = time.perf_counter()
            # Best-effort explicit close on any provider/client objects that expose it.
            for label, component in (("stt", bundle.stt), ("llm", bundle.llm), ("tts", bundle.tts)):
                comp_start = time.perf_counter()
                closed_method: str | None = None
                had_error = False
                for method_name in ("_disconnect", "close"):
                    method = getattr(component, method_name, None)
                    if callable(method):
                        closed_method = method_name
                        try:
                            result = method()
                            if asyncio.iscoroutine(result):
                                await result
                        except Exception:
                            had_error = True
                        break
                if closed_method is not None:
                    logger.info(
                        "provider_disconnected",
                        extra={
                            "session_id": bundle.session_id,
                            "provider": label,
                            "had_error": had_error,
                            "duration_ms": round((time.perf_counter() - comp_start) * 1000.0, 2),
                        },
                    )
            provider_ms = round((time.perf_counter() - provider_start) * 1000.0, 2)
    except TimeoutError:
        logger.warning(
            "pipeline_cleanup_timeout",
            extra={
                "session_id": bundle.session_id,
                "timeout_seconds": timeout_seconds,
            },
        )
    finally:
        # Release conversation history from RAM immediately.
        try:
            bundle.context.set_messages([])
        except Exception:
            pass
    return pipeline_ms, provider_ms


@router.websocket("/ws")
async def voice_websocket(websocket: WebSocket) -> None:
    """Handle one bidirectional English voice session over WebSocket."""
    settings: Settings = websocket.app.state.settings
    manager: SessionManager = websocket.app.state.session_manager
    pipeline_factory: Callable[..., Any] = getattr(
        websocket.app.state, "voice_pipeline_factory", _build_default_pipeline
    )

    origin = websocket.headers.get("origin")
    if not settings.is_origin_allowed(origin):
        logger.warning("ws_origin_rejected", extra={"has_origin": bool(origin)})
        await websocket.close(code=WS_POLICY_VIOLATION, reason="Origin not allowed")
        return

    await websocket.accept()

    try:
        settings.validate_provider_credentials()
    except ValueError:
        logger.warning("ws_provider_credentials_missing")
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="provider_unavailable",
                message="Voice provider credentials are not configured.",
                retryable=False,
            ),
        )
        await _close_ws_safe(websocket, code=WS_INTERNAL_ERROR, reason="Provider unavailable")
        return

    released_session_id: str | None = None
    try:
        async with manager.acquire(
            duration_seconds=settings.max_session_duration_seconds,
            enforce_duration=False,
        ) as handle:
            session_id = handle.session_id
            released_session_id = session_id
            metrics = SessionMetrics(session_id=session_id)
            metrics.log_event("session_initialization_started")
            bundle: Any = None
            end_reason = "completed"
            close_code = WS_NORMAL_CLOSURE
            end_requested = False
            background_tasks: set[asyncio.Task[Any]] = set()
            error_event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=16)

            def _on_serializer_error(code: str, message: str) -> None:
                event = make_control_event(
                    "error",
                    session_id=session_id,
                    code=code,
                    message=message,
                    retryable=False,
                )
                try:
                    error_event_queue.put_nowait(event)
                except asyncio.QueueFull:
                    pass

            async def _drain_errors() -> None:
                while True:
                    event = await error_event_queue.get()
                    try:
                        if bundle is not None:
                            from pipecat.frames.frames import OutputTransportMessageUrgentFrame

                            await bundle.task.queue_frame(
                                OutputTransportMessageUrgentFrame(message=event)
                            )
                        else:
                            await _send_json_safe(websocket, event)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        break

            def _on_end_session() -> None:
                nonlocal end_reason, end_requested
                if end_requested:
                    return
                end_requested = True
                end_reason = "client_ended"
                if bundle is not None:
                    t = asyncio.create_task(bundle.task.cancel())
                    background_tasks.add(t)
                    t.add_done_callback(background_tasks.discard)

            try:
                bundle = pipeline_factory(
                    websocket=websocket,
                    session_id=session_id,
                    settings=settings,
                    metrics=metrics,
                    on_serializer_error=_on_serializer_error,
                    on_end_session=_on_end_session,
                )
                metrics.mark_pipeline_built()
                err_task = asyncio.create_task(_drain_errors())
                background_tasks.add(err_task)

                @bundle.transport.event_handler("on_client_disconnected")
                async def _on_client_disconnected(_transport: Any, _ws: Any) -> None:
                    await bundle.task.cancel()

                from pipecat.frames.frames import OutputTransportMessageUrgentFrame

                metrics.mark_session_ready()
                await bundle.task.queue_frame(
                    OutputTransportMessageUrgentFrame(
                        message=make_control_event(
                            "session_ready",
                            session_id=session_id,
                            protocol_version=PROTOCOL_VERSION,
                            audio_framing=AUDIO_FRAMING,
                            audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
                            audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
                            interruption_enabled=settings.enable_interruption,
                        )
                    )
                )

                async with asyncio.timeout(settings.max_session_duration_seconds):
                    await bundle.runner.run(bundle.task)
            except WebSocketDisconnect:
                end_reason = "client_disconnected"
            except TimeoutError:
                end_reason = "timeout"
                metrics.log_event("session_failure_reason", reason="session_timeout")
                await _send_json_safe(
                    websocket,
                    make_control_event(
                        "error",
                        session_id=session_id,
                        code="session_timeout",
                        message="Session duration limit reached.",
                        retryable=False,
                    ),
                )
            except asyncio.CancelledError:
                end_reason = "cancelled"
                raise
            except Exception as exc:
                end_reason = "error"
                close_code = WS_INTERNAL_ERROR
                err_code, err_msg, retryable = classify_provider_error(exc)
                metrics.log_event(
                    "provider_failure",
                    error_code=err_code,
                    retryable=retryable,
                    exception_type=type(exc).__name__,
                )
                metrics.log_event("session_failure_reason", reason=err_code)
                logger.error(
                    "ws_pipeline_error",
                    extra={
                        "session_id": session_id,
                        "error_code": err_code,
                        "retryable": retryable,
                        "exception_type": type(exc).__name__,
                    },
                )
                await _send_json_safe(
                    websocket,
                    make_control_event(
                        "error",
                        session_id=session_id,
                        code=err_code,
                        message=err_msg,
                        retryable=retryable,
                    ),
                )
            finally:
                metrics.mark_cleanup_started()
                cancelled_during_cleanup: asyncio.CancelledError | None = None
                try:
                    pipeline_ms, provider_ms = await _cleanup_bundle(bundle, background_tasks)
                except asyncio.CancelledError as exc:
                    cancelled_during_cleanup = exc
                    pipeline_ms, provider_ms = await _cleanup_bundle(bundle, background_tasks)
                metrics.mark_cleanup_completed(
                    pipeline_shutdown_duration_ms=pipeline_ms,
                    provider_cleanup_duration_ms=provider_ms,
                )
                # Release capacity only after cleanup completes, but before notifying
                # the client with session_end so immediate reconnects never see server_busy.
                await manager.release(session_id)
                if cancelled_during_cleanup is None:
                    await _send_json_safe(
                        websocket,
                        make_control_event(
                            "session_end",
                            session_id=session_id,
                            reason=end_reason,
                        ),
                    )
                    await _close_ws_safe(websocket, code=close_code, reason=end_reason)
                else:
                    raise cancelled_during_cleanup
        if released_session_id is not None:
            logger.info(
                "session_capacity_released",
                extra={
                    "session_id": released_session_id,
                    "active_sessions": manager.active_sessions,
                },
            )
    except SessionLimitError:
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="server_busy",
                message="Another voice session is already active. Please try again later.",
                retryable=True,
            ),
        )
        await _close_ws_safe(websocket, code=WS_TRY_AGAIN_LATER, reason="Server busy")
    except SessionShuttingDownError:
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="server_shutting_down",
                message="Server is shutting down.",
                retryable=True,
            ),
        )
        await _close_ws_safe(websocket, code=WS_GOING_AWAY, reason="Shutting down")
