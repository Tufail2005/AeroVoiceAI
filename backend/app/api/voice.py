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
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select
from starlette.websockets import WebSocketState

from app.auth import AuthError, AuthenticatedUser, JWTVerifier
from app.config import Settings
from app.db.models import Agent, AgentTool, Document, Organization
from app.db.session import (
    DatabaseManager,
    set_transaction_identity,
    set_transaction_identity_and_agent,
)
from app.rate_limit import SlidingWindowLimiter, client_ip_key
from app.session_manager import (
    SessionLimitError,
    SessionManager,
    SessionShuttingDownError,
)
from app.voice.agent_config import AgentConfig
from app.voice.idle import IdleSessionTracker
from app.voice.metrics import SessionMetrics
from app.voice.telemetry import SessionTelemetryCollector, TelemetryTaskTracker
from app.voice.protocol import (
    AUDIO_FRAMING,
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_SAMPLE_RATE,
    PROTOCOL_VERSION,
    make_control_event,
)

logger = logging.getLogger(__name__)
router = APIRouter()

CLEANUP_TIMEOUT_SECONDS = 5.0
MAX_PENDING_AUTH_CONNECTIONS = 8
WS_POLICY_VIOLATION = 1008
WS_GOING_AWAY = 1001
WS_INTERNAL_ERROR = 1011
WS_TRY_AGAIN_LATER = 1013
WS_NORMAL_CLOSURE = 1000

_pending_auth_semaphore = asyncio.Semaphore(MAX_PENDING_AUTH_CONNECTIONS)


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
        # Release conversation history, tool memory, and cancel any pending TurnSense timer immediately.
        te = getattr(bundle, "tool_executor", None)
        wait_fn = getattr(te, "wait_for_pending_bookings", None)
        if callable(wait_fn):
            try:
                await wait_fn(timeout_seconds=timeout_seconds)
            except Exception:
                pass
        tm = getattr(bundle, "tool_memory", None)
        if tm is not None:
            try:
                tm.clear()
            except Exception:
                pass
        ts = getattr(bundle, "turnsense", None)
        if ts is not None:
            try:
                ts.reset()
            except Exception:
                pass
        try:
            bundle.context.set_messages([])
        except Exception:
            pass
    return pipeline_ms, provider_ms


async def _load_authorized_agent(
    db: DatabaseManager,
    user: AuthenticatedUser,
    agent_id: uuid.UUID,
) -> tuple[AgentConfig | None, str | None]:
    """Load an immutable snapshot of an active agent owned by ``user`` in a short transaction.

    Returns ``(agent_config, error_code)``. Always closes the DB session before returning
    so no connection or transaction is held during voice streaming.
    """
    if not db.is_configured:
        return None, "database_unavailable"

    session_factory = db.session_factory()
    async with session_factory() as session:
        async with session.begin():
            await set_transaction_identity(session, user.user_id)
            result = await session.execute(
                select(Agent)
                .join(Organization, Organization.id == Agent.organization_id)
                .where(Agent.id == agent_id, Organization.owner_id == user.user_id)
            )
            agent = result.scalar_one_or_none()
            if agent is None:
                return None, "agent_not_found"
            if not agent.is_active:
                return None, "agent_inactive"
            snapshot = AgentConfig(
                agent_id=str(agent.id),
                organization_id=str(agent.organization_id),
                name=agent.name,
                system_prompt=agent.system_prompt,
                greeting_message=agent.greeting_message,
                voice_id=agent.voice_id,
            )
    return snapshot, None


async def _load_session_bootstrap(
    db: DatabaseManager,
    user: AuthenticatedUser,
    agent_id: uuid.UUID,
    *,
    load_knowledge: bool = True,
    load_tools: bool = True,
) -> tuple[AgentConfig | None, bool, set[str], dict[str, float], str | None]:
    """Load agent snapshot, ready-doc flag, and enabled tools in ONE short DB transaction.

    Consolidates 3 sequential remote round-trip transactions (6+ RTTs) into 1 transaction.
    Always closes the DB session before returning so no connection is held during streaming.
    """
    timings: dict[str, float] = {}
    if not db.is_configured:
        return None, False, set(), timings, "database_unavailable"

    t_start = time.perf_counter()
    session_factory = db.session_factory()
    async with session_factory() as session:
        async with session.begin():
            t_id = time.perf_counter()
            timings["db_acquire_ms"] = round((t_id - t_start) * 1000.0, 2)
            await set_transaction_identity_and_agent(session, user.user_id, agent_id)
            t_agent = time.perf_counter()
            timings["identity_ms"] = round((t_agent - t_id) * 1000.0, 2)

            result = await session.execute(
                select(Agent)
                .join(Organization, Organization.id == Agent.organization_id)
                .where(Agent.id == agent_id, Organization.owner_id == user.user_id)
            )
            agent = result.scalar_one_or_none()
            t_after_agent = time.perf_counter()
            timings["agent_load_ms"] = round((t_after_agent - t_agent) * 1000.0, 2)
            if agent is None:
                return None, False, set(), timings, "agent_not_found"
            if not agent.is_active:
                return None, False, set(), timings, "agent_inactive"
            snapshot = AgentConfig(
                agent_id=str(agent.id),
                organization_id=str(agent.organization_id),
                name=agent.name,
                system_prompt=agent.system_prompt,
                greeting_message=agent.greeting_message,
                voice_id=agent.voice_id,
            )

            has_ready_docs = False
            if load_knowledge:
                t_k = time.perf_counter()
                doc_row = (
                    await session.execute(
                        select(Document.id)
                        .where(
                            Document.organization_id == agent.organization_id,
                            Document.agent_id == agent.id,
                            Document.status == "ready",
                        )
                        .limit(1)
                    )
                ).scalar_one_or_none()
                has_ready_docs = doc_row is not None
                timings["knowledge_config_ms"] = round((time.perf_counter() - t_k) * 1000.0, 2)

            enabled_tools: set[str] = set()
            if load_tools:
                t_tool = time.perf_counter()
                t_rows = (
                    await session.execute(
                        select(AgentTool.tool_name).where(
                            AgentTool.organization_id == agent.organization_id,
                            AgentTool.agent_id == agent.id,
                            AgentTool.enabled.is_(True),
                        )
                    )
                ).scalars().all()
                enabled_tools = set(t_rows)
                timings["tool_config_ms"] = round((time.perf_counter() - t_tool) * 1000.0, 2)

    timings["db_bootstrap_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
    return snapshot, has_ready_docs, enabled_tools, timings, None


async def _authenticate_websocket(
    websocket: WebSocket,
    settings: Settings,
    *,
    ws_accepted_at: float | None = None,
) -> tuple[AuthenticatedUser, AgentConfig, bool, set[str], dict[str, float]] | None:
    """Validate initial JSON auth frame, JWT, and agent bootstrap before allocating providers."""
    auth_started = ws_accepted_at if ws_accepted_at is not None else time.perf_counter()
    init_timings: dict[str, float] = {}
    try:
        async with asyncio.timeout(settings.ws_auth_timeout_seconds):
            message = await websocket.receive()
    except WebSocketDisconnect:
        return None
    except TimeoutError:
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="auth_timeout",
                message="Authentication timed out. Please reconnect.",
                retryable=True,
            ),
        )
        await _close_ws_safe(websocket, code=WS_POLICY_VIOLATION, reason="Auth timeout")
        return None

    init_timings["ws_accept_to_auth_ms"] = round((time.perf_counter() - auth_started) * 1000.0, 2)

    if message.get("type") == "websocket.disconnect":
        return None

    if message.get("bytes") is not None:
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="auth_required",
                message="Authentication is required before sending audio.",
                retryable=False,
            ),
        )
        await _close_ws_safe(websocket, code=WS_POLICY_VIOLATION, reason="Auth required")
        return None

    raw_text = message.get("text")
    if not isinstance(raw_text, str) or len(raw_text.encode("utf-8")) > settings.max_ws_message_bytes:
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="invalid_auth_message",
                message="Invalid authentication message.",
                retryable=False,
            ),
        )
        await _close_ws_safe(websocket, code=WS_POLICY_VIOLATION, reason="Invalid auth")
        return None

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="invalid_auth_message",
                message="Malformed authentication message.",
                retryable=False,
            ),
        )
        await _close_ws_safe(websocket, code=WS_POLICY_VIOLATION, reason="Invalid auth")
        return None

    if not isinstance(payload, dict) or payload.get("type") != "authenticate":
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="auth_required",
                message="First message must be an authenticate request.",
                retryable=False,
            ),
        )
        await _close_ws_safe(websocket, code=WS_POLICY_VIOLATION, reason="Auth required")
        return None

    access_token = payload.get("access_token")
    raw_agent_id = payload.get("agent_id")
    if not isinstance(access_token, str) or not access_token.strip():
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="invalid_token",
                message="Authentication token is required.",
                retryable=False,
            ),
        )
        await _close_ws_safe(websocket, code=WS_POLICY_VIOLATION, reason="Invalid token")
        return None

    if not isinstance(raw_agent_id, str):
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="invalid_agent_id",
                message="A valid agent_id UUID is required.",
                retryable=False,
            ),
        )
        await _close_ws_safe(websocket, code=WS_POLICY_VIOLATION, reason="Invalid agent_id")
        return None

    try:
        agent_id = uuid.UUID(raw_agent_id.strip())
    except ValueError:
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="invalid_agent_id",
                message="A valid agent_id UUID is required.",
                retryable=False,
            ),
        )
        await _close_ws_safe(websocket, code=WS_POLICY_VIOLATION, reason="Invalid agent_id")
        return None

    verifier: JWTVerifier = websocket.app.state.jwt_verifier
    t_jwt = time.perf_counter()
    try:
        user = await verifier.verify_token(access_token.strip())
    except AuthError as exc:
        logger.warning("ws_auth_rejected", extra={"reason": exc.code})
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code=exc.code,
                message=exc.message,
                retryable=exc.status_code == 503,
            ),
        )
        close_code = WS_INTERNAL_ERROR if exc.status_code == 503 else WS_POLICY_VIOLATION
        await _close_ws_safe(websocket, code=close_code, reason=exc.code)
        return None
    init_timings["jwt_verify_ms"] = round((time.perf_counter() - t_jwt) * 1000.0, 2)

    custom_loader: Callable[
        [DatabaseManager, AuthenticatedUser, uuid.UUID],
        Awaitable[tuple[AgentConfig | None, str | None]],
    ] | None = getattr(websocket.app.state, "agent_loader", None)
    db: DatabaseManager = websocket.app.state.db
    has_ready_docs = False
    enabled_tools: set[str] = set()
    try:
        if custom_loader is not None:
            agent_config, err_code = await custom_loader(db, user, agent_id)
        else:
            agent_config, has_ready_docs, enabled_tools, db_timings, err_code = (
                await _load_session_bootstrap(
                    db,
                    user,
                    agent_id,
                    load_knowledge=getattr(websocket.app.state, "retriever", None) is not None,
                    load_tools=True,
                )
            )
            init_timings.update(db_timings)
    except Exception as exc:
        logger.error("ws_agent_load_error", extra={"exception_type": type(exc).__name__})
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="database_unavailable",
                message="Unable to load agent configuration.",
                retryable=True,
            ),
        )
        await _close_ws_safe(websocket, code=WS_INTERNAL_ERROR, reason="Database error")
        return None

    if err_code is not None or agent_config is None:
        code = err_code or "agent_not_found"
        msg = {
            "database_unavailable": "Database is not configured.",
            "agent_not_found": "Agent not found or access denied.",
            "agent_inactive": "This agent is currently inactive. Activate it to start a conversation.",
        }.get(code, "Agent access denied.")
        close_code = WS_INTERNAL_ERROR if code == "database_unavailable" else WS_POLICY_VIOLATION
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code=code,
                message=msg,
                retryable=code == "database_unavailable",
            ),
        )
        await _close_ws_safe(websocket, code=close_code, reason=code)
        return None

    init_timings["auth_ms"] = round((time.perf_counter() - auth_started) * 1000.0, 2)
    return user, agent_config, has_ready_docs, enabled_tools, init_timings


@router.websocket("/ws")
async def voice_websocket(websocket: WebSocket) -> None:
    """Handle one authenticated bidirectional English voice session over WebSocket."""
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

    # Require secure transport outside local development/test.
    # Only trust X-Forwarded-Proto when deployed behind a configured reverse proxy.
    if settings.trust_proxy_headers:
        scheme = websocket.headers.get("x-forwarded-proto") or websocket.url.scheme
    else:
        scheme = websocket.url.scheme
    if settings.app_env in ("staging", "production") and scheme.lower() not in ("wss", "https"):
        logger.warning("ws_insecure_transport_rejected", extra={"scheme": scheme})
        await websocket.close(code=WS_POLICY_VIOLATION, reason="TLS required")
        return

    if _pending_auth_semaphore.locked():
        await websocket.close(code=WS_TRY_AGAIN_LATER, reason="Server busy")
        return

    ws_limiter: SlidingWindowLimiter | None = getattr(websocket.app.state, "ws_rate_limiter", None)
    if ws_limiter is not None:
        ws_ip = client_ip_key(
            websocket.client,
            headers=websocket.headers,
            trust_proxy_headers=settings.trust_proxy_headers,
        )
        allowed, _retry_after = ws_limiter.allow(ws_ip)
        if not allowed:
            logger.warning("ws_rate_limited")
            await websocket.close(code=WS_TRY_AGAIN_LATER, reason="Rate limited")
            return

    await websocket.accept()
    ws_accepted_at = time.perf_counter()

    async with _pending_auth_semaphore:
        auth_result = await _authenticate_websocket(
            websocket,
            settings,
            ws_accepted_at=ws_accepted_at,
        )
    if auth_result is None:
        return
    user, agent_config, bootstrapped_has_docs, bootstrapped_tools, init_timings = auth_result

    daily_limiter: SlidingWindowLimiter | None = getattr(
        websocket.app.state, "daily_voice_limiter", None
    )
    if daily_limiter is not None and settings.effective_daily_voice_limit > 0:
        # Check without consuming so rejected busy/unavailable/failed starts never burn quota.
        allowed, retry_after = daily_limiter.check(f"user:{user.user_id}")
        if not allowed:
            await _send_json_safe(
                websocket,
                make_control_event(
                    "error",
                    session_id="",
                    code="daily_quota_exceeded",
                    message="Daily voice session limit reached. Please try again later.",
                    retryable=True,
                    retry_after_seconds=retry_after,
                ),
            )
            await _close_ws_safe(websocket, code=WS_TRY_AGAIN_LATER, reason="Daily limit reached")
            return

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

    # Bidirectional admission control: avoid starting a voice call during active ingestion.
    coordinator = getattr(websocket.app.state, "ingestion_coordinator", None)
    if (
        settings.rag_defer_ingestion_during_call
        and coordinator is not None
        and getattr(coordinator, "is_busy", False)
    ):
        logger.info("ws_rejected_ingestion_active")
        await _send_json_safe(
            websocket,
            make_control_event(
                "error",
                session_id="",
                code="knowledge_ingestion_active",
                message="A document is currently being processed. Please wait a moment and try again.",
                retryable=True,
            ),
        )
        await _close_ws_safe(websocket, code=WS_TRY_AGAIN_LATER, reason="Ingestion active")
        return

    released_session_id: str | None = None
    try:
        async with manager.acquire(
            duration_seconds=settings.max_session_duration_seconds,
            enforce_duration=False,
            agent_id=agent_config.agent_id,
        ) as handle:
            session_id = handle.session_id
            released_session_id = session_id
            db_mgr_for_tel: DatabaseManager | None = getattr(websocket.app.state, "db", None)
            telemetry: SessionTelemetryCollector | None = None
            try:
                session_uuid = uuid.UUID(session_id)
                org_uuid_tel = uuid.UUID(agent_config.organization_id)
                agent_uuid_tel = uuid.UUID(agent_config.agent_id)
                if db_mgr_for_tel is not None and settings.enable_session_history and db_mgr_for_tel.is_configured:
                    telemetry = SessionTelemetryCollector(
                        session_id=session_uuid,
                        organization_id=org_uuid_tel,
                        agent_id=agent_uuid_tel,
                        user_id=user.user_id,
                        agent_name_snapshot=agent_config.name,
                        voice_id_snapshot=agent_config.voice_id,
                        db=db_mgr_for_tel,
                        enabled=settings.enable_session_history,
                        store_transcripts=settings.enable_transcript_storage,
                        queue_max_size=settings.telemetry_queue_max_size,
                        batch_size=settings.telemetry_batch_size,
                        flush_interval_seconds=settings.telemetry_flush_interval_seconds,
                        write_timeout_seconds=settings.telemetry_write_timeout_seconds,
                        max_retries=settings.telemetry_max_retries,
                    )
                    telemetry.record_init_metrics(init_timings)
                    telemetry.start()
            except ValueError:
                telemetry = None
            metrics = SessionMetrics(
                session_id=session_id,
                telemetry=telemetry,
                diagnostic_logs=settings.enable_diagnostic_logs,
            )
            metrics.log_event(
                "session_initialization_started",
                organization_id=agent_config.organization_id,
                agent_id=agent_config.agent_id,
                user_id=str(user.user_id),
                **init_timings,
            )
            bundle: Any = None
            end_reason = "completed"
            close_code = WS_NORMAL_CLOSURE
            end_requested = False
            greeting_sent = False
            background_tasks: set[asyncio.Task[Any]] = set()
            error_event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=16)
            idle_tracker = IdleSessionTracker(settings.idle_session_timeout_seconds)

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

            async def _wait_goodbye_and_end(goodbye_gen_id: int) -> None:
                nonlocal end_reason, end_requested
                # Bounded wait for generation-scoped goodbye playback completion.
                deadline = time.perf_counter() + 4.0
                while time.perf_counter() < deadline:
                    if end_requested:
                        return
                    rec = metrics.get_generation(goodbye_gen_id)
                    if rec is None or rec.state in ("completed", "cancelled", "interrupted", "failed"):
                        break
                    await asyncio.sleep(0.05)
                if end_requested:
                    return
                end_requested = True
                end_reason = "user_requested_end"
                if bundle is not None:
                    await bundle.task.cancel()

            def _on_termination_requested(goodbye_gen_id: int) -> None:
                if end_requested:
                    return
                t = asyncio.create_task(_wait_goodbye_and_end(goodbye_gen_id))
                background_tasks.add(t)
                t.add_done_callback(background_tasks.discard)

            try:
                pipeline_kwargs: dict[str, Any] = {
                    "websocket": websocket,
                    "session_id": session_id,
                    "settings": settings,
                    "agent_config": agent_config,
                    "metrics": metrics,
                    "on_serializer_error": _on_serializer_error,
                    "on_end_session": _on_end_session,
                }
                if pipeline_factory is _build_default_pipeline:
                    pipeline_kwargs["on_termination_requested"] = _on_termination_requested
                if pipeline_factory is _build_default_pipeline:
                    pipeline_kwargs["idle_tracker"] = idle_tracker
                retriever = getattr(websocket.app.state, "retriever", None)
                if retriever is not None and pipeline_factory is _build_default_pipeline:
                    pipeline_kwargs["retriever"] = retriever
                    pipeline_kwargs["user_id"] = user.user_id
                    pipeline_kwargs["has_ready_documents"] = bootstrapped_has_docs

                db_mgr: DatabaseManager | None = getattr(websocket.app.state, "db", None)
                from app.tools.appointment_simulator import get_appointment_simulator
                from app.tools.registry import normalize_enabled_tools

                effective_tools = normalize_enabled_tools(
                    bootstrapped_tools,
                    has_ready_documents=bootstrapped_has_docs,
                )
                if pipeline_factory is _build_default_pipeline and effective_tools:
                    try:
                        from app.tools.confirmation import SessionToolMemory
                        from app.tools.execution import ToolExecutor

                        org_uuid = uuid.UUID(agent_config.organization_id)
                        agent_uuid = uuid.UUID(agent_config.agent_id)
                        tool_mem = SessionToolMemory(
                            session_id=session_id,
                            user_id=str(user.user_id),
                            organization_id=agent_config.organization_id,
                            agent_id=agent_config.agent_id,
                            confirmation_ttl_seconds=settings.booking_confirmation_ttl_seconds,
                        )
                        app_sim = getattr(
                            websocket.app.state,
                            "appointment_simulator",
                            None,
                        ) or get_appointment_simulator()
                        pipeline_kwargs["tool_executor"] = ToolExecutor(
                            db=db_mgr if (db_mgr is not None and db_mgr.is_configured) else None,
                            user_id=user.user_id,
                            organization_id=org_uuid,
                            agent_id=agent_uuid,
                            enabled_tools=effective_tools,
                            memory=tool_mem,
                            metrics=metrics,
                            retriever=retriever,
                            has_ready_documents=bootstrapped_has_docs,
                            appointment_simulator=app_sim,
                            timezone_name=settings.business_timezone,
                            max_calls_per_turn=settings.tool_max_calls_per_turn,
                            tool_timeout_seconds=settings.tool_timeout_seconds,
                        )
                        pipeline_kwargs["enabled_tools"] = effective_tools
                    except Exception as exc:
                        logger.warning(
                            "ws_tool_load_failed",
                            extra={
                                "session_id": session_id,
                                "exception_type": type(exc).__name__,
                            },
                        )
                bundle = pipeline_factory(**pipeline_kwargs)
                pipeline_build_ms = metrics.mark_pipeline_built()
                # Charge daily voice quota only after admission and pipeline initialization succeed.
                if daily_limiter is not None and settings.effective_daily_voice_limit > 0:
                    allowed, retry_after = daily_limiter.allow(f"user:{user.user_id}")
                    if not allowed:
                        await _send_json_safe(
                            websocket,
                            make_control_event(
                                "error",
                                session_id=session_id,
                                code="daily_quota_exceeded",
                                message="Daily voice session limit reached. Please try again later.",
                                retryable=True,
                                retry_after_seconds=retry_after,
                            ),
                        )
                        end_reason = "daily_quota_exceeded"
                        close_code = WS_TRY_AGAIN_LATER
                        return
                err_task = asyncio.create_task(_drain_errors())
                background_tasks.add(err_task)

                @bundle.transport.event_handler("on_client_disconnected")
                async def _on_client_disconnected(_transport: Any, _ws: Any) -> None:
                    await bundle.task.cancel()

                from pipecat.frames.frames import OutputTransportMessageUrgentFrame

                post_auth_ready_ms = metrics.mark_session_ready()
                total_server_init_ms = round((time.perf_counter() - ws_accepted_at) * 1000.0, 2)
                if telemetry is not None:
                    telemetry.record_init_metrics(
                        {
                            "pipeline_build_ms": pipeline_build_ms,
                            "post_auth_ready_ms": post_auth_ready_ms,
                            "total_server_init_ms": total_server_init_ms,
                            "session_ready_ms": total_server_init_ms,
                        }
                    )
                    telemetry.mark_active()
                session_max_secs = int(settings.max_session_duration_seconds)
                session_expires_at_ms = int((time.time() + session_max_secs) * 1000)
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
                            turnsense_enabled=settings.enable_turnsense,
                            smart_turn_enabled=settings.enable_smart_turn,
                            agent_id=agent_config.agent_id,
                            agent_name=agent_config.name,
                            voice_id=agent_config.voice_id,
                            max_duration_seconds=session_max_secs,
                            session_expires_at_ms=session_expires_at_ms,
                        )
                    )
                )

                if agent_config.greeting_message and not greeting_sent:
                    greeting_sent = True
                    from app.voice.pipeline import queue_greeting_speech

                    await queue_greeting_speech(bundle, agent_config.greeting_message)

                async def _watch_idle() -> None:
                    nonlocal end_reason, end_requested
                    await idle_tracker.wait_until_idle()
                    if end_requested:
                        return
                    end_requested = True
                    end_reason = "idle_timeout"
                    metrics.log_event(
                        "session_idle_timeout",
                        idle_timeout_seconds=settings.idle_session_timeout_seconds,
                    )
                    metrics.log_event("session_failure_reason", reason="idle_timeout")
                    await _send_json_safe(
                        websocket,
                        make_control_event(
                            "error",
                            session_id=session_id,
                            code="idle_timeout",
                            message="Session ended due to inactivity. You can reconnect anytime.",
                            retryable=True,
                        ),
                    )
                    if bundle is not None:
                        await bundle.task.cancel()

                idle_task: asyncio.Task[None] | None = None
                if idle_tracker.enabled:
                    idle_task = asyncio.create_task(_watch_idle(), name=f"idle-{session_id}")
                    background_tasks.add(idle_task)
                    idle_task.add_done_callback(background_tasks.discard)

                async def _watch_duration_warning() -> None:
                    warn_lead = 30
                    delay = settings.max_session_duration_seconds - warn_lead
                    if delay <= 0:
                        return
                    try:
                        await asyncio.sleep(delay)
                    except asyncio.CancelledError:
                        return
                    if end_requested:
                        return
                    metrics.log_event(
                        "session_duration_warning",
                        remaining_seconds=warn_lead,
                    )
                    await _send_json_safe(
                        websocket,
                        make_control_event(
                            "session_duration_warning",
                            session_id=session_id,
                            remaining_seconds=warn_lead,
                        ),
                    )

                warning_task: asyncio.Task[None] | None = None
                if settings.max_session_duration_seconds > 30:
                    warning_task = asyncio.create_task(
                        _watch_duration_warning(), name=f"durwarn-{session_id}"
                    )
                    background_tasks.add(warning_task)
                    warning_task.add_done_callback(background_tasks.discard)

                # Reset idle timer right before entering the active run loop so
                # initialization latency never eats into the user's idle window.
                idle_tracker.record_user_activity()
                try:
                    async with asyncio.timeout(settings.max_session_duration_seconds):
                        await bundle.runner.run(bundle.task)
                finally:
                    if idle_task is not None and not idle_task.done():
                        idle_task.cancel()
                        await asyncio.gather(idle_task, return_exceptions=True)
                    if warning_task is not None and not warning_task.done():
                        warning_task.cancel()
                        await asyncio.gather(warning_task, return_exceptions=True)
            except WebSocketDisconnect:
                end_reason = "client_disconnected"
            except TimeoutError:
                end_reason = "max_duration_reached"
                metrics.log_event("session_expiration_started", reason="max_duration_reached")
                metrics.log_event("session_end_reason", reason="max_duration_reached")
                metrics.log_event("session_failure_reason", reason="session_timeout")
                # Invalidate any unexecuted pending booking/cancellation approvals while
                # preserving already-executing authorized writes (awaited in cleanup).
                tm_exp = getattr(bundle, "tool_memory", None)
                if tm_exp is not None:
                    tm_exp.clear_pending_booking("expired")
                    tm_exp.clear_pending_cancellation("expired")
                await _send_json_safe(
                    websocket,
                    make_control_event(
                        "error",
                        session_id=session_id,
                        code="session_timeout",
                        message="Session duration limit reached. You can start a new call anytime.",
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
                if getattr(bundle, "audio_diagnostics", None) is not None:
                    metrics.log_event(
                        "audio_diagnostics_summary",
                        **bundle.audio_diagnostics.summary(),
                    )
                metrics.mark_cleanup_completed(
                    pipeline_shutdown_duration_ms=pipeline_ms,
                    provider_cleanup_duration_ms=provider_ms,
                )
                # Release capacity after cleanup completes and before sending session_end
                # so immediate reconnects never see server_busy.
                await manager.release(session_id)

                # Schedule bounded telemetry persistence independently so slow DB writes
                # never block session_end or client disconnect.
                history_status = "disabled"
                if telemetry is not None:
                    history_status = "pending"
                    tracker: TelemetryTaskTracker | None = getattr(
                        websocket.app.state, "telemetry_tracker", None
                    )
                    if tracker is not None:
                        scheduled = tracker.schedule(
                            session_id=session_id,
                            telemetry=telemetry,
                            end_reason=end_reason,
                            metrics=metrics,
                            timeout_seconds=settings.telemetry_write_timeout_seconds + 2.0,
                        )
                        if scheduled is None:
                            history_status = "disabled"
                    else:
                        history_status = "unavailable"

                if cancelled_during_cleanup is None:
                    await _send_json_safe(
                        websocket,
                        make_control_event(
                            "session_end",
                            session_id=session_id,
                            reason=end_reason,
                            history_status=history_status,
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
