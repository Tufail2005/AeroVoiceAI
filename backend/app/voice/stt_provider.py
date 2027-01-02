"""Configurable streaming STT provider service with Gemini Live Transcribe primary and Deepgram fallback.

Uses the already-installed ``websockets`` library for the official Gemini Live API
WebSocket protocol (``gemini-transcribe-live-1``, ``VERBATIM`` mode, ``en-IN``)
with zero new runtime dependencies.

Guarantees:
- Only ONE provider receives live microphone audio at a time (never dual-streams).
- Bounded outbound audio queue (~1 s) with drop-oldest backpressure.
- Cancellation-safe cleanup on disconnect, error, or timeout.
- Duplicate final-transcript suppression per session.
- Never treats interim transcripts as booking approvals.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
import unicodedata
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.stt_service import STTService
from pipecat.services.settings import STTSettings
from pipecat.utils.time import time_now_iso8601

from app.config import Settings
from app.voice.agent_config import AgentConfig
from app.voice.protocol import AUDIO_CHANNELS, AUDIO_IN_SAMPLE_RATE, make_control_event

logger = logging.getLogger(__name__)

GEMINI_LIVE_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

# Bounded queue: 50 × 20 ms frames = ~1.0 second (~32 KB of PCM16).
MAX_OUTBOUND_AUDIO_QUEUE = 50
# Deduplicate identical final transcripts arriving within this window.
FINAL_DEDUP_WINDOW_SECONDS = 1.5
# Post-VAD grace window before nudging Gemini Live STT with audioStreamEnd.
DEFAULT_POST_VAD_FLUSH_DELAY_MS = 650
# Minimum gap between provider status events for the same state.
DEFAULT_FALLBACK_REPEAT_PROMPT = (
    "Sorry, I switched speech recognition briefly. Could you repeat what you just said?"
)

_VOCAB_STOPWORDS = frozenset(
    {
        "The", "This", "That", "These", "Those", "When", "Where", "What", "Which",
        "Who", "How", "Why", "Your", "Our", "Their", "Please", "Never", "Always",
        "Only", "Also", "Keep", "Use", "Ask", "Avoid", "Treat", "Give", "Make",
        "Agent", "Platform", "Business", "English", "India", "Indian", "You", "Are",
        "For", "With", "From", "Into", "About", "After", "Before", "Could", "Would",
        "Should", "Must", "Will", "Shall", "Can", "May", "Have", "Has", "Had",
        "Does", "Did", "Not", "Yes", "No", "All", "Any", "Some", "More", "Most",
        "First", "Second", "Third", "One", "Two", "Three", "Short", "Long",
    }
)
_VOCAB_STOPWORDS_LOWER = frozenset(w.lower() for w in _VOCAB_STOPWORDS)

_DENTAL_TOOLS = frozenset({"check_appointment_availability", "prepare_appointment_booking"})
_DENTAL_VOCAB = (
    "appointment",
    "consultation",
    "dental cleaning",
    "root canal",
    "dental crown",
    "orthodontics",
    "cavity",
    "toothache",
    "X-ray",
    "reschedule",
)

_REAL_ESTATE_TOOLS = frozenset(
    {"search_properties", "get_property_details", "check_property_availability"}
)
_REAL_ESTATE_VOCAB = (
    "BHK",
    "carpet area",
    "apartment",
    "security deposit",
    "furnished",
    "lakh",
    "crore",
    "rupees",
    "INR",
    "parking",
)


def build_business_vocabulary(
    agent_config: AgentConfig | None,
    *,
    business_name: str | None = None,
    enabled_tools: set[str] | None = None,
    extra_terms: list[str] | None = None,
    max_terms: int = 64,
    max_total_chars: int | None = None,
) -> list[str]:
    """Build a bounded, tenant-scoped business vocabulary list.

    Sources are strictly limited to authorized, non-private structured fields:
    agent name, explicit business name, explicit ``extra_terms``, and generic
    domain vocabulary for enabled tool families (dental vs real estate strictly
    isolated). Never extracts raw system prompt instructions, document excerpts,
    secrets, or customer names.
    """
    if max_terms <= 0 or (max_total_chars is not None and max_total_chars <= 0):
        return []

    terms: list[str] = []
    seen: set[str] = set()
    total_chars = 0

    def _add(raw_term: str) -> None:
        nonlocal total_chars
        normalized = unicodedata.normalize("NFC", raw_term or "")
        normalized = re.sub(r"[,;\r\n\t]+", " ", normalized)
        cleaned = " ".join(normalized.strip().split())
        if len(cleaned) < 2 or len(cleaned) > 40:
            return
        key = cleaned.lower()
        if key in _VOCAB_STOPWORDS_LOWER or key in seen or len(terms) >= max_terms:
            return
        if max_total_chars is not None and total_chars + len(cleaned) > max_total_chars:
            return
        seen.add(key)
        terms.append(cleaned)
        total_chars += len(cleaned)

    if agent_config is not None and agent_config.name:
        _add(agent_config.name)
    if business_name:
        _add(business_name)
    if extra_terms:
        for item in extra_terms:
            if isinstance(item, str):
                _add(item)

    if enabled_tools:
        if enabled_tools & _DENTAL_TOOLS:
            for term in _DENTAL_VOCAB:
                _add(term)
        if enabled_tools & _REAL_ESTATE_TOOLS:
            for term in _REAL_ESTATE_VOCAB:
                _add(term)

    return terms


def build_agent_vocabulary(
    agent_config: AgentConfig | None,
    *,
    business_name: str | None = None,
    enabled_tools: set[str] | None = None,
    extra_terms: list[str] | None = None,
    max_terms: int = 64,
) -> list[str]:
    """Compatibility wrapper around ``build_business_vocabulary``."""
    return build_business_vocabulary(
        agent_config,
        business_name=business_name,
        enabled_tools=enabled_tools,
        extra_terms=extra_terms,
        max_terms=max_terms,
    )


def build_deepgram_keyterms(
    agent_config: AgentConfig | None,
    *,
    enabled_tools: set[str] | None = None,
    extra_terms: list[str] | None = None,
    max_terms: int = 40,
    max_total_chars: int = 450,
) -> list[str]:
    """Build a bounded, tenant-scoped Deepgram Nova-3 ``keyterm`` list."""
    return build_business_vocabulary(
        agent_config,
        enabled_tools=enabled_tools,
        extra_terms=extra_terms,
        max_terms=max_terms,
        max_total_chars=max_total_chars,
    )


def classify_stt_error(exc: BaseException) -> tuple[str, bool]:
    """Return ``(sanitized_code, retryable_for_fallback)`` without leaking secrets."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "provider_timeout", True
    if isinstance(exc, InvalidStatus):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            return "provider_authentication_failed", True
        if status == 429:
            return "provider_rate_limited", True
        return f"provider_http_{status or 'error'}", True
    if isinstance(exc, ConnectionClosed):
        code = getattr(exc, "code", None)
        msg = str(getattr(exc, "reason", "") or "").lower()
        if code in (1008, 4001, 4003) or "auth" in msg or "api key" in msg:
            return "provider_authentication_failed", True
        if "quota" in msg or "rate" in msg or "429" in msg:
            return "provider_rate_limited", True
        if "expire" in msg or "limit" in msg or "duration" in msg or code == 1001:
            return "session_expired", True
        return "connection_closed", True
    if isinstance(exc, (ConnectionError, OSError)):
        return "connection_failed", True
    msg = str(exc).lower()
    if "429" in msg or "quota" in msg or "rate limit" in msg:
        return "provider_rate_limited", True
    if "401" in msg or "403" in msg or "unauthorized" in msg or "api key" in msg:
        return "provider_authentication_failed", True
    if "timeout" in msg or "timed out" in msg:
        return "provider_timeout", True
    return "stream_terminated", True


@dataclass(slots=True)
class GeminiSTTSettings(STTSettings):
    """Typed settings for ``GeminiLiveSTTService``."""

    mode: Literal["VERBATIM", "SMART"] = "VERBATIM"
    custom_vocabulary: list[str] = field(default_factory=list)


class GeminiLiveSTTService(STTService):
    """Lightweight Pipecat-compatible streaming STT client for ``gemini-transcribe-live-1``."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-transcribe-live-1",
        language: str = "en-IN",
        mode: Literal["VERBATIM", "SMART"] = "VERBATIM",
        custom_vocabulary: list[str] | None = None,
        sample_rate: int = AUDIO_IN_SAMPLE_RATE,
        connect_timeout_seconds: float = 8.0,
        audio_queue_max_frames: int = MAX_OUTBOUND_AUDIO_QUEUE,
        ws_url: str = GEMINI_LIVE_WS_URL,
        on_fatal_error: Callable[[str, BaseException | None], Any] | None = None,
        on_connect: Callable[[], Any] | None = None,
        ws_connect: Callable[..., Any] | None = None,
        post_vad_flush_delay_ms: int = DEFAULT_POST_VAD_FLUSH_DELAY_MS,
        session_metrics: Any = None,
        ttfs_p99_latency: float | None = None,
        **kwargs: Any,
    ) -> None:
        settings = GeminiSTTSettings(
            model=model,
            language=language,
            mode=mode,
            custom_vocabulary=list(custom_vocabulary or []),
        )
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError(f"Gemini STT sample_rate must be positive, got {sample_rate!r}")
        if not isinstance(audio_queue_max_frames, int) or audio_queue_max_frames < 1:
            raise ValueError(f"audio_queue_max_frames must be positive, got {audio_queue_max_frames!r}")
        super().__init__(
            sample_rate=sample_rate,
            settings=settings,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._api_key = api_key
        self._model = model
        self._language = language
        self._mode: Literal["VERBATIM", "SMART"] = mode
        self._custom_vocabulary = list(custom_vocabulary or [])
        self._connect_timeout_seconds = connect_timeout_seconds
        self._audio_queue_max_frames = audio_queue_max_frames
        self._ws_url = ws_url
        self._on_fatal_error = on_fatal_error
        self._on_connect = on_connect
        self._ws_connect = ws_connect or websockets.connect
        self._post_vad_flush_delay_ms = max(0, int(post_vad_flush_delay_ms))
        self._session_metrics = session_metrics

        self._ws: Any = None
        self._audio_queue: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue(
            maxsize=audio_queue_max_frames
        )
        self._send_task: asyncio.Task[None] | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._post_vad_flush_task: asyncio.Task[None] | None = None
        self._post_vad_flush_sent_for_utterance = False
        self._post_vad_flush_count = 0
        self._closed = False
        self._connected = False
        self._had_error = False
        self._dropped_audio_frames = 0
        self._queue_overflow_events = 0
        self._queue_peak_frames = 0
        self._oldest_queued_audio_ms = 0.0
        self._frames_received = 0
        self._frames_transmitted = 0
        self._sender_delay_max_ms = 0.0
        self._connect_started_at: float | None = None
        self._connection_ms: float | None = None
        self._provider_ready_ms: float | None = None
        self._first_audio_sent_ms: float | None = None
        self._disconnect_reason: str | None = None
        self._final_segment_count = 0
        self._duplicate_final_count = 0
        self._empty_event_count = 0
        self._last_interim_text = ""
        self._last_final_text = ""
        self._last_final_at = 0.0
        self._active_utterance_open = False
        self._mime_type = f"audio/pcm;rate={sample_rate}"

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed

    @property
    def has_active_utterance(self) -> bool:
        return self._active_utterance_open

    @property
    def dropped_audio_frames(self) -> int:
        return self._dropped_audio_frames

    @property
    def audio_queue_size(self) -> int:
        return self._audio_queue.qsize()

    @property
    def disconnect_reason(self) -> str | None:
        return self._disconnect_reason

    def stt_snapshot(self) -> dict[str, Any]:
        """Return sanitized runtime telemetry for this Gemini STT connection."""
        return {
            "stt_provider_connection_ms": self._connection_ms,
            "stt_provider_ready_ms": self._provider_ready_ms,
            "stt_first_audio_sent_ms": self._first_audio_sent_ms,
            "stt_audio_frames_received": self._frames_received,
            "stt_audio_frames_transmitted": self._frames_transmitted,
            "stt_audio_frames_dropped": self._dropped_audio_frames,
            "stt_queue_overflow_events": self._queue_overflow_events,
            "stt_queue_depth": self._audio_queue.qsize(),
            "stt_queue_peak_frames": self._queue_peak_frames,
            "stt_queue_oldest_audio_ms": round(self._oldest_queued_audio_ms, 2),
            "stt_sender_delay_max_ms": round(self._sender_delay_max_ms, 2),
            "stt_final_segment_count": self._final_segment_count,
            "stt_duplicate_final_count": self._duplicate_final_count,
            "stt_empty_event_count": self._empty_event_count,
            "stt_post_vad_flush_count": self._post_vad_flush_count,
            "stt_provider_disconnect_reason": self._disconnect_reason,
        }

    def _cancel_post_vad_flush(self) -> None:
        task = self._post_vad_flush_task
        self._post_vad_flush_task = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def notify_vad_started(self) -> None:
        """Cancel any pending post-VAD finalization nudge when user speech resumes."""
        self._cancel_post_vad_flush()
        self._post_vad_flush_sent_for_utterance = False

    def notify_vad_stopped(self, *, turn_id: int | None = None) -> None:
        """Schedule a single debounced audioStreamEnd nudge after VAD speech stop."""
        if (
            self._closed
            or not self._connected
            or self._ws is None
            or self._post_vad_flush_sent_for_utterance
            or self._post_vad_flush_delay_ms <= 0
        ):
            return
        self._cancel_post_vad_flush()
        delay_secs = self._post_vad_flush_delay_ms / 1000.0
        self._post_vad_flush_task = asyncio.create_task(
            self._run_post_vad_flush(delay_secs, turn_id=turn_id)
        )

    async def _run_post_vad_flush(self, delay_secs: float, *, turn_id: int | None = None) -> None:
        try:
            await asyncio.sleep(delay_secs)
            ws = self._ws
            if (
                self._closed
                or not self._connected
                or ws is None
                or self._post_vad_flush_sent_for_utterance
            ):
                return
            has_interim = bool(self._last_interim_text or self._active_utterance_open)
            if not has_interim:
                return
            # Guard before awaiting send so concurrent triggers can never double-send.
            self._post_vad_flush_sent_for_utterance = True
            await asyncio.wait_for(
                ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}})),
                timeout=1.0,
            )
            self._post_vad_flush_count += 1
            if self._session_metrics is not None:
                log_fn = getattr(self._session_metrics, "log_event", None)
                if callable(log_fn):
                    log_fn(
                        "stt_post_vad_flush_sent",
                        turn_id=turn_id,
                        has_interim=has_interim,
                        delay_ms=self._post_vad_flush_delay_ms,
                    )
            else:
                logger.info(
                    "stt_post_vad_flush_sent",
                    extra={
                        "turn_id": turn_id,
                        "has_interim": has_interim,
                        "delay_ms": self._post_vad_flush_delay_ms,
                    },
                )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            # Keep session WebSocket open on transient nudge errors.
            logger.warning(
                "stt_post_vad_flush_failed",
                extra={"turn_id": turn_id, "error_type": type(exc).__name__},
            )
        finally:
            if self._post_vad_flush_task is asyncio.current_task():
                self._post_vad_flush_task = None

    def reset_utterance_dedup(self) -> None:
        """Reset duplicate suppression when a new user speech turn begins.

        Prevents suppressing legitimate identical consecutive utterances (e.g. "Yes."
        followed immediately by "Yes." in the next turn) within the dedup window.
        """
        self._last_final_text = ""
        self._last_final_at = 0.0

    def _build_setup_payload(self) -> dict[str, Any]:
        model_name = self._model if self._model.startswith("models/") else f"models/{self._model}"
        iat: dict[str, Any] = {"mode": self._mode}
        if self._language and self._language.strip():
            iat["languageCodes"] = [self._language.strip()]
        if self._custom_vocabulary:
            iat["customVocabulary"] = self._custom_vocabulary
        return {
            "setup": {
                "model": model_name,
                "generationConfig": {"responseModalities": ["TEXT"]},
                "inputAudioTranscription": iat,
            }
        }

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._closed = False
        self._had_error = False
        await self._connect()

    async def _connect(self) -> None:
        if self._closed or self._connected:
            return
        headers = {"x-goog-api-key": self._api_key}
        self._connect_started_at = time.monotonic()
        try:
            self._ws = await asyncio.wait_for(
                self._ws_connect(
                    self._ws_url,
                    additional_headers=headers,
                    open_timeout=self._connect_timeout_seconds,
                    close_timeout=3.0,
                    max_size=1024 * 1024,
                ),
                timeout=self._connect_timeout_seconds + 1.0,
            )
            self._connection_ms = round((time.monotonic() - self._connect_started_at) * 1000.0, 2)
            await self._ws.send(json.dumps(self._build_setup_payload()))
            raw = await asyncio.wait_for(
                self._ws.recv(),
                timeout=self._connect_timeout_seconds,
            )
            data = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
            if not isinstance(data, dict) or "setupComplete" not in data:
                raise ConnectionError("Unexpected Gemini setup response.")
            self._provider_ready_ms = round((time.monotonic() - self._connect_started_at) * 1000.0, 2)
            self._connected = True
            self._send_task = asyncio.create_task(self._sender_loop())
            self._recv_task = asyncio.create_task(self._receiver_loop())
            if self._on_connect is not None:
                res = self._on_connect()
                if asyncio.iscoroutine(res):
                    await res
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._handle_fatal(exc)

    async def _handle_fatal(self, exc: BaseException | None, *, code: str | None = None) -> None:
        if self._closed or self._had_error:
            return
        self._had_error = True
        self._connected = False
        err_code = code or (classify_stt_error(exc)[0] if exc is not None else "stream_terminated")
        self._disconnect_reason = err_code
        logger.warning(
            "gemini_stt_error",
            extra={"provider": "gemini", "model": self._model, "reason": err_code},
        )
        await self._close_ws_only()
        if self._on_fatal_error is not None:
            res = self._on_fatal_error(err_code, exc)
            if asyncio.iscoroutine(res):
                await res

    async def _sender_loop(self) -> None:
        try:
            while not self._closed and self._ws is not None:
                enqueued_at, chunk = await self._audio_queue.get()
                if not chunk or self._closed or self._ws is None:
                    continue
                age_ms = max(0.0, (time.monotonic() - enqueued_at) * 1000.0)
                if age_ms > self._oldest_queued_audio_ms:
                    self._oldest_queued_audio_ms = age_ms
                if age_ms > self._sender_delay_max_ms:
                    self._sender_delay_max_ms = age_ms
                payload = {
                    "realtimeInput": {
                        "audio": {
                            "data": base64.b64encode(chunk).decode("ascii"),
                            "mimeType": self._mime_type,
                        }
                    }
                }
                await self._ws.send(json.dumps(payload))
                self._frames_transmitted += 1
                if self._first_audio_sent_ms is None and self._connect_started_at is not None:
                    self._first_audio_sent_ms = round(
                        (time.monotonic() - self._connect_started_at) * 1000.0, 2
                    )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            await self._handle_fatal(exc)

    async def _receiver_loop(self) -> None:
        try:
            while not self._closed and self._ws is not None:
                raw = await self._ws.recv()
                if self._closed:
                    return
                await self._handle_server_message(raw)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            await self._handle_fatal(exc)

    async def _handle_server_message(self, raw: str | bytes) -> None:
        try:
            msg = json.loads(raw) if isinstance(raw, (str, bytes)) else None
        except Exception:
            return
        if not isinstance(msg, dict):
            return

        if "error" in msg:
            err_obj = msg.get("error") or {}
            status = err_obj.get("code") if isinstance(err_obj, dict) else None
            if status == 429:
                code = "provider_rate_limited"
            elif status in (401, 403):
                code = "provider_authentication_failed"
            else:
                code = "provider_error"
            await self._handle_fatal(None, code=code)
            return

        if "goAway" in msg:
            await self._handle_fatal(None, code="session_expired")
            return

        sc = msg.get("serverContent")
        if not isinstance(sc, dict):
            return

        interim = sc.get("interimInputTranscription")
        if isinstance(interim, dict):
            text = interim.get("text")
            if isinstance(text, str) and text.strip():
                cleaned = text.strip()
                if cleaned != self._last_interim_text:
                    self._last_interim_text = cleaned
                    self._active_utterance_open = True
                    await self.push_frame(
                        InterimTranscriptionFrame(
                            text=cleaned,
                            user_id=self._user_id,
                            timestamp=time_now_iso8601(),
                        )
                    )

        final = sc.get("inputTranscription")
        if isinstance(final, dict):
            text = final.get("text")
            if isinstance(text, str) and text.strip():
                cleaned = text.strip()
                now = time.monotonic()
                self._cancel_post_vad_flush()
                self._post_vad_flush_sent_for_utterance = False
                self._last_interim_text = ""
                self._active_utterance_open = False
                if (
                    cleaned == self._last_final_text
                    and (now - self._last_final_at) < FINAL_DEDUP_WINDOW_SECONDS
                ):
                    self._duplicate_final_count += 1
                    return
                self._final_segment_count += 1
                self._last_final_text = cleaned
                self._last_final_at = now
                await self.push_frame(
                    TranscriptionFrame(
                        text=cleaned,
                        user_id=self._user_id,
                        timestamp=time_now_iso8601(),
                        language=self._language or None,  # type: ignore[arg-type]
                    )
                )
            else:
                self._empty_event_count += 1

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if self._closed or not audio:
            return
        self._frames_received += 1
        # Buffer up to audio_queue_max_frames while connecting so initial
        # speech frames are not silently lost during provider initialization.
        if self._audio_queue.full():
            self._queue_overflow_events += 1
            try:
                old_ts, _ = self._audio_queue.get_nowait()
                dropped_age_ms = max(0.0, (time.monotonic() - old_ts) * 1000.0)
                if dropped_age_ms > self._oldest_queued_audio_ms:
                    self._oldest_queued_audio_ms = dropped_age_ms
                self._dropped_audio_frames += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._audio_queue.put_nowait((time.monotonic(), audio))
            qsize = self._audio_queue.qsize()
            if qsize > self._queue_peak_frames:
                self._queue_peak_frames = qsize
        except asyncio.QueueFull:
            self._queue_overflow_events += 1
            self._dropped_audio_frames += 1
        return
        yield  # pragma: no cover — keeps method an async generator for Pipecat.

    async def _close_ws_only(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def _disconnect(self) -> None:
        self._closed = True
        self._connected = False
        self._cancel_post_vad_flush()
        current = asyncio.current_task()
        for task_attr in ("_send_task", "_recv_task"):
            task: asyncio.Task[None] | None = getattr(self, task_attr, None)
            setattr(self, task_attr, None)
            if task is not None and not task.done() and task is not current:
                task.cancel()
                try:
                    await asyncio.gather(task, return_exceptions=True)
                except Exception:
                    pass
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        await self._close_ws_only()
        self._active_utterance_open = False

    async def cleanup(self) -> None:
        await self._disconnect()
        await super().cleanup()

    async def stop(self, frame: EndFrame) -> None:
        # Send audioStreamEnd only once during graceful session shutdown.
        ws = self._ws
        if ws is not None and self._connected and not self._closed:
            try:
                await asyncio.wait_for(
                    ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}})),
                    timeout=1.0,
                )
            except Exception:
                pass
        if self._disconnect_reason is None:
            self._disconnect_reason = "session_end"
        await self._disconnect()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame) -> None:
        if self._disconnect_reason is None:
            self._disconnect_reason = "cancelled"
        await self._disconnect()
        await super().cancel(frame)


class ResilientSTTService(STTService):
    """Single-active-provider STT wrapper with safe Gemini → Deepgram fallback.

    Routes live audio exclusively to the active provider (never dual-streams).
    Emits sanitized ``provider_status`` control frames on startup and fallback.
    """

    def __init__(
        self,
        *,
        session_id: str,
        primary_provider: Literal["gemini", "deepgram"],
        primary_model: str,
        fallback_enabled: bool = True,
        gemini_factory: Callable[[Callable[[str, BaseException | None], Any]], STTService] | None = None,
        deepgram_factory: Callable[[], STTService],
        fallback_model: str = "nova-3",
        primary_language: str | None = None,
        fallback_language: str | None = None,
        sample_rate: int = AUDIO_IN_SAMPLE_RATE,
        session_metrics: Any = None,
        ttfs_p99_latency: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            settings=STTSettings(model=primary_model, language=None),
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._session_id = session_id
        self._primary_provider = primary_provider
        self._primary_model = primary_model
        self._fallback_enabled = fallback_enabled
        self._gemini_factory = gemini_factory
        self._deepgram_factory = deepgram_factory
        self._fallback_model = fallback_model
        self._primary_language = primary_language
        self._fallback_language = fallback_language
        self._session_metrics = session_metrics

        self._active: STTService | None = None
        self._active_provider: str = primary_provider
        self._active_model: str = primary_model
        self._active_language: str | None = primary_language
        self._fallback_active = False
        self._fallback_reason: str | None = None
        self._fallback_duration_ms: float | None = None
        self._processor_setup: FrameProcessorSetup | None = None
        self._start_frame: StartFrame | None = None
        self._switch_lock = asyncio.Lock()
        self._closed = False
        self._switched_mid_utterance = False
        self._init_error_emitted = False
        self._sample_rate_logged = False
        self._starting_child = False

    @property
    def effective_provider(self) -> str:
        return self._active_provider

    @property
    def effective_model(self) -> str:
        return self._active_model

    @property
    def effective_language(self) -> str | None:
        return self._active_language

    @property
    def fallback_active(self) -> bool:
        return self._fallback_active

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    @property
    def fallback_duration_ms(self) -> float | None:
        return self._fallback_duration_ms

    @property
    def switched_mid_utterance(self) -> bool:
        return self._switched_mid_utterance

    @property
    def dropped_audio_frames(self) -> int:
        active = self._active
        return int(getattr(active, "dropped_audio_frames", 0)) if active is not None else 0

    @property
    def audio_queue_size(self) -> int:
        active = self._active
        return int(getattr(active, "audio_queue_size", 0)) if active is not None else 0

    def stt_snapshot(self) -> dict[str, Any]:
        """Return sanitized telemetry for the currently active STT provider."""
        snap: dict[str, Any] = {
            "stt_provider_requested": self._primary_provider,
            "stt_provider_active": self._active_provider,
            "stt_model_active": self._active_model,
            "stt_language_active": self._active_language,
            "stt_fallback_active": self._fallback_active,
            "stt_fallback_reason": self._fallback_reason,
            "stt_fallback_duration_ms": self._fallback_duration_ms,
        }
        active = self._active
        fn = getattr(active, "stt_snapshot", None)
        if callable(fn):
            snap.update(fn())
        return snap

    def reset_utterance_dedup(self) -> None:
        active = self._active
        fn = getattr(active, "reset_utterance_dedup", None)
        if callable(fn):
            fn()

    def notify_vad_started(self) -> None:
        active = self._active
        fn = getattr(active, "notify_vad_started", None)
        if callable(fn):
            fn()

    def notify_vad_stopped(self, *, turn_id: int | None = None) -> None:
        active = self._active
        fn = getattr(active, "notify_vad_stopped", None)
        if callable(fn):
            fn(turn_id=turn_id)

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "component": "stt",
            "provider": self._active_provider,
            "model": self._active_model,
            "language": self._active_language,
            "status": "fallback" if self._fallback_active else "active",
            "fallback_active": self._fallback_active,
            "reason": self._fallback_reason,
        }

    async def _emit_status(self, *, status: str, reason: str | None = None, recoverable: bool = True) -> None:
        payload = make_control_event(
            "provider_status",
            session_id=self._session_id,
            component="stt",
            provider=self._active_provider,
            model=self._active_model,
            language=self._active_language,
            status=status,
            fallback_active=self._fallback_active,
            reason=reason,
            recoverable=recoverable,
        )
        await self.push_frame(OutputTransportMessageUrgentFrame(message=payload))
        if self._session_metrics is not None:
            self._session_metrics.log_event(
                "stt_provider_status",
                stt_provider_requested=self._primary_provider,
                stt_provider_active=self._active_provider,
                stt_provider=self._active_provider,
                stt_model=self._active_model,
                stt_language=self._active_language,
                status=status,
                fallback_active=self._fallback_active,
                stt_fallback_reason=self._fallback_reason,
                stt_fallback_duration_ms=self._fallback_duration_ms,
                reason=reason,
            )

    def _wire_child(self, child: STTService) -> None:
        # Forward child-pushed frames directly downstream through this processor.
        # Reject any late frame from a retired/stale provider after fallback.
        parent = self

        async def _forward_push(
            frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
        ) -> None:
            if isinstance(frame, StartFrame):
                return
            if parent._closed or child is not parent._active:
                return
            await parent.push_frame(frame, direction)

        child.push_frame = _forward_push  # type: ignore[method-assign]

    async def _emit_fatal_init_error(self, message: str, exc: Exception | None = None) -> None:
        if self._init_error_emitted:
            return
        self._init_error_emitted = True
        logger.error(
            "stt_initialization_error",
            extra={
                "session_id": self._session_id,
                "provider": self._active_provider,
                "model": self._active_model,
                "reason": message,
            },
        )
        await self._emit_status(status="unavailable", reason="stt_init_failed", recoverable=False)
        await self.push_error(message, exception=exc, force_treat_as_permanent=True)

    def _validate_sample_rates(
        self, child: STTService, *, input_rate: int | None = None
    ) -> str | None:
        if self.sample_rate <= 0 or self.send_sample_rate <= 0:
            return (
                f"STT wrapper sample rate is uninitialized "
                f"(sample_rate={self.sample_rate}, send_sample_rate={self.send_sample_rate})."
            )
        if child.sample_rate <= 0 or child.send_sample_rate <= 0:
            return (
                f"Active STT provider '{self._active_provider}' sample rate is uninitialized "
                f"(sample_rate={child.sample_rate}, send_sample_rate={child.send_sample_rate})."
            )
        if input_rate is not None and input_rate <= 0:
            return f"Invalid microphone input sample rate: {input_rate}."
        return None

    async def _cleanup_child(self, child: STTService | None) -> None:
        if child is None:
            return
        disc = getattr(child, "_disconnect", None)
        if callable(disc):
            try:
                res = disc()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass
        try:
            await child.cleanup()
        except Exception:
            pass

    async def _initialize_child(self, child: STTService, frame: StartFrame) -> None:
        if self._processor_setup is None:
            raise RuntimeError("ResilientSTTService started before setup() completed.")
        self._wire_child(child)
        await child.setup(self._processor_setup)
        err = self._validate_sample_rates(child)
        if err is not None:
            await self._cleanup_child(child)
            raise ValueError(err)
        await child.start(frame)

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        self._processor_setup = setup

    async def _start_gemini(self, frame: StartFrame) -> bool:
        assert self._gemini_factory is not None
        child = self._gemini_factory(self._on_gemini_fatal)
        self._active_provider = "gemini"
        self._active_model = self._primary_model
        self._active_language = self._primary_language
        self._starting_child = True
        try:
            await self._initialize_child(child, frame)
        except Exception:
            self._starting_child = False
            await self._cleanup_child(child)
            raise
        self._starting_child = False
        if not getattr(child, "is_connected", True):
            await self._cleanup_child(child)
            return False
        self._active = child
        self._sample_rate_logged = False
        await self._emit_status(status="active", reason=None)
        if self._session_metrics is not None:
            snap_fn = getattr(child, "stt_snapshot", None)
            if callable(snap_fn):
                self._session_metrics.log_event(
                    "stt_provider_connected",
                    stt_provider_requested=self._primary_provider,
                    stt_provider_active=self._active_provider,
                    **snap_fn(),
                )
        return True

    async def _start_deepgram(self, frame: StartFrame, *, is_fallback: bool, reason: str | None = None) -> None:
        child = self._deepgram_factory()
        self._active_provider = "deepgram"
        self._active_model = self._fallback_model
        self._active_language = self._fallback_language
        self._fallback_active = is_fallback
        self._fallback_reason = reason
        self._starting_child = True
        try:
            await self._initialize_child(child, frame)
        except Exception:
            self._starting_child = False
            await self._cleanup_child(child)
            raise
        self._starting_child = False
        self._active = child
        self._sample_rate_logged = False
        await self._emit_status(
            status="fallback" if is_fallback else "active",
            reason=reason,
        )

    async def _on_gemini_fatal(self, error_code: str, _exc: BaseException | None) -> None:
        if self._closed or self._fallback_active or self._init_error_emitted:
            return
        async with self._switch_lock:
            if self._closed or self._fallback_active or self._init_error_emitted:
                return
            switch_started_at = time.monotonic()
            had_active_utterance = bool(getattr(self._active, "has_active_utterance", False))
            old = self._active
            self._active = None
            await self._cleanup_child(old)

            if not self._fallback_enabled or self._start_frame is None:
                self._fallback_reason = error_code
                await self._emit_status(status="unavailable", reason=error_code, recoverable=False)
                return

            self._switched_mid_utterance = had_active_utterance
            try:
                await self._start_deepgram(
                    self._start_frame,
                    is_fallback=True,
                    reason=error_code,
                )
                self._fallback_duration_ms = round(
                    (time.monotonic() - switch_started_at) * 1000.0, 2
                )
                if self._session_metrics is not None:
                    self._session_metrics.log_event(
                        "stt_fallback_completed",
                        stt_provider_requested=self._primary_provider,
                        stt_provider_active=self._active_provider,
                        stt_fallback_reason=error_code,
                        stt_fallback_duration_ms=self._fallback_duration_ms,
                        mid_utterance=had_active_utterance,
                    )
            except Exception as exc:
                self._fallback_reason = "fallback_start_failed"
                await self._emit_fatal_init_error(
                    "Speech recognition fallback failed to initialize.",
                    exc if isinstance(exc, Exception) else None,
                )

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._closed = False
        self._init_error_emitted = False
        self._sample_rate_logged = False
        self._start_frame = frame
        if self._processor_setup is None:
            await self._emit_fatal_init_error(
                "Speech recognition started before setup() completed; sample rate is uninitialized."
            )
            return
        if self._primary_provider == "gemini" and self._gemini_factory is not None:
            try:
                ok = await self._start_gemini(frame)
            except Exception as exc:
                if self._fallback_enabled and not self._fallback_active:
                    await self._on_gemini_fatal("connect_failed", exc)
                else:
                    await self._emit_fatal_init_error(
                        "Primary speech recognition failed to initialize.",
                        exc if isinstance(exc, Exception) else None,
                    )
                return
            if not ok and self._fallback_enabled and not self._fallback_active:
                await self._on_gemini_fatal("connect_failed", None)
        else:
            try:
                await self._start_deepgram(frame, is_fallback=False)
            except Exception as exc:
                await self._emit_fatal_init_error(
                    "Speech recognition failed to initialize.",
                    exc if isinstance(exc, Exception) else None,
                )

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        active = self._active
        if self._closed or self._init_error_emitted or active is None or not audio:
            return
        async for f in active.run_stt(audio):
            yield f

    async def process_audio_frame(self, frame: Any, direction: Any) -> None:
        active = self._active
        if self._closed or self._init_error_emitted or active is None or self._starting_child:
            return
        err = self._validate_sample_rates(active, input_rate=getattr(frame, "sample_rate", None))
        if err is not None:
            await self._emit_fatal_init_error(err)
            return
        if not self._sample_rate_logged:
            self._sample_rate_logged = True
            logger.info(
                "stt_sample_rate_verified",
                extra={
                    "session_id": self._session_id,
                    "input_frame_sample_rate": frame.sample_rate,
                    "pipeline_input_sample_rate": (
                        self._processor_setup.audio_in_sample_rate
                        if self._processor_setup is not None
                        else None
                    ),
                    "wrapper_sample_rate": self.sample_rate,
                    "active_provider": self._active_provider,
                    "active_provider_sample_rate": active.sample_rate,
                },
            )
        await active.process_audio_frame(frame, direction)

    async def _disconnect(self) -> None:
        self._closed = True
        active = self._active
        self._active = None
        await self._cleanup_child(active)

    async def cleanup(self) -> None:
        await self._disconnect()
        await super().cleanup()

    async def stop(self, frame: EndFrame) -> None:
        self._closed = True
        active = self._active
        self._active = None
        if active is not None:
            try:
                await active.stop(frame)
            finally:
                await self._cleanup_child(active)
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame) -> None:
        self._closed = True
        active = self._active
        self._active = None
        if active is not None:
            try:
                await active.cancel(frame)
            finally:
                await self._cleanup_child(active)
        await super().cancel(frame)


def build_stt_service(
    settings: Settings,
    *,
    session_id: str,
    session_metrics: Any = None,
    agent_config: AgentConfig | None = None,
    enabled_tools: set[str] | None = None,
) -> STTService:
    """Create the configured single-session STT service (Gemini primary + Deepgram fallback or Deepgram-only)."""
    from pipecat.services.deepgram.stt import DeepgramSTTService

    dg_key = settings.deepgram_api_key.get_secret_value()  # type: ignore[union-attr]
    vocab = build_agent_vocabulary(
        agent_config,
        enabled_tools=enabled_tools,
        max_terms=settings.stt_custom_vocabulary_max_terms,
    )

    def _make_deepgram() -> DeepgramSTTService:
        dg_kwargs: dict[str, Any] = {
            "model": settings.deepgram_stt_model,
            "language": settings.deepgram_language,
            "interim_results": True,
            "punctuate": True,
            "smart_format": True,
            "endpointing": 300,
            "utterance_end_ms": 1000,
        }
        return DeepgramSTTService(
            api_key=dg_key,
            encoding="linear16",
            channels=AUDIO_CHANNELS,
            sample_rate=AUDIO_IN_SAMPLE_RATE,
            settings=DeepgramSTTService.Settings(**dg_kwargs),
        )

    use_gemini = (
        settings.stt_primary_provider == "gemini"
        and settings.is_gemini_configured
    )
    if not use_gemini:
        return _make_deepgram()

    gem_key = settings.gemini_api_key.get_secret_value()  # type: ignore[union-attr]

    def _make_gemini(on_fatal: Callable[[str, BaseException | None], Any]) -> GeminiLiveSTTService:
        return GeminiLiveSTTService(
            api_key=gem_key,
            model=settings.gemini_stt_model,
            language=settings.gemini_stt_language,
            mode=settings.gemini_stt_mode,
            custom_vocabulary=vocab,
            sample_rate=AUDIO_IN_SAMPLE_RATE,
            connect_timeout_seconds=settings.stt_connect_timeout_seconds,
            audio_queue_max_frames=settings.stt_audio_queue_max_frames,
            on_fatal_error=on_fatal,
            session_metrics=session_metrics,
        )

    return ResilientSTTService(
        session_id=session_id,
        primary_provider="gemini",
        primary_model=settings.gemini_stt_model,
        fallback_enabled=settings.stt_fallback_enabled,
        gemini_factory=_make_gemini,
        deepgram_factory=_make_deepgram,
        fallback_model=settings.deepgram_stt_model,
        primary_language=settings.gemini_stt_language,
        fallback_language=settings.deepgram_language,
        sample_rate=AUDIO_IN_SAMPLE_RATE,
        session_metrics=session_metrics,
    )
