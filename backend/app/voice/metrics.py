"""Lightweight structured latency metrics and per-session generation ownership.

Tracks explicit ``turn_id`` (logical user turn) and ``generation_id`` (assistant
response attempt) identities without global mutable state. Never logs raw audio,
secrets, or full conversation transcripts.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

logger = logging.getLogger(__name__)

MAX_COMPLETED_RECORDS = 50
MAX_PENDING_AUDIO_CHUNKS = 512

GenerationState = Literal[
    "pending",
    "generating",
    "synthesizing",
    "transmitting",
    "awaiting_playback_ack",
    "completed",
    "cancelled",
    "interrupted",
    "failed",
]


def _ms(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    if end < start:
        return None
    return round((end - start) * 1000.0, 2)


def _sanitize_sources_for_log(sources: object) -> object:
    """Strip document titles and excerpts from application logs while preserving counts/IDs."""
    if not isinstance(sources, list):
        return sources
    sanitized: list[dict[str, object]] = []
    for item in sources:
        if isinstance(item, dict):
            sanitized.append(
                {
                    "source_id": item.get("source_id"),
                    "page_start": item.get("page_start"),
                    "page_end": item.get("page_end"),
                    "chunk_type": item.get("chunk_type"),
                }
            )
    return sanitized


@dataclass(slots=True)
class GenerationRecord:
    """Monotonic timestamps and ownership metadata for one assistant generation."""

    session_id: str
    turn_id: int
    generation_id: int
    state: GenerationState = "pending"
    tts_context_id: str | None = None
    user_message_ref: dict[str, Any] | None = None
    assistant_text: str = ""
    spoken_text: str = ""
    final_transcript_at: float | None = None
    turn_committed_at: float | None = None
    vad_enabled: bool = False
    vad_speech_stopped_at: float | None = None
    llm_request_started_at: float | None = None
    llm_first_token_at: float | None = None
    llm_completed_at: float | None = None
    tts_first_text_at: float | None = None
    tts_first_audio_at: float | None = None
    tts_completed_at: float | None = None
    tts_ttfb_ms: float | None = None
    audio_first_queued_at: float | None = None
    audio_first_dequeued_at: float | None = None
    first_audio_sent_at: float | None = None
    audio_serialized_at: float | None = None
    server_tx_completed_at: float | None = None
    browser_playback_completed_at: float | None = None
    completed_at: float | None = None
    cancelled_at: float | None = None
    started_wall_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    ended_wall_at: datetime | None = None
    interruption_reason: str | None = None
    first_interim_during_assistant_at: float | None = None
    stt_latency_status: str = "unavailable_no_vad"
    end_to_end_status: str = "unavailable_no_speech_end_signal"
    # LLM provider & failover observability (Milestone 7.2.2)
    requested_provider: str | None = None
    requested_model: str | None = None
    effective_provider: str | None = None
    effective_model: str | None = None
    attempt_count: int = 0
    fallback_count: int = 0
    fallback_reason: str | None = None
    provider_error_code: str | None = None
    provider_attempt_duration_ms: float | None = None
    fallback_delay_ms: float | None = None
    effective_llm_ttft_ms: float | None = None
    total_llm_ttft_ms: float | None = None
    generation_failure_status: str | None = None
    # First-content timeout & headers-vs-TTFT breakdown (Milestone 7.2.3)
    provider_headers_ms: float | None = None
    first_token_timeout_ms: float | None = None
    first_token_timed_out: bool = False
    orchestration_total_ms: float | None = None
    time_to_first_speakable_text_ms: float | None = None
    time_to_first_audio_ms: float | None = None
    # Incremental streaming TTS milestones (Milestone 7.2.6)
    first_speakable_text_at: float | None = None
    first_tts_submission_at: float | None = None
    # Deterministic error announcement / tool acknowledgement / tool response classification
    is_error_announcement: bool = False
    is_tool_acknowledgement: bool = False
    is_retrieval_acknowledgement: bool = False
    is_tool_response: bool = False
    tool_call_id: str | None = None
    tool_response_strategy: str | None = None
    tool_result_received_at: float | None = None
    error_source_generation_id: int | None = None
    acknowledgement_duration_ms: float | None = None
    queue_wait_ms: float | None = None
    # Per-generation audio accounting & fail-closed playback verification (M7.4.3.4)
    tts_pcm_frames_received: int = 0
    tts_pcm_bytes_received: int = 0
    audio_frames_queued: int = 0
    audio_frames_sent: int = 0
    audio_bytes_sent: int = 0
    last_audio_sent_at: float | None = None
    audio_context_id: str | None = None
    audio_completion_status: str = "playback_unverified"
    tts_retry_count: int = 0
    is_tts_retry: bool = False
    retry_source_generation_id: int | None = None
    superseded_by_generation_id: int | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state in ("completed", "cancelled", "interrupted", "failed")

    @property
    def is_cancelled_or_failed(self) -> bool:
        return self.state in ("cancelled", "interrupted", "failed")

    @property
    def is_interruptible(self) -> bool:
        """True while generating, synthesizing, transmitting, or awaiting browser playback ack."""
        return not self.is_terminal

    def _resolve_latency_statuses(
        self, valid_first_audio_sent: float | None
    ) -> tuple[str, str]:
        if not self.vad_enabled:
            return "unavailable_no_vad", "unavailable_no_speech_end_signal"
        if self.vad_speech_stopped_at is None:
            return "unavailable_no_vad_stop_signal", "unavailable_no_vad_stop_signal"

        if self.final_transcript_at is None:
            stt_status = "unavailable_no_final_transcript"
        elif self.final_transcript_at < self.vad_speech_stopped_at:
            stt_status = "unavailable_final_transcript_before_vad_stop"
        else:
            stt_status = "measured_from_vad_stop"

        if valid_first_audio_sent is None:
            e2e_status = "unavailable_no_audio_sent"
        elif valid_first_audio_sent < self.vad_speech_stopped_at:
            e2e_status = "unavailable_audio_sent_before_vad_stop"
        else:
            # Server-side WebSocket send measured from VAD stop, not physical speech end or browser playback.
            e2e_status = "server_tx_from_vad_stop_only"

        return stt_status, e2e_status

    def summary(self) -> dict[str, object]:
        """Compute measurable durations without attributing unverified events."""
        tts_ttfb = (
            self.tts_ttfb_ms
            if self.tts_ttfb_ms is not None
            else _ms(self.tts_first_text_at, self.tts_first_audio_at)
        )
        # First outbound audio must never precede first TTS audio receipt for this generation.
        valid_first_audio_sent = (
            self.first_audio_sent_at
            if (
                self.first_audio_sent_at is not None
                and self.tts_first_audio_at is not None
                and self.first_audio_sent_at >= self.tts_first_audio_at
            )
            else None
        )
        stt_status, e2e_status = self._resolve_latency_statuses(valid_first_audio_sent)
        self.stt_latency_status = stt_status
        self.end_to_end_status = e2e_status
        return {
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "generation_id": self.generation_id,
            "state": self.state,
            "llm_ttft_ms": _ms(self.llm_request_started_at, self.llm_first_token_at),
            "llm_duration_ms": _ms(self.llm_request_started_at, self.llm_completed_at),
            "tts_ttfb_ms": tts_ttfb,
            "tts_to_first_audio_sent_ms": _ms(self.tts_first_audio_at, valid_first_audio_sent),
            "tts_to_queue_ms": _ms(self.tts_first_audio_at, self.audio_first_queued_at),
            "queue_to_dequeue_ms": _ms(self.audio_first_queued_at, self.audio_first_dequeued_at),
            "dequeue_to_serialize_ms": _ms(self.audio_first_dequeued_at, self.audio_serialized_at),
            "serialize_to_sent_ms": _ms(self.audio_serialized_at, valid_first_audio_sent),
            "tts_duration_ms": _ms(self.tts_first_text_at, self.tts_completed_at),
            "server_tx_completed_ms": _ms(self.tts_first_audio_at, self.server_tx_completed_at),
            "browser_playback_ms": _ms(valid_first_audio_sent, self.browser_playback_completed_at),
            "final_transcript_to_first_audio_ms": _ms(
                self.final_transcript_at, valid_first_audio_sent
            ),
            "turn_commit_to_first_audio_ms": _ms(
                self.turn_committed_at, valid_first_audio_sent
            ),
            "vad_stop_to_first_audio_sent_ms": _ms(
                self.vad_speech_stopped_at, valid_first_audio_sent
            ),
            "turn_duration_ms": _ms(self.turn_committed_at, self.completed_at),
            "stt_latency_status": stt_status,
            "end_to_end_status": e2e_status,
            "requested_provider": self.requested_provider,
            "requested_model": self.requested_model,
            "effective_provider": self.effective_provider,
            "effective_model": self.effective_model,
            "attempt_count": self.attempt_count,
            "fallback_count": self.fallback_count,
            "fallback_reason": self.fallback_reason,
            "provider_error_code": self.provider_error_code,
            "provider_attempt_duration_ms": self.provider_attempt_duration_ms,
            "fallback_delay_ms": self.fallback_delay_ms,
            "effective_llm_ttft_ms": self.effective_llm_ttft_ms,
            "total_llm_ttft_ms": self.total_llm_ttft_ms,
            "generation_failure_status": self.generation_failure_status,
            "provider_headers_ms": self.provider_headers_ms,
            "first_token_timeout_ms": self.first_token_timeout_ms,
            "first_token_timed_out": self.first_token_timed_out,
            "orchestration_total_ms": self.orchestration_total_ms,
            "time_to_first_speakable_text_ms": self.time_to_first_speakable_text_ms,
            "time_to_first_audio_ms": (
                self.time_to_first_audio_ms
                if self.time_to_first_audio_ms is not None
                else _ms(self.vad_speech_stopped_at or self.turn_committed_at, valid_first_audio_sent)
            ),
            # Milestone 7.2.6 streaming TTS breakdown
            "llm_first_token_ms": _ms(self.turn_committed_at or self.llm_request_started_at, self.llm_first_token_at),
            "first_speakable_text_ms": _ms(self.turn_committed_at or self.llm_request_started_at, self.first_speakable_text_at),
            "first_tts_submission_ms": _ms(self.turn_committed_at or self.llm_request_started_at, self.first_tts_submission_at),
            "first_tts_audio_ms": _ms(self.turn_committed_at or self.llm_request_started_at, self.tts_first_audio_at),
            "first_audio_sent_ms": _ms(self.turn_committed_at or self.llm_request_started_at, valid_first_audio_sent),
            "first_token_to_first_audio_ms": _ms(self.llm_first_token_at, valid_first_audio_sent),
            "first_speakable_to_tts_submission_ms": _ms(self.first_speakable_text_at, self.first_tts_submission_at),
            "is_error_announcement": self.is_error_announcement,
            "is_tool_acknowledgement": self.is_tool_acknowledgement,
            "is_retrieval_acknowledgement": self.is_retrieval_acknowledgement,
            "turn_commit_to_ack_audio_ms": (
                _ms(self.turn_committed_at, valid_first_audio_sent)
                if (self.is_tool_acknowledgement or self.is_retrieval_acknowledgement)
                else None
            ),
            "turn_commit_to_substantive_audio_ms": (
                _ms(self.turn_committed_at, valid_first_audio_sent)
                if not (
                    self.is_error_announcement
                    or self.is_tool_acknowledgement
                    or self.is_retrieval_acknowledgement
                    or self.is_cancelled_or_failed
                )
                else None
            ),
            "acknowledgement_duration_ms": self.acknowledgement_duration_ms,
            "queue_wait_ms": self.queue_wait_ms,
            "error_source_generation_id": self.error_source_generation_id,
            "tts_pcm_frames_received": self.tts_pcm_frames_received,
            "tts_pcm_bytes_received": self.tts_pcm_bytes_received,
            "audio_frames_queued": self.audio_frames_queued,
            "audio_frames_sent": self.audio_frames_sent,
            "audio_bytes_sent": self.audio_bytes_sent,
            "audio_context_id": self.audio_context_id,
            "audio_completion_status": self.audio_completion_status,
            "tts_retry_count": self.tts_retry_count,
            "is_tts_retry": self.is_tts_retry,
            "retry_source_generation_id": self.retry_source_generation_id,
        }


# Backwards-compatible alias for any callers importing TurnMetrics.
TurnMetrics = GenerationRecord

TurnResolutionStatus = Literal[
    "pending",
    "generated",
    "suppressed",
    "cancelled",
    "abandoned",
]


@dataclass(slots=True)
class CommittedTurn:
    """Explicit lifecycle record for a single committed user turn."""

    turn_id: int
    user_message_ref: dict[str, Any] | None = None
    transcript_text: str | None = None
    final_transcript_at: float | None = None
    committed_at: float | None = None
    status: TurnResolutionStatus = "pending"
    resolution_reason: str | None = None


@dataclass(slots=True)
class SessionMetrics:
    """Tracks lifecycle, explicit turn/generation ownership, and timing for one session."""

    session_id: str
    vad_enabled: bool = False
    session_created_at: float = field(default_factory=time.perf_counter)
    pipeline_built_at: float | None = None
    session_ready_at: float | None = None
    cleanup_started_at: float | None = None
    cleanup_completed_at: float | None = None

    _turn_counter: int = 0
    _generation_counter: int = 0
    _active_user_turn_id: int | None = None
    _latest_committed_turn_id: int | None = None
    _committed_turns: dict[int, CommittedTurn] = field(default_factory=dict)
    _msg_id_to_turn_id: dict[int, int] = field(default_factory=dict)
    _user_turn_timestamps: dict[int, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    _vad_stop_timestamps: dict[int, float] = field(default_factory=dict)
    _vad_start_timestamps: dict[int, float] = field(default_factory=dict)
    _first_interim_logged_turns: set[int] = field(default_factory=set)
    _last_abandoned_turn_id: int | None = None
    _last_abandoned_at: float | None = None
    _last_abandoned_reason: str | None = None
    _last_reported_stt_drops: int = 0
    _late_transcript_count: int = 0
    _generations: dict[int, GenerationRecord] = field(default_factory=dict)
    _active_llm_gen_id: int | None = None
    _active_tts_gen_id: int | None = None
    _tts_context_to_gen: dict[str, int] = field(default_factory=dict)
    _cancelled_tts_context_ids: set[str] = field(default_factory=set)
    _pending_tts_slots: deque[tuple[int, bool]] = field(default_factory=deque)
    _pending_audio_bytes: deque[list[int]] = field(default_factory=deque)
    _stale_audio_summaries: dict[int, dict[str, Any]] = field(default_factory=dict)
    _min_valid_generation_id: int = 1
    stale_frames_rejected: int = 0
    stale_text_rejected: int = 0
    interrupted_count: int = 0
    duplicate_interruptions_suppressed: int = 0
    # M7.4.3.4 audio integrity & recovery counters
    tts_zero_audio_detected: int = 0
    tts_context_ownership_mismatch: int = 0
    tts_retry_started: int = 0
    tts_retry_completed: int = 0
    tts_retry_failed: int = 0
    playback_ack_rejected: int = 0
    substantive_response_missing: int = 0
    required_tool_not_invoked: int = 0
    _completed_turns: deque[dict[str, object]] = field(
        default_factory=lambda: deque(maxlen=MAX_COMPLETED_RECORDS)
    )
    telemetry: Any = None
    diagnostic_logs: bool = False
    _interruption_state: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def completed_turns(self) -> list[dict[str, object]]:
        return list(self._completed_turns)

    @property
    def current_turn(self) -> GenerationRecord | None:
        """Return the latest active (non-terminal) generation, if any."""
        for gen_id in (self._active_tts_gen_id, self._active_llm_gen_id):
            if gen_id is not None:
                rec = self._generations.get(gen_id)
                if rec is not None and not rec.is_terminal:
                    return rec
        for rec in reversed(list(self._generations.values())):
            if not rec.is_terminal:
                return rec
        return None

    @property
    def interruptible_generation(self) -> GenerationRecord | None:
        """Return the latest generation still generating, transmitting, or playing on browser."""
        for rec in reversed(list(self._generations.values())):
            if rec.is_interruptible:
                return rec
        return None

    def _log(
        self,
        event: str,
        *,
        turn_id: int | None = None,
        generation_id: int | None = None,
        duration_ms: float | None = None,
        **extra: object,
    ) -> None:
        payload: dict[str, object] = {
            "session_id": self.session_id,
            "event": event,
        }
        if turn_id is not None:
            payload["turn_id"] = turn_id
        if generation_id is not None:
            payload["generation_id"] = generation_id
        if duration_ms is not None:
            payload["duration_ms"] = duration_ms
        # Privacy: never emit raw transcripts, assistant content, or document excerpts
        # into application logs when diagnostic logging is disabled. Telemetry forwarding
        # below independently gates DB transcript storage on ENABLE_TRANSCRIPT_STORAGE and
        # preserves authorized frontend source display.
        if self.diagnostic_logs:
            log_extra = extra
        else:
            log_extra = {}
            for k, v in extra.items():
                if k in ("transcript_text", "assistant_text", "response_text", "raw_arguments"):
                    continue
                if k == "sources":
                    log_extra[k] = _sanitize_sources_for_log(v)
                    continue
                log_extra[k] = v
        payload.update(log_extra)
        logger.info("voice_metric", extra=payload)
        if self.telemetry is not None:
            self._forward_to_telemetry(event, turn_id=turn_id, generation_id=generation_id, duration_ms=duration_ms, extra=extra)

    def _forward_to_telemetry(
        self,
        event: str,
        *,
        turn_id: int | None,
        generation_id: int | None,
        duration_ms: float | None,
        extra: dict[str, object],
    ) -> None:
        """Forward structured lifecycle events to non-blocking SessionTelemetryCollector."""
        tel = self.telemetry
        try:
            if event in ("provider_failure", "session_failure_reason"):
                tel.record_error()
                if event == "provider_failure" and generation_id is not None and generation_id >= 1:
                    rec = self._generations.get(generation_id)
                    tel.record_generation(
                        generation_id=generation_id,
                        turn_id=turn_id,
                        completion_status="failed",
                        started_at=rec.started_wall_at if rec is not None else None,
                        completed_at=rec.ended_wall_at if rec is not None else datetime.now(UTC),
                        server_tx_status="cancelled",
                        browser_playback_status="not_applicable",
                        latency_metrics={
                            k: v
                            for k, v in extra.items()
                            if k
                            in (
                                "requested_provider",
                                "requested_model",
                                "effective_provider",
                                "effective_model",
                                "attempt_count",
                                "fallback_count",
                                "fallback_reason",
                                "provider_error_code",
                                "provider_attempt_duration_ms",
                                "fallback_delay_ms",
                                "effective_llm_ttft_ms",
                                "total_llm_ttft_ms",
                                "generation_failure_status",
                            )
                            and v is not None
                        },
                    )
            elif event == "user_turn_committed" and turn_id is not None and turn_id >= 1:
                tel.record_turn(
                    turn_id=turn_id,
                    status="pending",
                    transcript_text=str(extra.get("transcript_text")) if extra.get("transcript_text") else None,
                )
            elif event == "user_turn_suppressed" and turn_id is not None and turn_id >= 1:
                tel.record_turn(turn_id=turn_id, status="suppressed", resolution_reason=str(extra.get("reason") or "suppressed"))
            elif event == "user_turn_abandoned" and turn_id is not None and turn_id >= 1:
                tel.record_turn(turn_id=turn_id, status="abandoned", resolution_reason=str(extra.get("reason") or "abandoned"))
            elif event == "user_turn_cancelled" and turn_id is not None and turn_id >= 1:
                tel.record_turn(turn_id=turn_id, status="cancelled", resolution_reason=str(extra.get("reason") or "cancelled"))
            elif event == "retrieval_completed":
                key = f"t{turn_id or 0}_g{generation_id or 0}_completed"
                cand_count = extra.get("retrieved_chunk_count")
                if cand_count is None:
                    cand_count = int(extra.get("semantic_candidates") or 0) + int(extra.get("fts_candidates") or 0)  # type: ignore[arg-type]
                sel_count = extra.get("selected_source_count")
                if sel_count is None:
                    sel_count = extra.get("selected_count") or extra.get("chunk_count") or 0
                tel.record_retrieval(
                    event_key=key,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    status="completed",
                    strategy=str(extra.get("strategy") or "hybrid_rrf"),
                    evidence_status=str(extra.get("evidence_status")) if extra.get("evidence_status") is not None else None,
                    embedding_ms=extra.get("query_embedding_ms"),  # type: ignore[arg-type]
                    vector_search_ms=extra.get("vector_search_ms"),  # type: ignore[arg-type]
                    fts_search_ms=extra.get("full_text_search_ms"),  # type: ignore[arg-type]
                    fusion_ms=extra.get("fusion_ms"),  # type: ignore[arg-type]
                    total_ms=duration_ms if duration_ms is not None else extra.get("retrieval_total_ms"),  # type: ignore[arg-type]
                    candidate_count=int(cand_count),  # type: ignore[arg-type]
                    selected_count=int(sel_count),  # type: ignore[arg-type]
                    sources=extra.get("sources") if isinstance(extra.get("sources"), list) else None,
                    reason=str(extra.get("retrieval_error")) if extra.get("retrieval_error") else None,
                )
            elif event == "retrieval_skipped":
                key = f"t{turn_id or 0}_g{generation_id or 0}_skipped"
                tel.record_retrieval(
                    event_key=key,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    status="skipped",
                    reason=str(extra.get("retrieval_skip_reason") or extra.get("reason") or "skipped"),
                )
            elif event == "retrieval_cleanup_completed" and (
                extra.get("cancelled") or extra.get("cancel_to_cleanup_ms") is not None
            ):
                key = f"t{turn_id or 0}_g{generation_id or 0}_cancelled"
                tel.record_retrieval(
                    event_key=key,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    status="cancelled",
                    total_ms=duration_ms,
                    cancel_to_cleanup_ms=extra.get("cancel_to_cleanup_ms"),  # type: ignore[arg-type]
                    reason="interrupted",
                )
            elif event == "tool_execution_completed":
                tel.record_tool_event(
                    execution_id=str(extra.get("tool_call_id") or f"t{turn_id}_g{generation_id}_{extra.get('tool_name')}"),
                    tool_name=str(extra.get("tool_name") or "unknown"),
                    execution_status="confirmation_required" if extra.get("result_status") == "confirmation_required" else "completed",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    auth_duration_ms=extra.get("tool_auth_ms"),  # type: ignore[arg-type]
                    execution_duration_ms=duration_ms,
                    sanitized_summary=str(extra.get("result_status") or "completed"),
                )
            elif event in ("tool_execution_failed", "tool_authorization_failed"):
                tel.record_tool_event(
                    execution_id=str(extra.get("tool_call_id") or f"fail_t{turn_id}_g{generation_id}_{extra.get('tool_name')}"),
                    tool_name=str(extra.get("tool_name") or "unknown"),
                    execution_status="unauthorized" if event == "tool_authorization_failed" else "failed",
                    turn_id=turn_id,
                    generation_id=generation_id,
                    auth_duration_ms=extra.get("tool_auth_ms"),  # type: ignore[arg-type]
                    execution_duration_ms=duration_ms,
                    error_code=str(extra.get("reason") or extra.get("exception_type") or "failed"),
                )
            elif event in (
                "booking_confirmation_resolved",
                "booking_committed",
                "idempotent_result_reused",
                "booking_confirmation_declined",
                "booking_conflict",
                "booking_outcome_unknown",
            ):
                event_outcome_map = {
                    "booking_committed": "booked",
                    "idempotent_result_reused": "idempotent_replay",
                    "booking_confirmation_declined": "declined",
                    "booking_conflict": "slot_conflict",
                    "booking_outcome_unknown": "outcome_unknown",
                }
                raw_outcome = str(extra.get("outcome") or event_outcome_map.get(event) or "completed")
                status_map = {
                    "booked": "booking_committed",
                    "idempotent_replay": "idempotent_replay",
                    "declined": "confirmation_declined",
                    "slot_conflict": "slot_conflict",
                    "outcome_unknown": "outcome_unknown",
                    "expired": "expired",
                }
                tel.record_tool_event(
                    execution_id=str(extra.get("confirmation_id") or f"book_t{turn_id}_g{generation_id}"),
                    tool_name="book_appointment",
                    execution_status=status_map.get(raw_outcome, "completed"),
                    confirmation_status=raw_outcome,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    booking_reference=str(extra.get("booking_reference")) if extra.get("booking_reference") else None,
                    execution_duration_ms=duration_ms,
                    sanitized_summary=f"Booking {raw_outcome}",
                    error_code=str(extra.get("error_code") or extra.get("reason")) if (extra.get("error_code") or extra.get("reason")) else None,
                )
            elif event in (
                "cancellation_committed",
                "cancellation_declined",
                "cancellation_outcome_unknown",
                "cancellation_already_cancelled",
            ):
                cxl_status_map = {
                    "cancellation_committed": ("cancelled", "cancelled"),
                    "cancellation_declined": ("confirmation_declined", "declined"),
                    "cancellation_outcome_unknown": ("outcome_unknown", "outcome_unknown"),
                    "cancellation_already_cancelled": ("completed", "already_cancelled"),
                }
                exec_status, conf_status = cxl_status_map[event]
                tel.record_tool_event(
                    execution_id=str(extra.get("confirmation_id") or f"cxl_t{turn_id}_g{generation_id}"),
                    tool_name="cancel_appointment",
                    execution_status=exec_status,
                    confirmation_status=conf_status,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    booking_reference=str(extra.get("booking_reference")) if extra.get("booking_reference") else None,
                    execution_duration_ms=duration_ms,
                    sanitized_summary=f"Cancellation {conf_status}",
                    error_code=str(extra.get("reason")) if extra.get("reason") else None,
                )
            elif event in (
                "playback_pause_requested",
                "playback_pause_confirmed",
                "playback_resume_requested",
                "playback_resumed",
                "playback_cleared",
                "generation_invalidated",
            ):
                raw_cand = extra.get("candidate_id")
                if isinstance(raw_cand, int) and raw_cand >= 1:
                    st = self._interruption_state.setdefault(raw_cand, {"decision": "pending"})
                    st.setdefault("onset_at", datetime.now(UTC))
                    if generation_id is not None:
                        st["interrupted_generation_id"] = generation_id
                    if event == "playback_pause_requested":
                        st["pause_requested"] = True
                    elif event == "playback_pause_confirmed":
                        st["pause_acknowledged"] = True
                    elif event == "playback_resume_requested":
                        st["resume_requested"] = True
                        st["decision"] = "recovered"
                    elif event == "playback_resumed":
                        st["resume_acknowledged"] = True
                        st["decision"] = "recovered"
                    elif event == "playback_cleared":
                        st["playback_cleared"] = True
                    elif event == "generation_invalidated":
                        st["cancellation_requested"] = True
                        st["decision"] = "confirmed"
                        st["reason"] = str(extra.get("interruption_reason") or "confirmed")
                    for lat_key in (
                        "candidate_duration_ms",
                        "cancellation_latency_ms",
                        "recovery_latency_ms",
                        "pause_to_resume_ms",
                    ):
                        if extra.get(lat_key) is not None:
                            st[lat_key] = extra.get(lat_key)
                    tel.record_interruption(
                        candidate_id=raw_cand,
                        interrupted_generation_id=st.get("interrupted_generation_id"),
                        decision=st.get("decision", "pending"),
                        reason=st.get("reason") or (str(extra.get("reason")) if extra.get("reason") else None),
                        onset_at=st.get("onset_at"),
                        pause_requested=bool(st.get("pause_requested")),
                        pause_acknowledged=bool(st.get("pause_acknowledged")),
                        resume_requested=bool(st.get("resume_requested")),
                        resume_acknowledged=bool(st.get("resume_acknowledged")),
                        cancellation_requested=bool(st.get("cancellation_requested")),
                        playback_cleared=bool(st.get("playback_cleared")),
                        candidate_duration_ms=st.get("candidate_duration_ms"),
                        cancellation_latency_ms=st.get("cancellation_latency_ms"),
                        recovery_latency_ms=st.get("recovery_latency_ms"),
                        pause_to_resume_ms=st.get("pause_to_resume_ms"),
                    )
        except Exception:
            pass

    def log_event(
        self,
        event: str,
        *,
        turn_id: int | None = None,
        generation_id: int | None = None,
        duration_ms: float | None = None,
        **extra: object,
    ) -> None:
        """Emit a structured privacy-safe session event log."""
        self._log(
            event,
            turn_id=turn_id,
            generation_id=generation_id,
            duration_ms=duration_ms,
            **extra,
        )

    def is_generation_valid(self, generation_id: int | None) -> bool:
        """Return True only when ``generation_id`` exists, is >= barrier, and is non-terminal."""
        if not isinstance(generation_id, int) or generation_id <= 0:
            return False
        if generation_id < self._min_valid_generation_id:
            return False
        rec = self._generations.get(generation_id)
        return rec is not None and not rec.is_terminal

    def is_generation_allowed_for_audio(self, generation_id: int | None) -> bool:
        """Return True when outbound audio for ``generation_id`` is not cancelled/interrupted/failed.

        Permits already-queued trailing PCM chunks of a generation whose TTS synthesis
        finished or is awaiting browser playback acknowledgement.
        """
        if not isinstance(generation_id, int) or generation_id <= 0:
            return False
        if generation_id < self._min_valid_generation_id:
            return False
        rec = self._generations.get(generation_id)
        return rec is not None and not rec.is_cancelled_or_failed

    def is_generation_terminal_or_stale(self, generation_id: int | None) -> bool:
        """Return True when ``generation_id`` has been invalidated, completed, or predates barrier."""
        if not isinstance(generation_id, int) or generation_id <= 0:
            return True
        if generation_id < self._min_valid_generation_id:
            return True
        rec = self._generations.get(generation_id)
        if rec is None:
            return True
        return rec.is_terminal

    def record_stale_audio_discarded(
        self,
        generation_id: int | None,
        *,
        num_bytes: int = 0,
        reason: str = "stale_or_unattributed",
    ) -> None:
        """Aggregate rejected stale/unattributed audio frames per generation to avoid log spam."""
        self.stale_frames_rejected += 1
        key = generation_id if isinstance(generation_id, int) else 0
        now = time.perf_counter()
        summary = self._stale_audio_summaries.get(key)
        if summary is None:
            self._stale_audio_summaries[key] = {
                "generation_id": generation_id,
                "discarded_frames": 1,
                "discarded_bytes": num_bytes,
                "reason": reason,
                "first_discard_at": now,
                "last_discard_at": now,
            }
        else:
            summary["discarded_frames"] += 1
            summary["discarded_bytes"] += num_bytes
            summary["reason"] = reason
            summary["last_discard_at"] = now

    def flush_stale_audio_summaries(self) -> list[dict[str, Any]]:
        """Emit one aggregated log line per generation for discarded stale audio frames."""
        flushed: list[dict[str, Any]] = []
        for summary in self._stale_audio_summaries.values():
            rec = (
                self._generations.get(summary["generation_id"])
                if isinstance(summary["generation_id"], int)
                else None
            )
            duration_ms = _ms(summary["first_discard_at"], summary["last_discard_at"])
            entry = {
                "generation_id": summary["generation_id"],
                "turn_id": rec.turn_id if rec else None,
                "discarded_frames": summary["discarded_frames"],
                "discarded_bytes": summary["discarded_bytes"],
                "reason": summary["reason"],
                "window_ms": duration_ms,
                "total_stale_rejected": self.stale_frames_rejected,
            }
            self._log("stale_audio_summary", **entry)
            flushed.append(entry)
        self._stale_audio_summaries.clear()
        return flushed

    def record_stale_text_discarded(
        self,
        generation_id: int | None,
        *,
        reason: str = "stale_or_cancelled",
    ) -> None:
        """Track and log a rejected stale or cancelled LLM text frame."""
        self.stale_text_rejected += 1
        rec = self._generations.get(generation_id) if isinstance(generation_id, int) else None
        self._log(
            "stale_text_discarded",
            turn_id=rec.turn_id if rec else None,
            generation_id=generation_id,
            reason=reason,
            total_stale_text_rejected=self.stale_text_rejected,
        )

    def record_audio_queued(
        self,
        generation_id: int,
        *,
        pending_bytes: int = 0,
        oldest_queued_gen_id: int | None = None,
    ) -> None:
        if not self.is_generation_allowed_for_audio(generation_id):
            return
        rec = self._generations[generation_id]
        rec.audio_frames_queued += 1
        if rec.audio_first_queued_at is None:
            rec.audio_first_queued_at = time.perf_counter()
            self._log(
                "audio_first_queued",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                tts_to_queue_ms=_ms(rec.tts_first_audio_at, rec.audio_first_queued_at),
                pending_bytes=pending_bytes,
                oldest_queued_gen_id=oldest_queued_gen_id,
            )

    def record_audio_dequeued(
        self,
        generation_id: int,
        *,
        queue_wait_ms: float | None = None,
        current_tx_gen_id: int | None = None,
    ) -> None:
        if not self.is_generation_allowed_for_audio(generation_id):
            return
        rec = self._generations[generation_id]
        if rec.audio_first_dequeued_at is None:
            rec.audio_first_dequeued_at = time.perf_counter()
            if queue_wait_ms is not None:
                rec.queue_wait_ms = round(queue_wait_ms, 2)
            self._log(
                "audio_first_dequeued",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                queue_to_dequeue_ms=_ms(rec.audio_first_queued_at, rec.audio_first_dequeued_at),
                queue_wait_ms=round(queue_wait_ms, 2) if queue_wait_ms is not None else None,
                current_tx_gen_id=current_tx_gen_id,
            )

    def mark_tts_synthesis_completed(self, generation_id: int) -> None:
        rec = self._generations.get(generation_id)
        if rec is None or rec.is_cancelled_or_failed or rec.tts_completed_at is not None:
            return
        rec.tts_completed_at = time.perf_counter()
        self._log(
            "tts_synthesis_completed",
            turn_id=rec.turn_id,
            generation_id=rec.generation_id,
            duration_ms=_ms(rec.tts_first_text_at, rec.tts_completed_at),
        )

    def mark_server_tx_completed(self, generation_id: int) -> GenerationRecord | None:
        rec = self._generations.get(generation_id)
        if rec is None or rec.is_cancelled_or_failed or rec.server_tx_completed_at is not None:
            return None
        rec.server_tx_completed_at = time.perf_counter()
        if rec.state in ("pending", "generating", "synthesizing", "transmitting"):
            rec.state = "awaiting_playback_ack"
        self._log(
            "server_tx_completed",
            turn_id=rec.turn_id,
            generation_id=rec.generation_id,
            duration_ms=_ms(rec.tts_first_audio_at, rec.server_tx_completed_at),
        )
        return rec

    def acknowledge_browser_playback_completed(self, generation_id: int) -> bool:
        """Fail-closed browser ``playback_completed`` acknowledgement (idempotent).

        Never establishes successful playback when zero PCM bytes were received,
        zero audio bytes were transmitted, or the generation is cancelled,
        interrupted, failed, superseded, or already completed.
        """
        rec = self._generations.get(generation_id)
        if rec is None:
            self.playback_ack_rejected += 1
            self._log(
                "playback_ack_rejected",
                generation_id=generation_id,
                reason="unknown_generation",
            )
            return False
        # Check superseded BEFORE generic completed state so a single late ack
        # for a superseded inline generation is classified accurately (not duplicate_ack).
        if rec.superseded_by_generation_id is not None:
            self.playback_ack_rejected += 1
            if rec.audio_bytes_sent <= 0:
                rec.audio_completion_status = "superseded"
            self._log(
                "playback_ack_rejected",
                turn_id=rec.turn_id,
                generation_id=generation_id,
                reason="superseded",
            )
            return False
        if rec.is_cancelled_or_failed or rec.state == "completed":
            self.playback_ack_rejected += 1
            self._log(
                "playback_ack_rejected",
                turn_id=rec.turn_id,
                generation_id=generation_id,
                reason=(
                    "duplicate_ack"
                    if rec.state == "completed"
                    else f"invalid_state_{rec.state}"
                ),
            )
            return False
        if rec.audio_completion_status == "completed_without_audio" or (
            rec.tts_pcm_bytes_received <= 0
            or rec.audio_bytes_sent <= 0
            or rec.first_audio_sent_at is None
        ):
            self.playback_ack_rejected += 1
            rec.audio_completion_status = "completed_without_audio"
            self._log(
                "playback_ack_rejected",
                turn_id=rec.turn_id,
                generation_id=generation_id,
                reason="zero_audio",
                tts_pcm_bytes_received=rec.tts_pcm_bytes_received,
                audio_bytes_sent=rec.audio_bytes_sent,
            )
            return False
        if rec.server_tx_completed_at is None:
            self.playback_ack_rejected += 1
            rec.audio_completion_status = "playback_unverified"
            self._log(
                "playback_ack_rejected",
                turn_id=rec.turn_id,
                generation_id=generation_id,
                reason="server_tx_incomplete",
            )
            return False

        rec.browser_playback_completed_at = time.perf_counter()
        rec.audio_completion_status = "completed_with_audio"
        rec.state = "completed"
        rec.completed_at = rec.browser_playback_completed_at
        rec.ended_wall_at = datetime.now(UTC)
        if self._active_llm_gen_id == rec.generation_id:
            self._active_llm_gen_id = None
        if self._active_tts_gen_id == rec.generation_id:
            self._active_tts_gen_id = None
        summary = rec.summary()
        self._completed_turns.append(summary)
        self._log("browser_playback_completed", **summary)
        if rec.is_tts_retry:
            self.tts_retry_completed += 1
            self._log(
                "tts_retry_completed",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                source_generation_id=rec.retry_source_generation_id,
                audio_bytes_sent=rec.audio_bytes_sent,
            )
        if rec.is_tool_response:
            self._log(
                "tool_response_playback_completed",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                tool_call_id=rec.tool_call_id,
                strategy=rec.tool_response_strategy,
                duration_ms=_ms(rec.tool_result_received_at, rec.browser_playback_completed_at),
            )
        self._evict_old_records()
        return True

    def mark_audio_completed_without_audio(
        self,
        generation_id: int,
        *,
        context_id: str | None = None,
        reason: str = "zero_pcm_received",
    ) -> GenerationRecord | None:
        """Mark a generation as having completed synthesis with zero PCM bytes."""
        rec = self._generations.get(generation_id)
        if rec is None or rec.is_cancelled_or_failed:
            return None
        if rec.tts_pcm_bytes_received > 0 or rec.audio_bytes_sent > 0:
            return rec
        if rec.audio_completion_status != "completed_without_audio":
            rec.audio_completion_status = "completed_without_audio"
            self.tts_zero_audio_detected += 1
            self._log(
                "tts_zero_audio_detected",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                context_id=context_id or rec.audio_context_id,
                reason=reason,
            )
        return rec

    def mark_first_interim_during_assistant(self, generation_id: int) -> None:
        rec = self._generations.get(generation_id)
        if rec is None or rec.is_cancelled_or_failed:
            return
        if rec.first_interim_during_assistant_at is None:
            rec.first_interim_during_assistant_at = time.perf_counter()
            self._log(
                "first_interim_during_assistant",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
            )

    def record_audio_serialized(self, generation_id: int, num_bytes: int) -> None:
        """Record that PCM bytes for ``generation_id`` were serialized into a wire envelope."""
        if num_bytes <= 0 or not self.is_generation_allowed_for_audio(generation_id):
            return
        rec = self._generations[generation_id]
        if rec.audio_serialized_at is None:
            rec.audio_serialized_at = time.perf_counter()
            if rec.state in ("pending", "generating", "synthesizing"):
                rec.state = "transmitting"
            self._log(
                "audio_serialized",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                num_bytes=num_bytes,
            )

    def record_audio_send_succeeded(self, generation_id: int, num_bytes: int) -> None:
        """Record confirmed WebSocket send completion for ``generation_id``."""
        if num_bytes <= 0 or not self.is_generation_allowed_for_audio(generation_id):
            return
        rec = self._generations[generation_id]
        if rec.tts_first_audio_at is None:
            return
        now = time.perf_counter()
        rec.audio_frames_sent += 1
        rec.audio_bytes_sent += num_bytes
        rec.last_audio_sent_at = now
        if rec.first_audio_sent_at is None:
            if now >= rec.tts_first_audio_at:
                rec.first_audio_sent_at = now
                if rec.state in ("pending", "generating", "synthesizing"):
                    rec.state = "transmitting"
                self._log(
                    "first_audio_sent",
                    turn_id=rec.turn_id,
                    generation_id=rec.generation_id,
                    duration_ms=_ms(rec.turn_committed_at, rec.first_audio_sent_at),
                    tts_to_sent_ms=_ms(rec.tts_first_audio_at, rec.first_audio_sent_at),
                )
                if rec.is_tool_response:
                    self._log(
                        "tool_response_first_audio_sent",
                        turn_id=rec.turn_id,
                        generation_id=rec.generation_id,
                        tool_call_id=rec.tool_call_id,
                        strategy=rec.tool_response_strategy,
                        duration_ms=_ms(rec.tool_result_received_at, rec.first_audio_sent_at),
                    )

    def invalidate_active_generation(
        self,
        *,
        reason: str = "user_speech",
        generation_id: int | None = None,
    ) -> GenerationRecord | None:
        """Synchronously invalidate the active (or specified) generation for barge-in.

        Returns ``None`` if no active generation exists or if it was already invalidated
        (incrementing ``duplicate_interruptions_suppressed`` in that case).
        """
        rec = (
            self._generations.get(generation_id)
            if generation_id is not None
            else self.interruptible_generation
        )
        if rec is None:
            return None
        if rec.is_cancelled_or_failed:
            self.duplicate_interruptions_suppressed += 1
            self._log(
                "duplicate_interruption_suppressed",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                reason=reason,
                total_suppressed=self.duplicate_interruptions_suppressed,
            )
            return None
        if rec.state == "completed":
            return None
        rec.state = "interrupted"
        rec.cancelled_at = time.perf_counter()
        rec.ended_wall_at = datetime.now(UTC)
        rec.interruption_reason = reason
        self._min_valid_generation_id = max(
            self._min_valid_generation_id, rec.generation_id + 1
        )
        self._pending_audio_bytes = deque(
            item for item in self._pending_audio_bytes if item[0] >= self._min_valid_generation_id
        )
        # Preserve a cancelled tombstone for any unclaimed pending TTS slot so a delayed
        # TTSStartedFrame from the cancelled generation cannot steal the next generation's ID.
        self._pending_tts_slots = deque(
            (gid, True if gid == rec.generation_id else cancelled)
            for gid, cancelled in self._pending_tts_slots
        )
        if self._active_llm_gen_id == rec.generation_id:
            self._active_llm_gen_id = None
        if self._active_tts_gen_id == rec.generation_id:
            self._active_tts_gen_id = None
        self.interrupted_count += 1
        summary = rec.summary()
        summary["interruption_reason"] = reason
        self._completed_turns.append(summary)
        self._log("generation_invalidated", **summary)
        self._evict_old_records()
        return rec

    def _evict_old_records(self) -> None:
        if len(self._generations) > MAX_COMPLETED_RECORDS:
            terminal_ids = [
                gid for gid, rec in self._generations.items() if rec.is_terminal
            ]
            overflow = len(self._generations) - MAX_COMPLETED_RECORDS
            for gid in terminal_ids[:overflow]:
                rec = self._generations.pop(gid, None)
                if rec and rec.tts_context_id:
                    self._tts_context_to_gen.pop(rec.tts_context_id, None)
        if len(self._user_turn_timestamps) > MAX_COMPLETED_RECORDS:
            overflow = len(self._user_turn_timestamps) - MAX_COMPLETED_RECORDS
            for tid in list(self._user_turn_timestamps)[:overflow]:
                if tid != self._active_user_turn_id:
                    self._user_turn_timestamps.pop(tid, None)
                    self._vad_stop_timestamps.pop(tid, None)
        if len(self._tts_context_to_gen) > MAX_COMPLETED_RECORDS * 2:
            overflow = len(self._tts_context_to_gen) - MAX_COMPLETED_RECORDS * 2
            for ctx_id in list(self._tts_context_to_gen)[:overflow]:
                self._tts_context_to_gen.pop(ctx_id, None)

    def _resolve_generation(
        self,
        generation_id: int | None = None,
        *,
        context_id: str | None = None,
        prefer: Literal["llm", "tts"] | None = None,
    ) -> GenerationRecord | None:
        if generation_id is not None:
            return self._generations.get(generation_id)
        if context_id is not None:
            mapped = self._tts_context_to_gen.get(context_id)
            if mapped is not None:
                return self._generations.get(mapped)
            # Explicit unknown context_id must never silently attach to a different turn.
            return None
        if prefer == "tts" and self._active_tts_gen_id is not None:
            return self._generations.get(self._active_tts_gen_id)
        if prefer == "llm" and self._active_llm_gen_id is not None:
            return self._generations.get(self._active_llm_gen_id)
        return self.current_turn

    def _ensure_generation_for_legacy_call(self, prefer: Literal["llm", "tts"] = "llm") -> GenerationRecord:
        rec = self._resolve_generation(prefer=prefer)
        if rec is None:
            rec = self.start_generation()
        return rec

    def mark_pipeline_built(self) -> float:
        self.pipeline_built_at = time.perf_counter()
        duration = _ms(self.session_created_at, self.pipeline_built_at) or 0.0
        self._log("pipeline_built", duration_ms=duration)
        return duration

    def mark_session_ready(self) -> float:
        self.session_ready_at = time.perf_counter()
        duration = _ms(self.session_created_at, self.session_ready_at) or 0.0
        # Provider WebSockets connect asynchronously after runner starts; report
        # pipeline construction separately from session_ready frame emission.
        self._log(
            "session_initialized",
            duration_ms=duration,
            pipeline_build_ms=_ms(self.session_created_at, self.pipeline_built_at),
            readiness_scope="pipeline_ready_not_provider_connected",
        )
        return duration

    def start_user_turn(self) -> int:
        self._turn_counter += 1
        turn_id = self._turn_counter
        self._active_user_turn_id = turn_id
        self._user_turn_timestamps[turn_id] = (None, None)
        return turn_id

    def ensure_user_turn(self) -> int:
        if self._active_user_turn_id is None:
            return self.start_user_turn()
        return self._active_user_turn_id

    def start_turn(self) -> GenerationRecord:
        """Start a new user turn and an associated generation record."""
        turn_id = self.start_user_turn()
        return self.start_generation(turn_id=turn_id)

    def ensure_turn(self) -> GenerationRecord:
        rec = self.current_turn
        if rec is None:
            return self.start_turn()
        return rec

    def start_generation(
        self,
        turn_id: int | None = None,
        *,
        user_message_ref: dict[str, Any] | None = None,
    ) -> GenerationRecord:
        """Allocate a new assistant generation bound to an explicit ``turn_id``."""
        if turn_id is None:
            turn_id = self.resolve_turn_for_message(user_message_ref)
        self.resolve_turn(turn_id, status="generated")
        # Auto-finalize any prior generation still awaiting a missing browser
        # playback_completed ack so it cannot block or leak unbounded records.
        for prev in list(self._generations.values()):
            if prev.state == "awaiting_playback_ack":
                self._finalize_superseded_ack(prev)
        self._generation_counter += 1
        gen_id = self._generation_counter
        final_at, committed_at = self._user_turn_timestamps.get(turn_id, (None, None))
        vad_stopped_at = (
            self._vad_stop_timestamps.get(turn_id) if self.vad_enabled else None
        )
        rec = GenerationRecord(
            session_id=self.session_id,
            turn_id=turn_id,
            generation_id=gen_id,
            user_message_ref=user_message_ref,
            final_transcript_at=final_at,
            turn_committed_at=committed_at,
            vad_enabled=self.vad_enabled,
            vad_speech_stopped_at=vad_stopped_at,
        )
        self._generations[gen_id] = rec
        self._active_llm_gen_id = gen_id
        self._evict_old_records()
        return rec

    def start_error_announcement_generation(
        self,
        *,
        turn_id: int | None = None,
        source_generation_id: int | None = None,
    ) -> GenerationRecord:
        """Allocate a dedicated generation for a spoken deterministic error announcement.

        Leaves the failed LLM generation in ``failed`` state while giving the
        Deepgram TTS announcement its own valid ownership and pending TTS slot.
        """
        resolved_turn_id = turn_id if turn_id is not None else 0
        self._generation_counter += 1
        gen_id = self._generation_counter
        rec = GenerationRecord(
            session_id=self.session_id,
            turn_id=resolved_turn_id,
            generation_id=gen_id,
            state="synthesizing",
            is_error_announcement=True,
            error_source_generation_id=source_generation_id,
        )
        self._generations[gen_id] = rec
        self.enqueue_tts_generation(gen_id)
        self._active_tts_gen_id = gen_id
        self._log(
            "error_announcement_generation_started",
            turn_id=resolved_turn_id,
            generation_id=gen_id,
            source_generation_id=source_generation_id,
        )
        self._evict_old_records()
        return rec

    def start_tool_ack_generation(
        self,
        *,
        turn_id: int | None = None,
        source_generation_id: int | None = None,
    ) -> GenerationRecord:
        """Allocate a dedicated generation for a slow-tool spoken acknowledgement.

        Distinct from ``start_error_announcement_generation`` so telemetry never
        misclassifies a normal tool acknowledgement as an error announcement.
        """
        resolved_turn_id = turn_id if turn_id is not None else 0
        self._generation_counter += 1
        gen_id = self._generation_counter
        rec = GenerationRecord(
            session_id=self.session_id,
            turn_id=resolved_turn_id,
            generation_id=gen_id,
            state="synthesizing",
            is_error_announcement=False,
            is_tool_acknowledgement=True,
            error_source_generation_id=source_generation_id,
        )
        self._generations[gen_id] = rec
        self.enqueue_tts_generation(gen_id)
        self._active_tts_gen_id = gen_id
        self._log(
            "tool_ack_generation_started",
            turn_id=resolved_turn_id,
            generation_id=gen_id,
            source_generation_id=source_generation_id,
        )
        self._evict_old_records()
        return rec

    def start_retrieval_ack_generation(
        self,
        *,
        turn_id: int | None = None,
        source_generation_id: int | None = None,
    ) -> GenerationRecord:
        """Allocate a dedicated generation for a parallel slow-retrieval acknowledgement.

        Excluded from substantive answer latency analytics and never appended to
        conversation history.
        """
        resolved_turn_id = turn_id if turn_id is not None else 0
        self._generation_counter += 1
        gen_id = self._generation_counter
        rec = GenerationRecord(
            session_id=self.session_id,
            turn_id=resolved_turn_id,
            generation_id=gen_id,
            state="synthesizing",
            is_error_announcement=False,
            is_tool_acknowledgement=False,
            is_retrieval_acknowledgement=True,
            error_source_generation_id=source_generation_id,
        )
        # Preserve originating turn_committed_at for perceived ack latency measurement.
        if source_generation_id is not None:
            src = self._generations.get(source_generation_id)
            if src is not None:
                rec.turn_committed_at = src.turn_committed_at
        self._generations[gen_id] = rec
        self.enqueue_tts_generation(gen_id)
        self._active_tts_gen_id = gen_id
        self._log(
            "retrieval_ack_generation_started",
            turn_id=resolved_turn_id,
            generation_id=gen_id,
            source_generation_id=source_generation_id,
            is_retrieval_acknowledgement=True,
        )
        self._evict_old_records()
        return rec

    def start_tool_response_generation(
        self,
        *,
        turn_id: int | None = None,
        source_generation_id: int | None = None,
        tool_call_id: str | None = None,
        strategy: str = "deterministic_direct",
        tool_result_received_at: float | None = None,
    ) -> GenerationRecord:
        """Allocate a fresh generation for a substantive spoken tool result."""
        resolved_turn_id = turn_id if turn_id is not None else 0
        self._generation_counter += 1
        gen_id = self._generation_counter
        rec = GenerationRecord(
            session_id=self.session_id,
            turn_id=resolved_turn_id,
            generation_id=gen_id,
            state="synthesizing" if strategy == "deterministic_direct" else "generating",
            is_tool_response=True,
            tool_call_id=tool_call_id,
            tool_response_strategy=strategy,
            tool_result_received_at=tool_result_received_at or time.perf_counter(),
            error_source_generation_id=source_generation_id,
        )
        # Close the superseded originating LLM generation when a separate tool-response
        # generation takes ownership so it can never remain interruptible after finishing.
        if (
            strategy in ("deterministic_direct", "llm_continuation")
            and source_generation_id is not None
        ):
            src = self._generations.get(source_generation_id)
            if (
                src is not None
                and not src.is_terminal
                and not src.is_tool_response
                and not src.is_tool_acknowledgement
                and not src.is_retrieval_acknowledgement
                and not src.is_error_announcement
            ):
                src.state = "completed"
                src.superseded_by_generation_id = gen_id
                if src.audio_bytes_sent <= 0:
                    src.audio_completion_status = "superseded"
                src.completed_at = time.perf_counter()
                src.ended_wall_at = datetime.now(UTC)
            if self._active_llm_gen_id == source_generation_id:
                self._active_llm_gen_id = None
        self._generations[gen_id] = rec
        if strategy == "deterministic_direct":
            self.enqueue_tts_generation(gen_id)
            self._active_tts_gen_id = gen_id
        else:
            self._active_llm_gen_id = gen_id
        self._log(
            "tool_response_generation_created",
            turn_id=resolved_turn_id,
            generation_id=gen_id,
            source_generation_id=source_generation_id,
            tool_call_id=tool_call_id,
            strategy=strategy,
        )
        self._evict_old_records()
        return rec

    def start_tts_retry_generation(
        self,
        *,
        source_generation_id: int,
    ) -> GenerationRecord | None:
        """Allocate a single bounded fresh generation to retry a zero-audio TTS utterance.

        Never repeats business tool execution and allows at most one retry per
        source generation.
        """
        src = self._generations.get(source_generation_id)
        if src is None or src.is_cancelled_or_failed or src.tts_retry_count >= 1 or src.is_tts_retry:
            return None
        if src.audio_bytes_sent > 0 or src.tts_pcm_bytes_received > 0:
            return None
        src.tts_retry_count += 1
        src.superseded_by_generation_id = self._generation_counter + 1
        self._generation_counter += 1
        gen_id = self._generation_counter
        rec = GenerationRecord(
            session_id=self.session_id,
            turn_id=src.turn_id,
            generation_id=gen_id,
            state="synthesizing",
            spoken_text=src.spoken_text,
            assistant_text=src.assistant_text,
            is_tool_response=src.is_tool_response,
            tool_call_id=src.tool_call_id,
            tool_response_strategy=src.tool_response_strategy,
            tool_result_received_at=src.tool_result_received_at,
            is_tts_retry=True,
            retry_source_generation_id=source_generation_id,
            error_source_generation_id=source_generation_id,
        )
        self._generations[gen_id] = rec
        self.enqueue_tts_generation(gen_id)
        self._active_tts_gen_id = gen_id
        self.tts_retry_started += 1
        self._log(
            "tts_retry_started",
            turn_id=rec.turn_id,
            generation_id=gen_id,
            source_generation_id=source_generation_id,
        )
        self._evict_old_records()
        return rec

    def audio_integrity_summary(self) -> dict[str, int]:
        """Return bounded session-level M7.4.3.4 audio integrity and recovery counters."""
        return {
            "tts_zero_audio_detected": self.tts_zero_audio_detected,
            "tts_context_ownership_mismatch": self.tts_context_ownership_mismatch,
            "tts_retry_started": self.tts_retry_started,
            "tts_retry_completed": self.tts_retry_completed,
            "tts_retry_failed": self.tts_retry_failed,
            "playback_ack_rejected": self.playback_ack_rejected,
            "substantive_response_missing": self.substantive_response_missing,
            "required_tool_not_invoked": self.required_tool_not_invoked,
        }

    def get_generation(self, generation_id: int) -> GenerationRecord | None:
        return self._generations.get(generation_id)

    def get_committed_turn(self, turn_id: int) -> CommittedTurn | None:
        return self._committed_turns.get(turn_id)

    def is_context_cancelled(self, context_id: str | None) -> bool:
        if not context_id:
            return False
        if context_id in self._cancelled_tts_context_ids:
            return True
        mapped = self._tts_context_to_gen.get(context_id)
        if mapped is None:
            return False
        rec = self._generations.get(mapped)
        return rec is not None and rec.is_cancelled_or_failed

    def clear_stale_tombstones_on_fence(self) -> int:
        """Remove cancelled TTS tombstones predating ``_min_valid_generation_id`` after clear fence."""
        before = len(self._pending_tts_slots)
        kept: deque[tuple[int, bool]] = deque()
        for gid, cancelled in self._pending_tts_slots:
            if cancelled and gid < self._min_valid_generation_id:
                self._log("tombstone_cleared_at_fence", generation_id=gid)
                continue
            kept.append((gid, cancelled))
        self._pending_tts_slots = kept
        return before - len(kept)

    def enqueue_tts_generation(self, generation_id: int) -> None:
        """Register a generation whose text was just sent to TTS before ``TTSStartedFrame`` arrives."""
        if not self.is_generation_valid(generation_id):
            return
        rec = self._generations.get(generation_id)
        # Never re-enqueue a generation already claimed by a TTS context_id.
        if rec is None or rec.tts_context_id is not None:
            return
        if not any(gid == generation_id for gid, _ in self._pending_tts_slots):
            self._pending_tts_slots.append((generation_id, False))
            if len(self._pending_tts_slots) > MAX_COMPLETED_RECORDS:
                self._pending_tts_slots.popleft()

    def claim_pending_tts_generation(self, context_id: str | None) -> int | None:
        """Bind a new TTS ``context_id`` to the oldest pending TTS slot.

        If the oldest slot is a cancelled tombstone, consumes the tombstone and returns
        ``None`` so a delayed ``TTSStartedFrame`` from a cancelled generation can never
        claim the subsequent generation.
        """
        if context_id and context_id in self._tts_context_to_gen:
            return self._tts_context_to_gen[context_id]
        if context_id and context_id in self._cancelled_tts_context_ids:
            return None
        if not self._pending_tts_slots:
            return None
        candidate, cancelled = self._pending_tts_slots.popleft()
        if cancelled or not self.is_generation_valid(candidate):
            self._log(
                "tombstone_consumed_no_audio",
                generation_id=candidate,
                has_context_id=bool(context_id),
            )
            if context_id:
                self._cancelled_tts_context_ids.add(context_id)
                if len(self._cancelled_tts_context_ids) > MAX_COMPLETED_RECORDS * 2:
                    self._cancelled_tts_context_ids.pop()
            return None
        self._active_tts_gen_id = candidate
        if context_id:
            self.bind_tts_context(context_id, candidate)
        return candidate

    def bind_tts_context(self, context_id: str, generation_id: int) -> None:
        """Associate a native Pipecat TTS ``context_id`` with a ``generation_id``."""
        if not context_id or generation_id not in self._generations:
            return
        self._tts_context_to_gen[context_id] = generation_id
        rec = self._generations[generation_id]
        if rec.tts_context_id is None:
            rec.tts_context_id = context_id
        self._evict_old_records()

    def resolve_generation_for_tts(self, context_id: str | None) -> int | None:
        if context_id is not None:
            return self._tts_context_to_gen.get(context_id)
        if self._active_tts_gen_id is not None:
            return self._active_tts_gen_id
        return self._active_llm_gen_id

    def mark_vad_speech_started_raw(self, turn_id: int | None = None) -> int:
        tid = turn_id if turn_id is not None else self.ensure_user_turn()
        now = time.perf_counter()
        if tid not in self._vad_start_timestamps:
            self._vad_start_timestamps[tid] = now
        self._log("vad_speech_started_raw", turn_id=tid)
        return tid

    def mark_vad_speech_stopped_raw(self, turn_id: int | None = None) -> int:
        tid = turn_id if turn_id is not None else self.ensure_user_turn()
        now = time.perf_counter()
        # Always advance to the latest VAD stop within the same turn so continued
        # user speech is measured from the final speech stop, not an earlier pause.
        self._vad_stop_timestamps[tid] = now
        vad_start = self._vad_start_timestamps.get(tid)
        self._log(
            "vad_speech_stopped_raw",
            turn_id=tid,
            speech_duration_ms=_ms(vad_start, now),
        )
        return tid

    def mark_first_stt_interim(self, turn_id: int | None = None) -> int:
        tid = turn_id if turn_id is not None else self.ensure_user_turn()
        if tid not in self._first_interim_logged_turns:
            self._first_interim_logged_turns.add(tid)
            now = time.perf_counter()
            vad_start = self._vad_start_timestamps.get(tid)
            self._log(
                "first_stt_interim",
                turn_id=tid,
                vad_start_to_interim_ms=_ms(vad_start, now),
            )
            if len(self._first_interim_logged_turns) > MAX_COMPLETED_RECORDS * 2:
                self._first_interim_logged_turns.clear()
        return tid

    def record_stt_audio_stats(self, *, queue_size: int, dropped_frames: int) -> None:
        if dropped_frames > self._last_reported_stt_drops:
            delta = dropped_frames - self._last_reported_stt_drops
            self._last_reported_stt_drops = dropped_frames
            self._log(
                "stt_audio_queue_dropped",
                queue_size=queue_size,
                dropped_delta=delta,
                dropped_total=dropped_frames,
            )

    def mark_vad_speech_stopped(self, turn_id: int | None = None) -> int:
        tid = turn_id if turn_id is not None else self.ensure_user_turn()
        if tid not in self._vad_stop_timestamps:
            self._vad_stop_timestamps[tid] = time.perf_counter()
        self._log("vad_speech_stopped", turn_id=tid)
        return tid

    def mark_final_transcript(self, turn_id: int | None = None) -> int:
        had_active = self._active_user_turn_id is not None
        now = time.perf_counter()
        # Recover original turn ownership when a late final arrives shortly after
        # an empty_transcript abandonment AND no new independent utterance has started.
        if (
            turn_id is None
            and not had_active
            and self._last_abandoned_turn_id is not None
            and self._last_abandoned_at is not None
            and self._last_abandoned_reason == "empty_transcript"
            and (now - self._last_abandoned_at) <= 8.0
        ):
            recovered_tid = self._last_abandoned_turn_id
            abandoned_to_arrival_ms = _ms(self._last_abandoned_at, now)
            self._late_transcript_count += 1
            self._log(
                "stt_final_delayed",
                turn_id=recovered_tid,
                abandoned_to_arrival_ms=abandoned_to_arrival_ms,
                late_transcript_count=self._late_transcript_count,
            )
            self._log(
                "stt_turn_recovery_started",
                turn_id=recovered_tid,
            )
            self._active_user_turn_id = recovered_tid
            self._user_turn_timestamps[recovered_tid] = (now, None)
            self._last_abandoned_turn_id = None
            self._last_abandoned_at = None
            self._last_abandoned_reason = None
            self._log(
                "stt_turn_recovered",
                turn_id=recovered_tid,
                abandoned_to_arrival_ms=abandoned_to_arrival_ms,
            )
            tid = recovered_tid
        else:
            tid = turn_id if turn_id is not None else self.ensure_user_turn()
            # If a new independent utterance already started while an abandonment was
            # pending, do not steal the new turn ID — record orphaned telemetry instead.
            if (
                self._last_abandoned_turn_id is not None
                and self._last_abandoned_at is not None
                and (now - self._last_abandoned_at) <= 10.0
                and tid != self._last_abandoned_turn_id
            ):
                if tid in self._vad_start_timestamps:
                    self._log(
                        "stt_transcript_orphaned",
                        turn_id=tid,
                        originating_turn_id=self._last_abandoned_turn_id,
                        abandoned_reason=self._last_abandoned_reason,
                        abandoned_to_arrival_ms=_ms(self._last_abandoned_at, now),
                    )
                else:
                    self._late_transcript_count += 1
                    self._log(
                        "late_transcript_received",
                        turn_id=tid,
                        originating_turn_id=self._last_abandoned_turn_id,
                        abandoned_reason=self._last_abandoned_reason,
                        abandoned_to_arrival_ms=_ms(self._last_abandoned_at, now),
                        late_transcript_count=self._late_transcript_count,
                    )
                self._last_abandoned_turn_id = None
                self._last_abandoned_at = None
                self._last_abandoned_reason = None
            _, committed_at = self._user_turn_timestamps.get(tid, (None, None))
            self._user_turn_timestamps[tid] = (now, committed_at)
        vad_stop = self._vad_stop_timestamps.get(tid)
        self._log(
            "final_transcript_received",
            turn_id=tid,
            vad_stop_to_final_ms=_ms(vad_stop, now),
            has_vad_start=tid in self._vad_start_timestamps,
        )
        return tid

    def _evict_old_turns(self) -> None:
        if len(self._committed_turns) > MAX_COMPLETED_RECORDS:
            overflow = len(self._committed_turns) - MAX_COMPLETED_RECORDS
            resolved_ids = [
                tid for tid, ct in self._committed_turns.items() if ct.status != "pending"
            ]
            for tid in resolved_ids[:overflow]:
                removed = self._committed_turns.pop(tid, None)
                if removed and removed.user_message_ref is not None:
                    self._msg_id_to_turn_id.pop(id(removed.user_message_ref), None)

    def bind_turn_message(self, turn_id: int, user_message_ref: dict[str, Any] | None) -> None:
        """Bind a committed turn explicitly to its originating user message object identity."""
        ct = self._committed_turns.get(turn_id)
        if ct is not None and user_message_ref is not None:
            ct.user_message_ref = user_message_ref
            self._msg_id_to_turn_id[id(user_message_ref)] = turn_id

    def resolve_turn(
        self,
        turn_id: int,
        *,
        status: TurnResolutionStatus,
        reason: str | None = None,
    ) -> None:
        ct = self._committed_turns.get(turn_id)
        if ct is None or ct.status != "pending":
            return
        ct.status = status
        ct.resolution_reason = reason
        if self._latest_committed_turn_id == turn_id:
            self._latest_committed_turn_id = None
        if status == "abandoned":
            self._user_turn_timestamps.pop(turn_id, None)
            self._vad_stop_timestamps.pop(turn_id, None)
            self._log("user_turn_abandoned", turn_id=turn_id, reason=reason or "abandoned")
        elif status == "suppressed":
            self._user_turn_timestamps.pop(turn_id, None)
            self._vad_stop_timestamps.pop(turn_id, None)
            self._log("user_turn_suppressed", turn_id=turn_id, reason=reason or "suppressed")
        elif status == "cancelled":
            self._user_turn_timestamps.pop(turn_id, None)
            self._vad_stop_timestamps.pop(turn_id, None)
            self._log("user_turn_cancelled", turn_id=turn_id, reason=reason or "cancelled")
        self._evict_old_turns()

    def abandon_older_pending_turns(
        self, before_turn_id: int, *, reason: str = "superseded_without_llm_request"
    ) -> list[int]:
        """Abandon any unresolved committed turns strictly older than ``before_turn_id``."""
        abandoned: list[int] = []
        for tid, ct in list(self._committed_turns.items()):
            if ct.status == "pending" and tid < before_turn_id:
                self.resolve_turn(tid, status="abandoned", reason=reason)
                abandoned.append(tid)
        return abandoned

    def resolve_turn_for_message(self, user_message_ref: dict[str, Any] | None) -> int:
        """Resolve explicit ``turn_id`` via object identity first, never stealing older pending turns."""
        if user_message_ref is not None:
            mapped = self._msg_id_to_turn_id.get(id(user_message_ref))
            if mapped is not None:
                self.abandon_older_pending_turns(mapped)
                return mapped

        if self._latest_committed_turn_id is not None:
            ct = self._committed_turns.get(self._latest_committed_turn_id)
            if ct is not None and ct.status == "pending":
                if user_message_ref is not None and ct.user_message_ref is None:
                    self.bind_turn_message(ct.turn_id, user_message_ref)
                self.abandon_older_pending_turns(ct.turn_id)
                return ct.turn_id

        # No valid pending turn -> allocate a fresh turn_id (never reuse an orphan!).
        new_tid = self.ensure_user_turn()
        self.abandon_older_pending_turns(new_tid)
        return new_tid

    def suppress_pending_turn(
        self, *, turn_id: int | None = None, reason: str = "stop_command"
    ) -> int | None:
        """Mark the target (or latest) pending committed turn as suppressed."""
        tid = turn_id if turn_id is not None else self._latest_committed_turn_id
        if tid is None:
            self._log("standalone_pause_suppressed", reason=reason)
            return None
        self.resolve_turn(tid, status="suppressed", reason=reason)
        return tid

    def abandon_turn(self, turn_id: int, *, reason: str = "empty_transcript") -> None:
        """Explicitly abandon a turn (e.g., empty transcript or interim-only)."""
        self._last_abandoned_turn_id = turn_id
        self._last_abandoned_at = time.perf_counter()
        self._last_abandoned_reason = reason
        ct = self._committed_turns.get(turn_id)
        if ct is None:
            self._user_turn_timestamps.pop(turn_id, None)
            self._log(
                "user_turn_abandoned",
                turn_id=turn_id,
                reason=reason,
                has_vad_start=turn_id in self._vad_start_timestamps,
                has_vad_stop=turn_id in self._vad_stop_timestamps,
            )
            if self._active_user_turn_id == turn_id:
                self._active_user_turn_id = None
            return
        self.resolve_turn(turn_id, status="abandoned", reason=reason)
        if self._active_user_turn_id == turn_id:
            self._active_user_turn_id = None

    def abandon_pending_turns(self, *, reason: str = "session_end") -> list[int]:
        """Abandon all remaining pending committed turns cleanly."""
        abandoned: list[int] = []
        for tid, ct in list(self._committed_turns.items()):
            if ct.status == "pending":
                self.resolve_turn(tid, status="abandoned", reason=reason)
                abandoned.append(tid)
        return abandoned

    def mark_turn_committed(
        self,
        turn_id: int | None = None,
        *,
        user_message_ref: dict[str, Any] | None = None,
        transcript_text: str | None = None,
    ) -> int:
        tid = turn_id if turn_id is not None else self.ensure_user_turn()
        final_at, committed_at = self._user_turn_timestamps.get(tid, (None, None))
        if committed_at is None:
            committed_at = time.perf_counter()
            self._user_turn_timestamps[tid] = (final_at, committed_at)
            ct = CommittedTurn(
                turn_id=tid,
                user_message_ref=user_message_ref,
                transcript_text=transcript_text,
                final_transcript_at=final_at,
                committed_at=committed_at,
            )
            self._committed_turns[tid] = ct
            if user_message_ref is not None:
                self._msg_id_to_turn_id[id(user_message_ref)] = tid
            self._latest_committed_turn_id = tid
            vad_stop = self._vad_stop_timestamps.get(tid)
            self._log(
                "user_turn_committed",
                turn_id=tid,
                transcript_text=transcript_text,
                stt_final_to_commit_ms=_ms(final_at, committed_at),
                stt_speech_end_to_commit_ms=_ms(vad_stop, committed_at),
            )
            self._evict_old_turns()
        # Clear prior abandonment attribution once a valid turn commits.
        self._last_abandoned_turn_id = None
        self._last_abandoned_at = None
        self._last_abandoned_reason = None
        # Next user utterance will start a fresh user turn id.
        if self._active_user_turn_id == tid:
            self._active_user_turn_id = None
        return tid

    def mark_llm_request_started(
        self, generation_id: int | None = None
    ) -> GenerationRecord | None:
        rec = (
            self._resolve_generation(generation_id, prefer="llm")
            if generation_id is not None
            else self._ensure_generation_for_legacy_call(prefer="llm")
        )
        if rec is None or rec.is_terminal:
            return rec
        if rec.llm_request_started_at is None:
            rec.llm_request_started_at = time.perf_counter()
            rec.state = "generating"
            self._active_llm_gen_id = rec.generation_id
            self._log(
                "llm_request_started",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
            )
        return rec

    def mark_llm_first_token(
        self, generation_id: int | None = None
    ) -> GenerationRecord | None:
        rec = (
            self._resolve_generation(generation_id, prefer="llm")
            if generation_id is not None
            else self._ensure_generation_for_legacy_call(prefer="llm")
        )
        if rec is None or rec.is_terminal:
            return rec
        if rec.llm_first_token_at is None:
            rec.llm_first_token_at = time.perf_counter()
            self._log(
                "llm_first_token",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                duration_ms=_ms(rec.llm_request_started_at, rec.llm_first_token_at),
            )
        return rec

    def mark_llm_completed(
        self, generation_id: int | None = None, *, assistant_text: str = ""
    ) -> GenerationRecord | None:
        rec = self._resolve_generation(generation_id, prefer="llm")
        if rec is None or rec.is_terminal:
            return rec
        if rec.llm_completed_at is None:
            rec.llm_completed_at = time.perf_counter()
            rec.assistant_text = assistant_text
            self._log(
                "llm_completed",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                duration_ms=_ms(rec.llm_request_started_at, rec.llm_completed_at),
                word_count=len(assistant_text.split()) if assistant_text else 0,
            )
        if self._active_llm_gen_id == rec.generation_id:
            self._active_llm_gen_id = None
        return rec

    def mark_tts_first_text(
        self,
        generation_id: int | None = None,
        *,
        context_id: str | None = None,
    ) -> GenerationRecord | None:
        rec = (
            self._resolve_generation(generation_id, context_id=context_id, prefer="tts")
            if (generation_id is not None or context_id is not None)
            else self._ensure_generation_for_legacy_call(prefer="llm")
        )
        if rec is None or rec.is_terminal:
            return rec
        if rec.tts_first_text_at is None:
            rec.tts_first_text_at = time.perf_counter()
            if rec.state in ("pending", "generating"):
                rec.state = "synthesizing"
            self._active_tts_gen_id = rec.generation_id
            if context_id is not None:
                self.bind_tts_context(context_id, rec.generation_id)
            self._log(
                "tts_first_text_submitted",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
            )
        return rec

    def record_tts_ttfb_ms(
        self,
        value_ms: float,
        *,
        generation_id: int | None = None,
        context_id: str | None = None,
    ) -> None:
        rec = (
            self._resolve_generation(generation_id, context_id=context_id, prefer="tts")
            if (generation_id is not None or context_id is not None)
            else self._ensure_generation_for_legacy_call(prefer="tts")
        )
        if rec is None or rec.is_terminal:
            return
        # Reject stale TTFB reports that arrive before this generation has ever
        # submitted text to TTS (e.g., an unstopped timer from a failed greeting).
        if (
            rec.tts_first_text_at is None
            and rec.first_tts_submission_at is None
            and rec.tts_first_audio_at is None
        ):
            self._log(
                "tts_ttfb_ignored_before_tts_start",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                duration_ms=round(value_ms, 2),
                source="pipecat_metrics_frame",
            )
            return
        if rec.tts_ttfb_ms is None:
            rec.tts_ttfb_ms = round(value_ms, 2)
            self._log(
                "tts_ttfb_reported",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                duration_ms=rec.tts_ttfb_ms,
                source="pipecat_metrics_frame",
            )

    def mark_tts_first_audio(
        self,
        generation_id: int | None = None,
        *,
        context_id: str | None = None,
        num_bytes: int = 0,
    ) -> GenerationRecord | None:
        rec = (
            self._resolve_generation(generation_id, context_id=context_id, prefer="tts")
            if (generation_id is not None or context_id is not None)
            else self._ensure_generation_for_legacy_call(prefer="tts")
        )
        if rec is None or rec.is_terminal:
            return rec
        if rec.tts_first_audio_at is None:
            rec.tts_first_audio_at = time.perf_counter()
            if rec.state in ("pending", "generating"):
                rec.state = "synthesizing"
            self._active_tts_gen_id = rec.generation_id
            self._log(
                "tts_first_audio_received",
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                duration_ms=_ms(rec.tts_first_text_at, rec.tts_first_audio_at),
            )
        if num_bytes > 0:
            rec.tts_pcm_frames_received += 1
            rec.tts_pcm_bytes_received += num_bytes
            if context_id and rec.audio_context_id is None:
                rec.audio_context_id = context_id
            self._enqueue_pending_audio(rec.generation_id, num_bytes)
        return rec

    def _enqueue_pending_audio(self, generation_id: int, num_bytes: int) -> None:
        if self._pending_audio_bytes and self._pending_audio_bytes[-1][0] == generation_id:
            self._pending_audio_bytes[-1][1] += num_bytes
            return
        if len(self._pending_audio_bytes) >= MAX_PENDING_AUDIO_CHUNKS:
            self._pending_audio_bytes.popleft()
        self._pending_audio_bytes.append([generation_id, num_bytes])

    def record_audio_sent(
        self, num_bytes: int, *, generation_id: int | None = None
    ) -> int | None:
        """Attribute outbound PCM bytes to the originating generation via FIFO queue.

        Returns ``None`` when attribution cannot be established (e.g., startup
        silence or stale/untracked audio) rather than attaching to the latest turn.
        """
        if num_bytes <= 0:
            return None

        attributed_gen_id: int | None = generation_id
        if attributed_gen_id is None:
            if not self._pending_audio_bytes:
                return None
            head = self._pending_audio_bytes[0]
            attributed_gen_id = head[0]
            remaining = num_bytes
            while remaining > 0 and self._pending_audio_bytes:
                entry = self._pending_audio_bytes[0]
                if entry[1] <= remaining:
                    remaining -= entry[1]
                    self._pending_audio_bytes.popleft()
                else:
                    entry[1] -= remaining
                    remaining = 0

        rec = self._generations.get(attributed_gen_id)
        if rec is None or rec.is_terminal:
            return None

        # Never record first_audio_sent before TTS audio receipt for this generation.
        if rec.tts_first_audio_at is None:
            return None

        if rec.first_audio_sent_at is None:
            now = time.perf_counter()
            if now >= rec.tts_first_audio_at:
                rec.first_audio_sent_at = now
                self._log(
                    "first_audio_sent",
                    turn_id=rec.turn_id,
                    generation_id=rec.generation_id,
                    duration_ms=_ms(rec.turn_committed_at, rec.first_audio_sent_at),
                    tts_to_sent_ms=_ms(rec.tts_first_audio_at, rec.first_audio_sent_at),
                )
                if rec.is_tool_response:
                    self._log(
                        "tool_response_first_audio_sent",
                        turn_id=rec.turn_id,
                        generation_id=rec.generation_id,
                        tool_call_id=rec.tool_call_id,
                        strategy=rec.tool_response_strategy,
                        duration_ms=_ms(rec.tool_result_received_at, rec.first_audio_sent_at),
                    )
        return rec.generation_id

    def mark_first_audio_sent(self) -> None:
        """Legacy helper attributing to the currently active generation if TTS arrived."""
        rec = self._resolve_generation(prefer="tts")
        if rec is not None and not rec.is_terminal and rec.tts_first_audio_at is not None:
            self.record_audio_sent(1, generation_id=rec.generation_id)

    def cancel_generation(
        self,
        generation_id: int,
        *,
        interrupted: bool = False,
        spoken_text: str = "",
    ) -> GenerationRecord | None:
        """Mark a generation cancelled or interrupted and drop its queued audio tracking."""
        rec = self._generations.get(generation_id)
        if rec is None or rec.is_terminal:
            return rec
        rec.state = "interrupted" if interrupted else "cancelled"
        rec.cancelled_at = time.perf_counter()
        rec.ended_wall_at = datetime.now(UTC)
        if spoken_text:
            rec.spoken_text = spoken_text
        self._min_valid_generation_id = max(
            self._min_valid_generation_id, rec.generation_id + 1
        )
        self._pending_audio_bytes = deque(
            item for item in self._pending_audio_bytes if item[0] != generation_id
        )
        if self._active_llm_gen_id == generation_id:
            self._active_llm_gen_id = None
        if self._active_tts_gen_id == generation_id:
            self._active_tts_gen_id = None
        summary = rec.summary()
        self._completed_turns.append(summary)
        self._log("generation_cancelled", **summary)
        self._evict_old_records()
        return rec

    def record_llm_attempt_metadata(self, generation_id: int, **fields: Any) -> None:
        """Update LLM provider/failover observability fields on a generation record."""
        rec = self._generations.get(generation_id)
        if rec is None:
            return
        allowed = (
            "requested_provider",
            "requested_model",
            "effective_provider",
            "effective_model",
            "attempt_count",
            "fallback_count",
            "fallback_reason",
            "provider_error_code",
            "provider_attempt_duration_ms",
            "fallback_delay_ms",
            "effective_llm_ttft_ms",
            "total_llm_ttft_ms",
            "generation_failure_status",
            "provider_headers_ms",
            "first_token_timeout_ms",
            "first_token_timed_out",
            "orchestration_total_ms",
            "time_to_first_speakable_text_ms",
            "time_to_first_audio_ms",
        )
        for key in allowed:
            if key in fields and fields[key] is not None:
                setattr(rec, key, fields[key])

    def mark_generation_failed(
        self,
        generation_id: int,
        *,
        error_code: str,
        failure_status: str = "provider_failure",
    ) -> GenerationRecord | None:
        """Mark a generation as failed so silent failures are never recorded as completed."""
        rec = self._generations.get(generation_id)
        if rec is None or rec.is_terminal:
            return rec
        rec.state = "failed"
        rec.provider_error_code = error_code
        rec.generation_failure_status = failure_status
        rec.completed_at = time.perf_counter()
        rec.ended_wall_at = datetime.now(UTC)
        if self._active_llm_gen_id == generation_id:
            self._active_llm_gen_id = None
        if self._active_tts_gen_id == generation_id:
            self._active_tts_gen_id = None
        summary = rec.summary()
        self._completed_turns.append(summary)
        self._log("provider_failure", **summary)
        self._evict_old_records()
        return rec

    def complete_generation(
        self, generation_id: int | None = None
    ) -> dict[str, object] | None:
        """Finalize a generation exactly once and record its bounded summary."""
        rec = self._resolve_generation(generation_id, prefer="tts")
        if rec is None or rec.is_terminal:
            return None
        rec.state = "completed"
        rec.completed_at = time.perf_counter()
        rec.ended_wall_at = datetime.now(UTC)
        if self._active_llm_gen_id == rec.generation_id:
            self._active_llm_gen_id = None
        if self._active_tts_gen_id == rec.generation_id:
            self._active_tts_gen_id = None
        summary = rec.summary()
        self._completed_turns.append(summary)
        self._log("turn_completed", **summary)
        self._evict_old_records()
        return summary

    def complete_turn(self) -> dict[str, object] | None:
        """Backwards-compatible wrapper finalizing the active generation."""
        return self.complete_generation()

    def _finalize_superseded_ack(self, rec: GenerationRecord) -> None:
        """Finalize a generation whose browser playback_completed ack never arrived."""
        rec.state = "completed"
        rec.completed_at = time.perf_counter()
        rec.ended_wall_at = datetime.now(UTC)
        if self._active_llm_gen_id == rec.generation_id:
            self._active_llm_gen_id = None
        if self._active_tts_gen_id == rec.generation_id:
            self._active_tts_gen_id = None
        summary = rec.summary()
        summary["completion_reason"] = "superseded_without_ack"
        self._completed_turns.append(summary)
        self._log("playback_ack_superseded", **summary)

    def mark_cleanup_started(self) -> None:
        if self.cleanup_started_at is None:
            self.cleanup_started_at = time.perf_counter()
            self._log("session_cleanup_started")

    def mark_cleanup_completed(
        self,
        *,
        pipeline_shutdown_duration_ms: float | None = None,
        provider_cleanup_duration_ms: float | None = None,
    ) -> float | None:
        if self.cleanup_started_at is None:
            return None
        if self.cleanup_completed_at is None:
            self.flush_stale_audio_summaries()
            self.abandon_pending_turns(reason="session_cleanup")
            self.cleanup_completed_at = time.perf_counter()
            duration = _ms(self.cleanup_started_at, self.cleanup_completed_at)
            extra: dict[str, object] = {}
            if pipeline_shutdown_duration_ms is not None:
                extra["pipeline_shutdown_duration_ms"] = pipeline_shutdown_duration_ms
            if provider_cleanup_duration_ms is not None:
                extra["provider_cleanup_duration_ms"] = provider_cleanup_duration_ms
            self._log("session_cleanup_completed", duration_ms=duration, **extra)
            return duration
        return _ms(self.cleanup_started_at, self.cleanup_completed_at)
