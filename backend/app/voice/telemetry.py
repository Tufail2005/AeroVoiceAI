"""Non-blocking, bounded asynchronous telemetry persistence for voice sessions.

Guarantees:
- Zero awaited DB writes on the real-time audio/token/transcript hot path.
- Zero held DB connections during an active voice call.
- Bounded memory & queue capacity; critical session lifecycle snapshots are
  never dropped during diagnostic event backpressure.
- Monotonic ``snapshot_seq`` prevents delayed retries from overwriting newer
  or terminal session state.
- Privacy-safe: transcripts are forced to ``None`` unless
  ``ENABLE_TRANSCRIPT_STORAGE=true``; secrets, raw audio, embeddings, and
  unrestricted tool arguments are never persisted.
- Telemetry failures never break voice calls or cause duplicate business actions.
"""

import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.db.models import (
    VoiceGeneration,
    VoiceInterruptionEvent,
    VoiceRetrievalEvent,
    VoiceSession,
    VoiceToolEvent,
    VoiceTurn,
)
from app.db.session import DatabaseManager, set_transaction_identity

logger = logging.getLogger(__name__)

_SECRET_PATTERN = re.compile(
    r"(?i)(bearer\s+[a-z0-9._\-]+|api[_-]?key\s*[:=]\s*\S+|password\s*[:=]\s*\S+|eyJ[a-zA-Z0-9._\-]{10,})"
)

MAX_SUMMARY_CHARS = 240
MAX_SOURCES_PER_RETRIEVAL = 8
MAX_TRANSCRIPT_CHARS = 4000


def _now_utc() -> datetime:
    return datetime.now(UTC)


def sanitize_text(value: str | None, *, max_chars: int = MAX_SUMMARY_CHARS) -> str | None:
    """Strip secret-like tokens and cap length."""
    if not value:
        return None
    cleaned = _SECRET_PATTERN.sub("[redacted]", str(value)).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _clamp_non_neg_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f < 0 or f != f or f == float("inf"):
        return None
    return round(f, 2)


def _clamp_non_neg_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        i = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, i)


def sanitize_retrieval_sources(sources: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Persist bounded source metadata only — never full document chunks or embeddings."""
    if not sources:
        return []
    out: list[dict[str, Any]] = []
    for item in sources[:MAX_SOURCES_PER_RETRIEVAL]:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "document_id": str(item.get("document_id", ""))[:64] or None,
                "document_title": sanitize_text(item.get("document_title"), max_chars=160),
                "page_start": item.get("page_start") if isinstance(item.get("page_start"), int) else None,
                "page_end": item.get("page_end") if isinstance(item.get("page_end"), int) else None,
                "section_title": sanitize_text(item.get("section_title"), max_chars=160),
                "chunk_type": sanitize_text(item.get("chunk_type"), max_chars=40),
                "rrf_score": _clamp_non_neg_float(item.get("rrf_score")),
                "semantic_distance": _clamp_non_neg_float(item.get("semantic_distance")),
                "fts_rank": _clamp_non_neg_float(item.get("fts_rank")),
            }
        )
    return out


def map_end_reason_to_status(end_reason: str) -> str:
    """Distinguish clean completion, client disconnect, timeout, shutdown, and pipeline failure."""
    normalized = (end_reason or "").strip().lower()
    if normalized in ("completed", "client_ended"):
        return "completed"
    if normalized in ("client_disconnected", "disconnected"):
        return "disconnected"
    if normalized in ("timeout", "session_timeout", "idle_timeout"):
        return "timed_out"
    if normalized in ("cancelled", "server_shutdown", "server_interrupted"):
        return "server_interrupted"
    if normalized in ("error", "pipeline_error", "failed"):
        return "failed"
    return "completed"


@dataclass(slots=True)
class TelemetryStats:
    """Process-level observability counters for telemetry persistence."""

    batches_written: int = 0
    events_written: int = 0
    persistence_failures: int = 0
    dropped_events: int = 0
    retry_count: int = 0
    incomplete_sessions: int = 0
    last_flush_duration_ms: float = 0.0
    last_batch_size: int = 0
    current_queue_depth: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "telemetry_queue_depth": self.current_queue_depth,
            "telemetry_batch_size": self.last_batch_size,
            "telemetry_flush_duration_ms": self.last_flush_duration_ms,
            "telemetry_persistence_failures": self.persistence_failures,
            "telemetry_dropped_events": self.dropped_events,
            "telemetry_incomplete_sessions": self.incomplete_sessions,
            "telemetry_retry_count": self.retry_count,
            "telemetry_batches_written": self.batches_written,
            "telemetry_events_written": self.events_written,
        }


@dataclass(slots=True)
class _QueuedEvent:
    kind: str  # "turn" | "generation" | "retrieval" | "tool" | "interruption"
    payload: dict[str, Any]


@dataclass(slots=True)
class SessionTelemetryCollector:
    """Lightweight per-session telemetry collector backed by a bounded async flush loop."""

    session_id: uuid.UUID
    organization_id: uuid.UUID
    agent_id: uuid.UUID | None
    user_id: uuid.UUID
    agent_name_snapshot: str
    voice_id_snapshot: str
    db: DatabaseManager
    enabled: bool = True
    store_transcripts: bool = False
    queue_max_size: int = 256
    batch_size: int = 25
    flush_interval_seconds: float = 2.0
    write_timeout_seconds: float = 4.0
    max_retries: int = 2

    started_at: datetime = field(default_factory=_now_utc)
    ready_at: datetime | None = None
    ended_at: datetime | None = None
    status: str = "initializing"
    end_reason: str | None = None
    is_terminal: bool = False
    telemetry_status: str = "partial"
    init_metrics: dict[str, Any] = field(default_factory=dict)

    total_user_turns: int = 0
    total_assistant_generations: int = 0
    confirmed_interruptions: int = 0
    temporary_pauses: int = 0
    recovered_pauses: int = 0
    rag_query_count: int = 0
    tool_execution_count: int = 0
    error_count: int = 0

    _snapshot_seq: int = 0
    _seen_turns: set[int] = field(default_factory=set)
    _seen_generations: set[int] = field(default_factory=set)
    _seen_interruptions: set[int] = field(default_factory=set)
    _seen_pauses: set[int] = field(default_factory=set)
    _seen_recovered: set[int] = field(default_factory=set)
    _seen_rag: set[str] = field(default_factory=set)
    _seen_tools: set[str] = field(default_factory=set)

    _queue: asyncio.Queue[_QueuedEvent] | None = None
    _pending_snapshot: dict[str, Any] | None = None
    _flush_task: asyncio.Task[None] | None = None
    _flush_lock: asyncio.Lock | None = None
    _closed: bool = False
    _session_row_created: bool = False
    _session_deleted: bool = False
    _had_failure: bool = False
    _had_drop: bool = False
    stats: TelemetryStats = field(default_factory=TelemetryStats)

    def __post_init__(self) -> None:
        self._queue = asyncio.Queue(maxsize=max(16, self.queue_max_size))
        self._flush_lock = asyncio.Lock()

    @property
    def _active(self) -> bool:
        return self.enabled and self.db.is_configured

    def start(self) -> None:
        """Queue initial session snapshot and start background periodic flusher."""
        if not self._active or self._flush_task is not None:
            return
        self._stage_snapshot()
        try:
            loop = asyncio.get_running_loop()
            self._flush_task = loop.create_task(
                self._run_flush_loop(),
                name=f"telemetry-{self.session_id}",
            )
        except RuntimeError:
            pass

    def _build_snapshot(self) -> dict[str, Any]:
        self._snapshot_seq += 1
        duration_ms: int | None = None
        if self.ended_at is not None:
            duration_ms = max(0, int((self.ended_at - self.started_at).total_seconds() * 1000))
        if self._had_drop or self._had_failure:
            t_status = "degraded"
        elif self.is_terminal:
            t_status = "complete"
        else:
            t_status = "partial"
        self.telemetry_status = t_status
        return {
            "id": self.session_id,
            "organization_id": self.organization_id,
            "agent_id": self.agent_id,
            "user_id": self.user_id,
            "agent_name_snapshot": self.agent_name_snapshot[:80],
            "voice_id_snapshot": self.voice_id_snapshot[:80],
            "started_at": self.started_at,
            "ready_at": self.ready_at,
            "ended_at": self.ended_at,
            "duration_ms": duration_ms,
            "status": self.status,
            "end_reason": sanitize_text(self.end_reason, max_chars=80),
            "transcripts_retained": self.store_transcripts,
            "total_user_turns": self.total_user_turns,
            "total_assistant_generations": self.total_assistant_generations,
            "confirmed_interruptions": self.confirmed_interruptions,
            "temporary_pauses": self.temporary_pauses,
            "recovered_pauses": self.recovered_pauses,
            "rag_query_count": self.rag_query_count,
            "tool_execution_count": self.tool_execution_count,
            "error_count": self.error_count,
            "telemetry_status": t_status,
            "init_metrics": dict(self.init_metrics),
            "snapshot_seq": self._snapshot_seq,
            "is_terminal": self.is_terminal,
            "updated_at": _now_utc(),
        }

    def _stage_snapshot(self) -> None:
        if not self._active:
            return
        self._pending_snapshot = self._build_snapshot()

    def _enqueue(self, kind: str, payload: dict[str, Any]) -> None:
        if not self._active or self._closed or self._queue is None:
            return
        try:
            self._queue.put_nowait(_QueuedEvent(kind=kind, payload=payload))
            self.stats.current_queue_depth = self._queue.qsize()
        except asyncio.QueueFull:
            self._had_drop = True
            self.stats.dropped_events += 1
            self.stats.current_queue_depth = self._queue.qsize()
            # Keep critical session snapshot updated even under backpressure.
            self._stage_snapshot()

    def record_init_metrics(self, metrics_map: dict[str, Any]) -> None:
        """Record session initialization timings (monotonic durations only)."""
        allowed = {
            "ws_accept_to_auth_ms",
            "auth_ms",
            "jwt_verify_ms",
            "db_bootstrap_ms",
            "db_acquire_ms",
            "identity_ms",
            "agent_load_ms",
            "knowledge_config_ms",
            "tool_config_ms",
            "pipeline_build_ms",
            "post_auth_ready_ms",
            "total_server_init_ms",
            "session_ready_ms",
            "cold_start",
        }
        for k, v in metrics_map.items():
            if k in allowed:
                if k == "cold_start":
                    self.init_metrics[k] = bool(v)
                else:
                    self.init_metrics[k] = _clamp_non_neg_float(v)
        self._stage_snapshot()

    def mark_active(self) -> None:
        if self.is_terminal:
            return
        self.ready_at = self.ready_at or _now_utc()
        self.status = "active"
        self._stage_snapshot()

    def record_error(self) -> None:
        self.error_count += 1
        self._stage_snapshot()

    def record_turn(
        self,
        *,
        turn_id: int,
        status: str = "pending",
        transcript_text: str | None = None,
        committed_at: datetime | None = None,
        resolution_reason: str | None = None,
        timing_metrics: dict[str, Any] | None = None,
    ) -> None:
        if turn_id < 1:
            return
        if turn_id not in self._seen_turns:
            self._seen_turns.add(turn_id)
            self.total_user_turns = len(self._seen_turns)
        stored_text = (
            sanitize_text(transcript_text, max_chars=MAX_TRANSCRIPT_CHARS)
            if self.store_transcripts
            else None
        )
        self._enqueue(
            "turn",
            {
                "id": uuid.uuid4(),
                "session_id": self.session_id,
                "organization_id": self.organization_id,
                "agent_id": self.agent_id,
                "turn_id": turn_id,
                "transcript_text": stored_text,
                "committed_at": committed_at or _now_utc(),
                "status": status,
                "resolution_reason": sanitize_text(resolution_reason, max_chars=120),
                "timing_metrics": dict(timing_metrics or {}),
                "updated_at": _now_utc(),
            },
        )
        self._stage_snapshot()

    def record_generation(
        self,
        *,
        generation_id: int,
        turn_id: int | None = None,
        generation_type: str = "response",
        turn_category: str = "ordinary",
        response_text: str | None = None,
        completion_status: str = "completed",
        interruption_reason: str | None = None,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
        server_tx_status: str = "not_started",
        browser_playback_status: str = "not_applicable",
        latency_metrics: dict[str, Any] | None = None,
    ) -> None:
        if generation_id < 1:
            return
        if generation_id not in self._seen_generations:
            self._seen_generations.add(generation_id)
            self.total_assistant_generations = len(self._seen_generations)
        stored_text = (
            sanitize_text(response_text, max_chars=MAX_TRANSCRIPT_CHARS)
            if self.store_transcripts
            else None
        )
        self._enqueue(
            "generation",
            {
                "id": uuid.uuid4(),
                "session_id": self.session_id,
                "organization_id": self.organization_id,
                "agent_id": self.agent_id,
                "turn_id": turn_id,
                "generation_id": generation_id,
                "generation_type": generation_type,
                "turn_category": turn_category,
                "response_text": stored_text,
                "completion_status": completion_status,
                "interruption_reason": sanitize_text(interruption_reason, max_chars=120),
                "started_at": started_at,
                "completed_at": completed_at,
                "server_tx_status": server_tx_status,
                "browser_playback_status": browser_playback_status,
                "latency_metrics": dict(latency_metrics or {}),
                "updated_at": _now_utc(),
            },
        )
        self._stage_snapshot()

    def record_retrieval(
        self,
        *,
        event_key: str,
        turn_id: int | None = None,
        generation_id: int | None = None,
        status: str = "completed",
        strategy: str | None = "hybrid_rrf",
        evidence_status: str | None = None,
        embedding_ms: float | None = None,
        vector_search_ms: float | None = None,
        fts_search_ms: float | None = None,
        fusion_ms: float | None = None,
        total_ms: float | None = None,
        cancel_to_cleanup_ms: float | None = None,
        candidate_count: int = 0,
        selected_count: int = 0,
        sources: list[dict[str, Any]] | None = None,
        reason: str | None = None,
    ) -> None:
        key = sanitize_text(event_key, max_chars=120) or str(uuid.uuid4())
        if status in ("completed", "cancelled", "failed", "timeout") and key not in self._seen_rag:
            self._seen_rag.add(key)
            self.rag_query_count = len(self._seen_rag)
        self._enqueue(
            "retrieval",
            {
                "id": uuid.uuid4(),
                "session_id": self.session_id,
                "organization_id": self.organization_id,
                "agent_id": self.agent_id,
                "turn_id": turn_id,
                "generation_id": generation_id,
                "event_key": key,
                "status": status,
                "strategy": sanitize_text(strategy, max_chars=60),
                "evidence_status": sanitize_text(evidence_status, max_chars=40),
                "embedding_ms": _clamp_non_neg_float(embedding_ms),
                "vector_search_ms": _clamp_non_neg_float(vector_search_ms),
                "fts_search_ms": _clamp_non_neg_float(fts_search_ms),
                "fusion_ms": _clamp_non_neg_float(fusion_ms),
                "total_ms": _clamp_non_neg_float(total_ms),
                "cancel_to_cleanup_ms": _clamp_non_neg_float(cancel_to_cleanup_ms),
                "candidate_count": _clamp_non_neg_int(candidate_count),
                "selected_count": _clamp_non_neg_int(selected_count),
                "sources": sanitize_retrieval_sources(sources),
                "reason": sanitize_text(reason, max_chars=120),
            },
        )
        self._stage_snapshot()

    def record_tool_event(
        self,
        *,
        execution_id: str,
        tool_name: str,
        execution_status: str,
        turn_id: int | None = None,
        generation_id: int | None = None,
        confirmation_status: str | None = None,
        booking_reference: str | None = None,
        auth_duration_ms: float | None = None,
        execution_duration_ms: float | None = None,
        sanitized_summary: str | None = None,
        error_code: str | None = None,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
    ) -> None:
        exec_id = sanitize_text(execution_id, max_chars=128) or str(uuid.uuid4())
        if exec_id not in self._seen_tools:
            self._seen_tools.add(exec_id)
            self.tool_execution_count = len(self._seen_tools)
        self._enqueue(
            "tool",
            {
                "id": uuid.uuid4(),
                "session_id": self.session_id,
                "organization_id": self.organization_id,
                "agent_id": self.agent_id,
                "turn_id": turn_id,
                "generation_id": generation_id,
                "execution_id": exec_id,
                "tool_name": sanitize_text(tool_name, max_chars=80) or "unknown",
                "execution_status": execution_status,
                "confirmation_status": sanitize_text(confirmation_status, max_chars=60),
                "booking_reference": sanitize_text(booking_reference, max_chars=40),
                "auth_duration_ms": _clamp_non_neg_float(auth_duration_ms),
                "execution_duration_ms": _clamp_non_neg_float(execution_duration_ms),
                "sanitized_summary": sanitize_text(sanitized_summary, max_chars=MAX_SUMMARY_CHARS),
                "error_code": sanitize_text(error_code, max_chars=80),
                "started_at": started_at,
                "completed_at": completed_at or _now_utc(),
            },
        )
        self._stage_snapshot()

    def record_interruption(
        self,
        *,
        candidate_id: int,
        interrupted_generation_id: int | None = None,
        decision: str = "pending",
        reason: str | None = None,
        onset_at: datetime | None = None,
        pause_requested: bool = False,
        pause_acknowledged: bool = False,
        resume_requested: bool = False,
        resume_acknowledged: bool = False,
        cancellation_requested: bool = False,
        playback_cleared: bool = False,
        candidate_duration_ms: float | None = None,
        cancellation_latency_ms: float | None = None,
        recovery_latency_ms: float | None = None,
        pause_to_resume_ms: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if candidate_id < 1:
            return
        if pause_requested and candidate_id not in self._seen_pauses:
            self._seen_pauses.add(candidate_id)
            self.temporary_pauses = len(self._seen_pauses)
        if decision == "confirmed" and candidate_id not in self._seen_interruptions:
            self._seen_interruptions.add(candidate_id)
            self.confirmed_interruptions = len(self._seen_interruptions)
        if decision == "recovered" and candidate_id not in self._seen_recovered:
            self._seen_recovered.add(candidate_id)
            self.recovered_pauses = len(self._seen_recovered)
        safe_meta = {
            str(k)[:40]: v
            for k, v in (metadata or {}).items()
            if isinstance(v, (bool, int, float, str)) or v is None
        }
        self._enqueue(
            "interruption",
            {
                "id": uuid.uuid4(),
                "session_id": self.session_id,
                "organization_id": self.organization_id,
                "agent_id": self.agent_id,
                "candidate_id": candidate_id,
                "interrupted_generation_id": interrupted_generation_id,
                "decision": decision,
                "reason": sanitize_text(reason, max_chars=120),
                "onset_at": onset_at,
                "pause_requested": bool(pause_requested),
                "pause_acknowledged": bool(pause_acknowledged),
                "resume_requested": bool(resume_requested),
                "resume_acknowledged": bool(resume_acknowledged),
                "cancellation_requested": bool(cancellation_requested),
                "playback_cleared": bool(playback_cleared),
                "candidate_duration_ms": _clamp_non_neg_float(candidate_duration_ms),
                "cancellation_latency_ms": _clamp_non_neg_float(cancellation_latency_ms),
                "recovery_latency_ms": _clamp_non_neg_float(recovery_latency_ms),
                "pause_to_resume_ms": _clamp_non_neg_float(pause_to_resume_ms),
                "event_metadata": safe_meta,
            },
        )
        self._stage_snapshot()

    async def _run_flush_loop(self) -> None:
        while not self._closed:
            try:
                await asyncio.sleep(self.flush_interval_seconds)
                await self.flush_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "telemetry_flush_loop_error",
                    extra={"session_id": str(self.session_id), "exception_type": type(exc).__name__},
                )

    def _drain_batch(self) -> tuple[dict[str, Any] | None, list[_QueuedEvent]]:
        snapshot = self._pending_snapshot
        self._pending_snapshot = None
        events: list[_QueuedEvent] = []
        if self._queue is not None:
            while len(events) < self.batch_size:
                try:
                    events.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            self.stats.current_queue_depth = self._queue.qsize()
        return snapshot, events

    async def _persist_batch(
        self,
        snapshot: dict[str, Any] | None,
        events: list[_QueuedEvent],
    ) -> None:
        if snapshot is None and not events:
            return
        async with asyncio.timeout(self.write_timeout_seconds):
            session_factory = self.db.session_factory()
            async with session_factory() as db_sess:
                async with db_sess.begin():
                    await set_transaction_identity(db_sess, self.user_id)
                    if self._session_deleted:
                        return
                    if snapshot is not None:
                        if not self._session_row_created:
                            stmt = pg_insert(VoiceSession).values(**snapshot)
                            update_cols = {
                                k: stmt.excluded[k]
                                for k in snapshot
                                if k not in ("id", "organization_id", "user_id", "started_at", "created_at")
                            }
                            # Never let an older snapshot overwrite a newer or terminal state.
                            stmt = stmt.on_conflict_do_update(
                                index_elements=[VoiceSession.id],
                                set_=update_cols,
                                where=text(
                                    "(voice_sessions.is_terminal = false AND EXCLUDED.is_terminal = true) OR "
                                    "(voice_sessions.is_terminal = false AND voice_sessions.snapshot_seq < EXCLUDED.snapshot_seq)"
                                ),
                            )
                            await db_sess.execute(stmt)
                            self._session_row_created = True
                        else:
                            # Never resurrect a session that was deleted after creation.
                            exists = (
                                await db_sess.execute(
                                    text("SELECT 1 FROM voice_sessions WHERE id = :id"),
                                    {"id": self.session_id},
                                )
                            ).scalar_one_or_none()
                            if exists is None:
                                self._session_deleted = True
                                self._closed = True
                                return
                            update_vals = {
                                k: snapshot[k]
                                for k in snapshot
                                if k not in ("id", "organization_id", "user_id", "started_at", "created_at")
                            }
                            await db_sess.execute(
                                update(VoiceSession)
                                .where(
                                    VoiceSession.id == self.session_id,
                                    text(
                                        "(voice_sessions.is_terminal = false AND :next_terminal = true) OR "
                                        "(voice_sessions.is_terminal = false AND voice_sessions.snapshot_seq < :next_seq)"
                                    ).bindparams(
                                        next_terminal=bool(snapshot["is_terminal"]),
                                        next_seq=int(snapshot["snapshot_seq"]),
                                    ),
                                )
                                .values(**update_vals)
                            )

                    # Batch upserts per table (deduplicating by conflict key, keeping latest)
                    # to collapse N sequential SQL round trips into at most 5 statements.
                    by_kind: dict[str, dict[Any, dict[str, Any]]] = {
                        "turn": {},
                        "generation": {},
                        "retrieval": {},
                        "tool": {},
                        "interruption": {},
                    }
                    for ev in events:
                        if ev.kind == "turn":
                            by_kind["turn"][ev.payload["turn_id"]] = ev.payload
                        elif ev.kind == "generation":
                            by_kind["generation"][ev.payload["generation_id"]] = ev.payload
                        elif ev.kind == "retrieval":
                            by_kind["retrieval"][ev.payload["event_key"]] = ev.payload
                        elif ev.kind == "tool":
                            by_kind["tool"][ev.payload["execution_id"]] = ev.payload
                        elif ev.kind == "interruption":
                            by_kind["interruption"][ev.payload["candidate_id"]] = ev.payload

                    if by_kind["turn"]:
                        stmt = pg_insert(VoiceTurn).values(list(by_kind["turn"].values()))
                        stmt = stmt.on_conflict_do_update(
                            constraint="uq_voice_turns_session_turn",
                            set_={
                                "status": stmt.excluded.status,
                                "resolution_reason": stmt.excluded.resolution_reason,
                                "transcript_text": text(
                                    "COALESCE(EXCLUDED.transcript_text, voice_turns.transcript_text)"
                                ),
                                "timing_metrics": stmt.excluded.timing_metrics,
                                "updated_at": stmt.excluded.updated_at,
                            },
                        )
                        await db_sess.execute(stmt)
                    if by_kind["generation"]:
                        stmt = pg_insert(VoiceGeneration).values(list(by_kind["generation"].values()))
                        stmt = stmt.on_conflict_do_update(
                            constraint="uq_voice_generations_session_gen",
                            set_={
                                "turn_id": text("COALESCE(EXCLUDED.turn_id, voice_generations.turn_id)"),
                                "turn_category": stmt.excluded.turn_category,
                                "response_text": text(
                                    "COALESCE(EXCLUDED.response_text, voice_generations.response_text)"
                                ),
                                "completion_status": stmt.excluded.completion_status,
                                "interruption_reason": text(
                                    "COALESCE(EXCLUDED.interruption_reason, voice_generations.interruption_reason)"
                                ),
                                "started_at": text(
                                    "COALESCE(voice_generations.started_at, EXCLUDED.started_at)"
                                ),
                                "completed_at": text(
                                    "COALESCE(EXCLUDED.completed_at, voice_generations.completed_at)"
                                ),
                                "server_tx_status": stmt.excluded.server_tx_status,
                                "browser_playback_status": stmt.excluded.browser_playback_status,
                                "latency_metrics": stmt.excluded.latency_metrics,
                                "updated_at": stmt.excluded.updated_at,
                            },
                        )
                        await db_sess.execute(stmt)
                    if by_kind["retrieval"]:
                        stmt = pg_insert(VoiceRetrievalEvent).values(list(by_kind["retrieval"].values()))
                        stmt = stmt.on_conflict_do_update(
                            constraint="uq_voice_retrieval_session_key",
                            set_={
                                "status": stmt.excluded.status,
                                "evidence_status": stmt.excluded.evidence_status,
                                "embedding_ms": stmt.excluded.embedding_ms,
                                "vector_search_ms": stmt.excluded.vector_search_ms,
                                "fts_search_ms": stmt.excluded.fts_search_ms,
                                "fusion_ms": stmt.excluded.fusion_ms,
                                "total_ms": stmt.excluded.total_ms,
                                "cancel_to_cleanup_ms": stmt.excluded.cancel_to_cleanup_ms,
                                "candidate_count": stmt.excluded.candidate_count,
                                "selected_count": stmt.excluded.selected_count,
                                "sources": stmt.excluded.sources,
                                "reason": stmt.excluded.reason,
                            },
                        )
                        await db_sess.execute(stmt)
                    if by_kind["tool"]:
                        stmt = pg_insert(VoiceToolEvent).values(list(by_kind["tool"].values()))
                        stmt = stmt.on_conflict_do_update(
                            constraint="uq_voice_tool_events_session_exec",
                            set_={
                                "execution_status": stmt.excluded.execution_status,
                                "confirmation_status": text(
                                    "COALESCE(EXCLUDED.confirmation_status, voice_tool_events.confirmation_status)"
                                ),
                                "booking_reference": text(
                                    "COALESCE(EXCLUDED.booking_reference, voice_tool_events.booking_reference)"
                                ),
                                "auth_duration_ms": text(
                                    "COALESCE(EXCLUDED.auth_duration_ms, voice_tool_events.auth_duration_ms)"
                                ),
                                "execution_duration_ms": text(
                                    "COALESCE(EXCLUDED.execution_duration_ms, voice_tool_events.execution_duration_ms)"
                                ),
                                "sanitized_summary": text(
                                    "COALESCE(EXCLUDED.sanitized_summary, voice_tool_events.sanitized_summary)"
                                ),
                                "error_code": stmt.excluded.error_code,
                                "completed_at": stmt.excluded.completed_at,
                            },
                        )
                        await db_sess.execute(stmt)
                    if by_kind["interruption"]:
                        stmt = pg_insert(VoiceInterruptionEvent).values(list(by_kind["interruption"].values()))
                        stmt = stmt.on_conflict_do_update(
                            constraint="uq_voice_interruptions_session_cand",
                            set_={
                                "decision": stmt.excluded.decision,
                                "reason": stmt.excluded.reason,
                                "onset_at": text(
                                    "COALESCE(voice_interruption_events.onset_at, EXCLUDED.onset_at)"
                                ),
                                "pause_requested": stmt.excluded.pause_requested,
                                "pause_acknowledged": stmt.excluded.pause_acknowledged,
                                "resume_requested": stmt.excluded.resume_requested,
                                "resume_acknowledged": stmt.excluded.resume_acknowledged,
                                "cancellation_requested": stmt.excluded.cancellation_requested,
                                "playback_cleared": stmt.excluded.playback_cleared,
                                "candidate_duration_ms": stmt.excluded.candidate_duration_ms,
                                "cancellation_latency_ms": stmt.excluded.cancellation_latency_ms,
                                "recovery_latency_ms": stmt.excluded.recovery_latency_ms,
                                "pause_to_resume_ms": stmt.excluded.pause_to_resume_ms,
                                "metadata": stmt.excluded["metadata"],
                            },
                        )
                        await db_sess.execute(stmt)

    async def flush_once(self) -> bool:
        """Persist at most one bounded batch with retry protection."""
        if not self._active or self._flush_lock is None:
            return True
        async with self._flush_lock:
            snapshot, events = self._drain_batch()
            if snapshot is None and not events:
                return True
            t0 = time.perf_counter()
            for attempt in range(self.max_retries + 1):
                try:
                    await self._persist_batch(snapshot, events)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.stats.batches_written += 1
                    self.stats.events_written += len(events)
                    self.stats.last_batch_size = len(events)
                    self.stats.last_flush_duration_ms = elapsed_ms
                    return True
                except asyncio.CancelledError:
                    # Preserve drained snapshot/events if cancelled during hard shutdown.
                    if snapshot is not None and self._pending_snapshot is None:
                        self._pending_snapshot = snapshot
                    if self._queue is not None:
                        for ev in events:
                            try:
                                self._queue.put_nowait(ev)
                            except asyncio.QueueFull:
                                break
                        self.stats.current_queue_depth = self._queue.qsize()
                    raise
                except Exception as exc:
                    if attempt < self.max_retries:
                        self.stats.retry_count += 1
                        await asyncio.sleep(0.1 * (2**attempt))
                        continue
                    self._had_failure = True
                    self.telemetry_status = "degraded"
                    self.stats.persistence_failures += 1
                    logger.warning(
                        "telemetry_persist_failed",
                        extra={
                            "session_id": str(self.session_id),
                            "exception_type": type(exc).__name__,
                            "event_count": len(events),
                            "has_snapshot": snapshot is not None,
                        },
                    )
                    # Keep latest snapshot for next flush attempt if still open.
                    if snapshot is not None and self._pending_snapshot is None:
                        self._pending_snapshot = snapshot
                    return False
        return False

    async def finalize(self, *, end_reason: str, metrics: Any | None = None) -> None:
        """Finalize session snapshot, stop background loop, and perform bounded final flush."""
        if not self._active:
            return
        if metrics is not None:
            self._ingest_final_metrics(metrics)
        self.ended_at = _now_utc()
        self.end_reason = end_reason
        self.status = map_end_reason_to_status(end_reason)
        self.is_terminal = True
        self._closed = True
        self._stage_snapshot()

        if self._flush_task is not None:
            if not self._flush_task.done():
                # If a periodic flush is mid-write, let it finish before cancelling so
                # already-drained events (tools/turns/RAG) are never dropped on disconnect.
                if self._flush_lock is not None and self._flush_lock.locked():
                    try:
                        async with asyncio.timeout(self.write_timeout_seconds + 1.0):
                            await self._flush_task
                    except (TimeoutError, asyncio.CancelledError):
                        self._flush_task.cancel()
                        await asyncio.gather(self._flush_task, return_exceptions=True)
                else:
                    self._flush_task.cancel()
                    await asyncio.gather(self._flush_task, return_exceptions=True)
            self._flush_task = None

        # Drain remaining queued events in bounded chunks.
        for _ in range(max(1, (self.queue_max_size // self.batch_size) + 2)):
            has_more = self._pending_snapshot is not None or (
                self._queue is not None and not self._queue.empty()
            )
            if not has_more:
                break
            ok = await self.flush_once()
            if not ok:
                self.stats.incomplete_sessions += 1
                break

    def _ingest_final_metrics(self, metrics: Any) -> None:
        """Snapshot final turns and generations from ``SessionMetrics`` without duplicating state."""
        for tid, ct in getattr(metrics, "_committed_turns", {}).items():
            self.record_turn(
                turn_id=tid,
                status=ct.status,
                resolution_reason=ct.resolution_reason,
                transcript_text=getattr(ct, "transcript_text", None),
                timing_metrics={},
            )
        for gid, rec in getattr(metrics, "_generations", {}).items():
            summary = rec.summary()
            server_tx = "cancelled" if rec.is_cancelled_or_failed else (
                "completed" if rec.server_tx_completed_at is not None else (
                    "partial" if rec.first_audio_sent_at is not None else "not_started"
                )
            )
            if rec.browser_playback_completed_at is not None:
                playback = "confirmed"
            elif rec.is_cancelled_or_failed:
                playback = "interrupted"
            elif rec.state == "awaiting_playback_ack":
                playback = "awaiting_ack"
            elif rec.state == "completed":
                playback = "superseded"
            else:
                playback = "not_applicable"
            is_greeting = rec.turn_id is None or rec.turn_id == 0
            gen_type = "greeting" if is_greeting else "response"
            turn_cat = "greeting" if is_greeting else getattr(rec, "turn_category", "ordinary")
            self.record_generation(
                generation_id=gid,
                turn_id=None if is_greeting else rec.turn_id,
                generation_type=gen_type,
                turn_category=turn_cat,
                response_text=rec.assistant_text or None,
                completion_status=rec.state,
                interruption_reason=rec.interruption_reason,
                started_at=getattr(rec, "started_wall_at", None),
                completed_at=getattr(rec, "ended_wall_at", None),
                server_tx_status=server_tx,
                browser_playback_status=playback,
                latency_metrics={
                    k: v
                    for k, v in summary.items()
                    if k not in ("session_id", "turn_id", "generation_id", "state")
                },
            )


async def reconcile_stale_sessions(
    db: DatabaseManager,
    *,
    user_id: uuid.UUID,
    max_age_seconds: int = 600,
) -> int:
    """Mark abandoned non-terminal sessions as ``server_interrupted`` / ``stale_reconciled``."""
    if not db.is_configured:
        return 0
    cutoff = _now_utc() - timedelta(seconds=max(60, max_age_seconds))
    async with db.session_factory()() as sess:
        async with sess.begin():
            await set_transaction_identity(sess, user_id)
            result = await sess.execute(
                update(VoiceSession)
                .where(
                    VoiceSession.is_terminal.is_(False),
                    VoiceSession.updated_at < cutoff,
                )
                .values(
                    status="server_interrupted",
                    end_reason="stale_process_reconciled",
                    telemetry_status="stale_reconciled",
                    is_terminal=True,
                    ended_at=_now_utc(),
                    updated_at=_now_utc(),
                )
            )
            return int(result.rowcount or 0)


async def cleanup_expired_sessions(
    db: DatabaseManager,
    *,
    user_id: uuid.UUID,
    retention_days: int = 30,
    batch_limit: int = 200,
) -> int:
    """Bounded retention cleanup for expired sessions belonging to the authenticated owner."""
    if not db.is_configured:
        return 0
    cutoff = _now_utc() - timedelta(days=max(1, retention_days))
    async with db.session_factory()() as sess:
        async with sess.begin():
            await set_transaction_identity(sess, user_id)
            subq = (
                text(
                    "SELECT id FROM voice_sessions "
                    "WHERE started_at < :cutoff "
                    "ORDER BY started_at ASC LIMIT :lim"
                )
            )
            res = await sess.execute(
                delete(VoiceSession).where(VoiceSession.id.in_(subq.bindparams(cutoff=cutoff, lim=batch_limit)))
            )
            return int(res.rowcount or 0)


class TelemetryTaskTracker:
    """Tracks bounded background telemetry finalizations so none leak or race shutdown."""

    def __init__(self, *, max_concurrent: int = 4) -> None:
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent))
        self._tasks: set[asyncio.Task[None]] = set()
        self.dropped_finalizations: int = 0

    @property
    def pending_count(self) -> int:
        return len(self._tasks)

    def schedule(
        self,
        *,
        session_id: str,
        telemetry: SessionTelemetryCollector,
        end_reason: str,
        metrics: Any | None = None,
        timeout_seconds: float = 12.0,
    ) -> asyncio.Task[None] | None:
        """Schedule bounded telemetry finalization without blocking ``session_end``."""
        if not telemetry._active:
            return None

        async def _run() -> None:
            try:
                async with asyncio.timeout(timeout_seconds):
                    async with self._semaphore:
                        await telemetry.finalize(end_reason=end_reason, metrics=metrics)
            except TimeoutError:
                telemetry.stats.incomplete_sessions += 1
                logger.warning(
                    "telemetry_finalize_timeout",
                    extra={"session_id": session_id, "timeout_seconds": timeout_seconds},
                )
            except asyncio.CancelledError:
                # Best-effort preserve terminal snapshot if cancelled during hard shutdown.
                telemetry.stats.incomplete_sessions += 1
                raise
            except Exception as exc:
                logger.warning(
                    "telemetry_finalize_error",
                    extra={"session_id": session_id, "exception_type": type(exc).__name__},
                )

        # Bound total queued tasks so a slow DB cannot exhaust RAM or pool capacity.
        if len(self._tasks) >= 16:
            self.dropped_finalizations += 1
            logger.warning(
                "telemetry_finalize_queue_full",
                extra={"session_id": session_id, "pending_tasks": len(self._tasks)},
            )
            return None

        task = asyncio.create_task(_run(), name=f"telemetry-finalize-{session_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def wait_all(self, *, timeout_seconds: float = 12.0) -> bool:
        """Wait for all tracked telemetry finalization tasks up to ``timeout_seconds``."""
        if not self._tasks:
            return True
        pending = list(self._tasks)
        try:
            async with asyncio.timeout(timeout_seconds):
                await asyncio.gather(*pending, return_exceptions=True)
            return True
        except TimeoutError:
            for task in list(self._tasks):
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            return False
