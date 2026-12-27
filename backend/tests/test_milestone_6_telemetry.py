"""Offline unit tests for Milestone 6 telemetry, metrics, privacy, and session/analytics APIs."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.analytics import _resolve_window
from app.api.sessions import _decode_cursor, _encode_cursor
from app.config import Settings
from app.main import create_app
from app.voice.metrics import SessionMetrics
from app.voice.percentiles import percentile, summarize_latency
from app.voice.telemetry import (
    SessionTelemetryCollector,
    map_end_reason_to_status,
    sanitize_retrieval_sources,
    sanitize_text,
)


def _mock_db(configured: bool = True) -> MagicMock:
    db = MagicMock()
    db.is_configured = configured
    return db


def test_percentiles_empty_null_and_exact():
    empty = summarize_latency([None, None, -5, float("nan")], unavailable_reason="no_vad")
    assert empty["count"] == 0
    assert empty["p50"] is None
    assert empty["p95"] is None
    assert empty["unavailable_reason"] == "no_vad"

    single = summarize_latency([420])
    assert single["count"] == 1
    assert single["p50"] == 420.0
    assert single["p95"] == 420.0

    vals = [100, 200, 300, 400, 500]
    assert percentile(vals, 50.0) == 300.0
    assert percentile(vals, 95.0) == 480.0
    summary = summarize_latency([500, None, 100, 300, 200, 400])
    assert summary["count"] == 5
    assert summary["p50"] == 300.0
    assert summary["p95"] == 480.0
    assert summary["min"] == 100.0
    assert summary["max"] == 500.0


def test_end_reason_status_mapping():
    assert map_end_reason_to_status("completed") == "completed"
    assert map_end_reason_to_status("client_ended") == "completed"
    assert map_end_reason_to_status("client_disconnected") == "disconnected"
    assert map_end_reason_to_status("timeout") == "timed_out"
    assert map_end_reason_to_status("cancelled") == "server_interrupted"
    assert map_end_reason_to_status("error") == "failed"


def test_sanitize_text_and_sources_strip_secrets_and_content():
    raw = "Authorization Bearer abc.def.ghi api_key=sk-secret-12345"
    cleaned = sanitize_text(raw)
    assert cleaned is not None
    assert "sk-secret" not in cleaned
    assert "abc.def.ghi" not in cleaned
    assert "[redacted]" in cleaned

    sources = [
        {
            "document_id": str(uuid.uuid4()),
            "document_title": "Dental Pricing.pdf",
            "page_start": 2,
            "page_end": 2,
            "section_title": "Root Canal",
            "chunk_type": "table_row",
            "content": "SHOULD NOT BE PERSISTED",
            "embedding": [0.1, 0.2, 0.3],
            "rrf_score": 0.032,
        }
    ]
    sanitized = sanitize_retrieval_sources(sources)
    assert len(sanitized) == 1
    assert "content" not in sanitized[0]
    assert "embedding" not in sanitized[0]
    assert sanitized[0]["document_title"] == "Dental Pricing.pdf"
    assert sanitized[0]["page_start"] == 2


def test_transcript_disabled_forces_null_text():
    tel = SessionTelemetryCollector(
        session_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        agent_name_snapshot="Dental Demo",
        voice_id_snapshot="aura-asteria-en",
        db=_mock_db(),
        enabled=True,
        store_transcripts=False,
    )
    tel.record_turn(turn_id=1, status="generated", transcript_text="My secret phone is 999")
    tel.record_generation(generation_id=1, turn_id=1, response_text="Confirmed for John")
    assert tel._queue is not None
    turn_ev = tel._queue.get_nowait()
    gen_ev = tel._queue.get_nowait()
    assert turn_ev.payload["transcript_text"] is None
    assert gen_ev.payload["response_text"] is None


def test_queue_saturation_drops_optional_events_and_preserves_snapshot():
    tel = SessionTelemetryCollector(
        session_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        agent_name_snapshot="Dental Demo",
        voice_id_snapshot="aura-asteria-en",
        db=_mock_db(),
        enabled=True,
        queue_max_size=16,
    )
    for i in range(1, 30):
        tel.record_turn(turn_id=i, status="generated")
    assert tel.stats.dropped_events > 0
    assert tel._had_drop is True
    assert tel._pending_snapshot is not None
    assert tel._pending_snapshot["telemetry_status"] == "degraded"
    assert tel._pending_snapshot["total_user_turns"] == 29


def test_db_failure_never_breaks_voice_session():
    async def _run() -> None:
        tel = SessionTelemetryCollector(
            session_id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            agent_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            agent_name_snapshot="Dental Demo",
            voice_id_snapshot="aura-asteria-en",
            db=_mock_db(),
            enabled=True,
            max_retries=1,
        )
        with patch.object(
            SessionTelemetryCollector,
            "_persist_batch",
            new=AsyncMock(side_effect=RuntimeError("db down")),
        ):
            tel.record_turn(turn_id=1, status="generated")
            await tel.finalize(end_reason="completed")
        assert tel.stats.persistence_failures >= 1
        assert tel.stats.retry_count >= 1
        assert tel.is_terminal is True
        assert tel.status == "completed"

    asyncio.run(_run())


def test_metrics_forwarding_populates_telemetry():
    tel = SessionTelemetryCollector(
        session_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        agent_name_snapshot="Dental Demo",
        voice_id_snapshot="aura-asteria-en",
        db=_mock_db(),
        enabled=True,
    )
    metrics = SessionMetrics(session_id=str(tel.session_id), telemetry=tel)
    metrics.log_event("user_turn_committed", turn_id=1)
    metrics.log_event(
        "retrieval_completed",
        turn_id=1,
        generation_id=1,
        duration_ms=412.5,
        evidence_status="sufficient",
        semantic_candidates=5,
        fts_candidates=3,
        selected_count=3,
    )
    metrics.log_event(
        "booking_confirmation_resolved",
        turn_id=1,
        generation_id=1,
        outcome="booked",
        booking_reference="AV-TEST12",
        duration_ms=980.0,
    )
    metrics.log_event("playback_pause_requested", generation_id=1, candidate_id=1)
    metrics.log_event("playback_resume_requested", generation_id=1, candidate_id=1)
    metrics.log_event("provider_failure", error_code="llm_unavailable")

    assert tel.total_user_turns == 1
    assert tel.rag_query_count == 1
    assert tel.tool_execution_count == 1
    assert tel.temporary_pauses == 1
    assert tel.recovered_pauses == 1
    assert tel.error_count == 1


def test_cursor_and_window_validation():
    now = datetime.now(UTC)
    sid = uuid.uuid4()
    cur = _encode_cursor(now, sid)
    decoded_t, decoded_id = _decode_cursor(cur)
    assert decoded_id == sid
    assert decoded_t == now

    with pytest.raises(Exception):
        _decode_cursor("not-a-valid-cursor")

    with pytest.raises(Exception):
        _resolve_window("30d", now, now - timedelta(days=1))

    with pytest.raises(Exception):
        _resolve_window("30d", now - timedelta(days=120), now)


def test_sessions_and_analytics_require_auth():
    settings = Settings(app_env="test", frontend_url="http://localhost:3000")
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/api/sessions").status_code in (401, 503)
        assert client.get("/api/analytics/overview").status_code in (401, 503)
        assert client.get("/api/analytics/latency").status_code in (401, 503)
        assert client.get("/api/analytics/agents").status_code in (401, 503)
        assert client.get("/api/analytics/tools").status_code in (401, 503)
        assert client.get("/api/analytics/interruptions").status_code in (401, 503)
        assert client.get("/api/analytics/knowledge").status_code in (401, 503)


def test_real_pipeline_event_shapes_and_transcript_toggle():
    for store_tx in (False, True):
        tel = SessionTelemetryCollector(
            session_id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            agent_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            agent_name_snapshot="Dental Demo",
            voice_id_snapshot="aura-asteria-en",
            db=_mock_db(),
            enabled=True,
            store_transcripts=store_tx,
        )
        metrics = SessionMetrics(session_id=str(tel.session_id), telemetry=tel)
        metrics.mark_turn_committed(1, transcript_text="How much is a root canal?")
        metrics.log_event(
            "retrieval_completed",
            turn_id=1,
            generation_id=1,
            retrieved_chunk_count=6,
            selected_source_count=3,
            evidence_status="sufficient",
            retrieval_total_ms=380.0,
            query_embedding_ms=190.0,
            vector_search_ms=120.0,
            full_text_search_ms=40.0,
            fusion_ms=5.0,
            sources=[{"document_title": "Clinic Pricing.pdf", "page_start": 2, "content": "SECRET"}],
        )
        metrics.log_event("retrieval_skipped", turn_id=2, generation_id=2, retrieval_skip_reason="tool_only_query")
        metrics.log_event(
            "retrieval_cleanup_completed",
            turn_id=3,
            generation_id=3,
            cancelled=True,
            duration_ms=95.0,
            cancel_to_cleanup_ms=18.0,
        )
        metrics.log_event(
            "booking_committed",
            turn_id=2,
            generation_id=2,
            confirmation_id="cfm_1",
            booking_reference="AV-ABC123",
            duration_ms=410.0,
        )
        metrics.log_event(
            "idempotent_result_reused",
            turn_id=3,
            generation_id=3,
            confirmation_id="cfm_1",
            booking_reference="AV-ABC123",
            duration_ms=22.0,
        )
        metrics.log_event(
            "playback_cleared",
            generation_id=1,
            candidate_id=1,
            cancellation_latency_ms=45.0,
        )
        metrics.log_event(
            "booking_confirmation_declined",
            turn_id=4,
            generation_id=4,
            confirmation_id="cfm_2",
        )

        drained = []
        assert tel._queue is not None
        while not tel._queue.empty():
            drained.append(tel._queue.get_nowait())

        turn_ev = next(e for e in drained if e.kind == "turn")
        if store_tx:
            assert turn_ev.payload["transcript_text"] == "How much is a root canal?"
        else:
            assert turn_ev.payload["transcript_text"] is None

        rag_done = next(e for e in drained if e.kind == "retrieval" and e.payload["status"] == "completed")
        assert rag_done.payload["candidate_count"] == 6
        assert rag_done.payload["selected_count"] == 3
        assert len(rag_done.payload["sources"]) == 1
        assert "content" not in rag_done.payload["sources"][0]

        rag_skip = next(e for e in drained if e.kind == "retrieval" and e.payload["status"] == "skipped")
        assert rag_skip.payload["reason"] == "tool_only_query"

        rag_cancel = next(e for e in drained if e.kind == "retrieval" and e.payload["status"] == "cancelled")
        assert rag_cancel.payload["cancel_to_cleanup_ms"] == 18.0

        book_ev = next(e for e in drained if e.kind == "tool" and e.payload["execution_status"] == "booking_committed")
        assert book_ev.payload["booking_reference"] == "AV-ABC123"
        assert book_ev.payload["confirmation_status"] == "booked"

        replay_ev = next(e for e in drained if e.kind == "tool" and e.payload["execution_status"] == "idempotent_replay")
        assert replay_ev.payload["booking_reference"] == "AV-ABC123"

        decl_ev = next(e for e in drained if e.kind == "tool" and e.payload["execution_status"] == "confirmation_declined")
        assert decl_ev.payload["confirmation_status"] == "declined"

        int_ev = next(e for e in drained if e.kind == "interruption")
        assert int_ev.payload["playback_cleared"] is True
        assert int_ev.payload["cancellation_latency_ms"] == 45.0


def test_greeting_turn_id_zero_persisted_as_greeting_with_null_turn_id():
    tel = SessionTelemetryCollector(
        session_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        agent_name_snapshot="Dental Demo",
        voice_id_snapshot="aura-asteria-en",
        db=_mock_db(),
        enabled=True,
        store_transcripts=True,
    )
    metrics = SessionMetrics(session_id=str(tel.session_id), telemetry=tel)
    rec = metrics.start_generation(turn_id=0)
    rec.assistant_text = "Hello! Welcome to Dental Demo."
    tel._ingest_final_metrics(metrics)

    assert tel._queue is not None
    gen_ev = tel._queue.get_nowait()
    assert gen_ev.kind == "generation"
    assert gen_ev.payload["generation_type"] == "greeting"
    assert gen_ev.payload["turn_category"] == "greeting"
    assert gen_ev.payload["turn_id"] is None
    assert gen_ev.payload["response_text"] == "Hello! Welcome to Dental Demo."


def test_init_metrics_accept_separate_server_boundaries():
    tel = SessionTelemetryCollector(
        session_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        agent_name_snapshot="Dental Demo",
        voice_id_snapshot="aura-asteria-en",
        db=_mock_db(),
        enabled=True,
    )
    tel.record_init_metrics(
        {
            "ws_accept_to_auth_ms": 12.5,
            "jwt_verify_ms": 0.4,
            "db_bootstrap_ms": 2473.0,
            "pipeline_build_ms": 46.7,
            "post_auth_ready_ms": 46.9,
            "total_server_init_ms": 2533.1,
            "session_ready_ms": 2533.1,
        }
    )
    assert tel.init_metrics["ws_accept_to_auth_ms"] == 12.5
    assert tel.init_metrics["pipeline_build_ms"] == 46.7
    assert tel.init_metrics["post_auth_ready_ms"] == 46.9
    assert tel.init_metrics["total_server_init_ms"] == 2533.1
    assert tel.init_metrics["session_ready_ms"] == 2533.1
    assert tel.init_metrics["session_ready_ms"] > tel.init_metrics["pipeline_build_ms"]


def test_generation_and_interruption_utc_timestamps_populated():
    tel = SessionTelemetryCollector(
        session_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        agent_name_snapshot="Dental Demo",
        voice_id_snapshot="aura-asteria-en",
        db=_mock_db(),
        enabled=True,
        store_transcripts=True,
    )
    metrics = SessionMetrics(session_id=str(tel.session_id), telemetry=tel)
    rec = metrics.start_generation(turn_id=1)
    assert rec.started_wall_at is not None and rec.started_wall_at.tzinfo is not None
    assert rec.ended_wall_at is None
    metrics.invalidate_active_generation(reason="user_barge_in", generation_id=rec.generation_id)
    assert rec.state == "interrupted"
    assert rec.ended_wall_at is not None and rec.ended_wall_at.tzinfo is not None
    assert rec.ended_wall_at >= rec.started_wall_at

    metrics.log_event("playback_pause_requested", generation_id=rec.generation_id, candidate_id=7)
    tel._ingest_final_metrics(metrics)

    assert tel._queue is not None
    drained = []
    while not tel._queue.empty():
        drained.append(tel._queue.get_nowait())
    gen_ev = next(e for e in drained if e.kind == "generation")
    assert gen_ev.payload["started_at"] is not None
    assert gen_ev.payload["completed_at"] is not None
    assert gen_ev.payload["completion_status"] == "interrupted"
    int_ev = next(e for e in drained if e.kind == "interruption")
    assert int_ev.payload["onset_at"] is not None and int_ev.payload["onset_at"].tzinfo is not None


def test_analytics_overview_excludes_legacy_session_ready_ms_only_rows():
    import inspect
    from app.api.analytics import get_analytics_overview

    src = inspect.getsource(get_analytics_overview)
    assert "total_server_init_ms" in src
    assert "COALESCE((vs.init_metrics->>'total_server_init_ms')" not in src


