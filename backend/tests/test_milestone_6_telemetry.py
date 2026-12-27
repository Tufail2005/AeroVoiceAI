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
