"""Opt-in live Supabase verification for Milestone 6 session history, RLS, and analytics.

Run with:
    $env:RUN_LIVE_SUPABASE_TESTS="1"
    uv run pytest -W error::RuntimeWarning tests/test_live_m6_supabase.py -v
"""

import os
import time
import uuid
from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import get_settings
from app.db.models import VoiceSession
from app.db.session import DatabaseManager, set_transaction_identity
from app.main import create_app
from app.voice.telemetry import SessionTelemetryCollector

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_SUPABASE_TESTS") != "1",
        reason="Opt-in live Supabase M6 test (set RUN_LIVE_SUPABASE_TESTS=1).",
    ),
]

_M6_TABLES = (
    "voice_sessions",
    "voice_turns",
    "voice_generations",
    "voice_retrieval_events",
    "voice_tool_events",
    "voice_interruption_events",
)


def _create_temp_user(supabase_url: str, secret_key: str, prefix: str) -> tuple[str, str, str]:
    email = f"m6-{prefix}-{uuid.uuid4().hex[:10]}@example.com"
    password = f"AeroTest!{uuid.uuid4().hex[:12]}"
    headers = {"apikey": secret_key, "Authorization": f"Bearer {secret_key}"}
    resp = httpx.post(
        f"{supabase_url}/auth/v1/admin/users",
        headers=headers,
        json={"email": email, "password": password, "email_confirm": True},
        timeout=15.0,
    )
    resp.raise_for_status()
    user_id = resp.json()["id"]
    token_resp = httpx.post(
        f"{supabase_url}/auth/v1/token?grant_type=password",
        headers={"apikey": secret_key},
        json={"email": email, "password": password},
        timeout=15.0,
    )
    token_resp.raise_for_status()
    return user_id, email, token_resp.json()["access_token"]


def _delete_temp_user(supabase_url: str, secret_key: str, user_id: str) -> None:
    try:
        httpx.delete(
            f"{supabase_url}/auth/v1/admin/users/{user_id}",
            headers={"apikey": secret_key, "Authorization": f"Bearer {secret_key}"},
            timeout=15.0,
        )
    except Exception:
        pass


@pytest.mark.asyncio
async def test_live_m6_rls_telemetry_and_analytics():
    settings = get_settings()
    assert settings.supabase_url and settings.supabase_secret_key and settings.database_url
    supa_url = settings.supabase_url
    secret_key = settings.supabase_secret_key.get_secret_value()

    user_a_id, _, token_a = _create_temp_user(supa_url, secret_key, "a")
    user_b_id, _, token_b = _create_temp_user(supa_url, secret_key, "b")
    db = DatabaseManager(settings)
    app = create_app(settings)

    try:
        # 1. Verify RLS enabled & missing identity fails closed.
        async with db.session_factory()() as sess:
            async with sess.begin():
                role_row = (
                    await sess.execute(
                        text("SELECT current_user, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
                    )
                ).one()
                assert role_row[1] is False and role_row[2] is False
                for tbl in _M6_TABLES:
                    rls_on = (
                        await sess.execute(
                            text("SELECT relrowsecurity FROM pg_class WHERE relname = :t"),
                            {"t": tbl},
                        )
                    ).scalar_one()
                    assert rls_on is True, f"RLS disabled on {tbl}"
                cnt = (await sess.execute(text("SELECT COUNT(*) FROM voice_sessions"))).scalar_one()
                assert cnt == 0

        # 2. Setup orgs & agents via real authenticated REST API.
        with TestClient(app) as client:
            ha = {"Authorization": f"Bearer {token_a}"}
            hb = {"Authorization": f"Bearer {token_b}"}
            org_a = client.post("/api/organizations", headers=ha, json={"name": "M6 Dental Clinic"}).json()
            org_b = client.post("/api/organizations", headers=hb, json={"name": "M6 Other Org"}).json()
            agent_a = client.post(
                "/api/agents",
                headers=ha,
                json={
                    "name": "M6 Clinic Agent",
                    "system_prompt": "You are a helpful dental receptionist.",
                    "voice_id": "aura-asteria-en",
                    "is_active": True,
                },
            ).json()
            assert org_a["id"] != org_b["id"]

            # 3. Persist session via SessionTelemetryCollector (transcript storage disabled).
            sid = uuid.uuid4()
            tel = SessionTelemetryCollector(
                session_id=sid,
                organization_id=uuid.UUID(org_a["id"]),
                agent_id=uuid.UUID(agent_a["id"]),
                user_id=uuid.UUID(user_a_id),
                agent_name_snapshot=agent_a["name"],
                voice_id_snapshot="aura-asteria-en",
                db=db,
                enabled=True,
                store_transcripts=False,
                write_timeout_seconds=10.0,
            )
            tel.record_init_metrics({"auth_ms": 120.5, "session_ready_ms": 1450.2, "cold_start": False})
            tel.mark_active()
            # Greeting without fabricated user turn.
            tel.record_generation(
                generation_id=1,
                turn_id=None,
                generation_type="greeting",
                turn_category="greeting",
                response_text="Hello from clinic!",
                completion_status="completed",
                server_tx_status="completed",
                browser_playback_status="confirmed",
                latency_metrics={"tts_ttfb_ms": 340.0},
            )
            tel.record_turn(turn_id=1, status="generated", transcript_text="Should not persist")
            tel.record_generation(
                generation_id=2,
                turn_id=1,
                generation_type="response",
                turn_category="mixed",
                response_text="Root canal is 5000 rupees",
                completion_status="completed",
                server_tx_status="completed",
                browser_playback_status="confirmed",
                latency_metrics={"llm_ttft_ms": 480.0, "tts_ttfb_ms": 350.0, "turn_commit_to_first_audio_ms": 890.0},
            )
            tel.record_retrieval(
                event_key="t1_g2_completed",
                turn_id=1,
                generation_id=2,
                status="completed",
                evidence_status="sufficient",
                embedding_ms=220.0,
                vector_search_ms=110.0,
                fts_search_ms=45.0,
                total_ms=385.0,
                candidate_count=6,
                selected_count=3,
                sources=[{"document_title": "pricing.pdf", "page_start": 2, "section_title": "Fees"}],
            )
            tel.record_tool_event(
                execution_id="exec-1",
                tool_name="book_appointment",
                execution_status="booking_committed",
                confirmation_status="booked",
                booking_reference="AV-M6TEST",
                turn_id=1,
                generation_id=2,
                auth_duration_ms=410.0,
                execution_duration_ms=1150.0,
                sanitized_summary="Booking confirmed",
            )
            # Duplicate event delivery (idempotent upsert).
            tel.record_tool_event(
                execution_id="exec-1",
                tool_name="book_appointment",
                execution_status="booking_committed",
                booking_reference="AV-M6TEST",
                turn_id=1,
                generation_id=2,
            )
            tel.record_interruption(
                candidate_id=1,
                interrupted_generation_id=2,
                decision="recovered",
                reason="backchannel_hmm",
                pause_requested=True,
                pause_acknowledged=True,
                resume_requested=True,
                resume_acknowledged=True,
                recovery_latency_ms=420.0,
            )
            t0 = time.perf_counter()
            await tel.finalize(end_reason="completed")
            flush_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            assert tel.stats.persistence_failures == 0
            assert flush_ms >= 0

            # 4. Verify stale snapshot does NOT overwrite terminal state.
            async with db.session_factory()() as sess:
                async with sess.begin():
                    await set_transaction_identity(sess, uuid.UUID(user_a_id))
                    stale_stmt = pg_insert(VoiceSession).values(
                        id=sid,
                        organization_id=uuid.UUID(org_a["id"]),
                        agent_id=uuid.UUID(agent_a["id"]),
                        user_id=uuid.UUID(user_a_id),
                        agent_name_snapshot="STALE NAME",
                        voice_id_snapshot="aura-asteria-en",
                        started_at=datetime.now(UTC),
                        status="active",
                        snapshot_seq=1,
                        is_terminal=False,
                    )
                    stale_stmt = stale_stmt.on_conflict_do_update(
                        index_elements=[VoiceSession.id],
                        set_={"status": stale_stmt.excluded.status, "agent_name_snapshot": stale_stmt.excluded.agent_name_snapshot},
                        where=text(
                            "(voice_sessions.is_terminal = false AND EXCLUDED.is_terminal = true) OR "
                            "(voice_sessions.is_terminal = false AND voice_sessions.snapshot_seq < EXCLUDED.snapshot_seq)"
                        ),
                    )
                    await sess.execute(stale_stmt)
                    row = (await sess.execute(text("SELECT status, agent_name_snapshot FROM voice_sessions WHERE id = :id"), {"id": sid})).one()
                    assert row[0] == "completed"
                    assert row[1] == agent_a["name"]

            # 5. User A reads detail & verifies transcripts are strictly NULL.
            detail_a = client.get(f"/api/sessions/{sid}", headers=ha)
            assert detail_a.status_code == 200
            body_a = detail_a.json()
            assert body_a["session"]["transcripts_retained"] is False
            assert body_a["turns"][0]["transcript_text"] is None
            assert all(g["response_text"] is None for g in body_a["generations"])
            assert len(body_a["tools"]) == 1  # idempotent dedup
            assert body_a["tools"][0]["booking_reference"] == "AV-M6TEST"
            assert body_a["retrievals"][0]["sources"][0]["document_title"] == "pricing.pdf"
            assert body_a["interruptions"][0]["decision"] == "recovered"

            # 6. User B cross-tenant access blocked (404 / 0).
            assert client.get(f"/api/sessions/{sid}", headers=hb).status_code == 404
            assert client.delete(f"/api/sessions/{sid}", headers=hb).status_code == 404
            list_b = client.get("/api/sessions", headers=hb).json()
            assert list_b["items"] == []
            ov_b = client.get("/api/analytics/overview?range=30d", headers=hb).json()
            assert ov_b["total_sessions"] == 0

            # 7. User A analytics endpoints return real DB-aggregated results.
            ov_a = client.get("/api/analytics/overview?range=30d", headers=ha).json()
            assert ov_a["total_sessions"] == 1
            assert ov_a["completed_sessions"] == 1
            assert ov_a["response_latency"]["p50_ms"] == 890.0
            assert client.get("/api/analytics/latency?range=30d", headers=ha).status_code == 200
            assert client.get("/api/analytics/agents?range=30d", headers=ha).status_code == 200
            assert client.get("/api/analytics/tools?range=30d", headers=ha).status_code == 200
            assert client.get("/api/analytics/interruptions?range=30d", headers=ha).status_code == 200
            assert client.get("/api/analytics/knowledge?range=30d", headers=ha).status_code == 200

            # 8. Agent deletion sets agent_id=NULL while preserving snapshot & owner visibility.
            assert client.delete(f"/api/agents/{agent_a['id']}", headers=ha).status_code == 204
            after_del = client.get(f"/api/sessions/{sid}", headers=ha)
            assert after_del.status_code == 200
            assert after_del.json()["session"]["agent_id"] is None
            assert after_del.json()["session"]["agent_name_snapshot"] == agent_a["name"]

            # 9. Session deletion works for owner.
            assert client.delete(f"/api/sessions/{sid}", headers=ha).status_code == 204
            assert client.get(f"/api/sessions/{sid}", headers=ha).status_code == 404
    finally:
        await db.dispose()
        _delete_temp_user(supa_url, secret_key, user_a_id)
        _delete_temp_user(supa_url, secret_key, user_b_id)
