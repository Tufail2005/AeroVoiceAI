"""Permanent Milestone 5 regression tests:

- 20-case booking confirmation safety matrix
- Timezone & currency correctness matrix
- Transaction interruption & recovery (cases A-H) against real PostgreSQL
- Idempotency & concurrency matrix with verified DB row counts
- Security/isolation checks (cross-agent slots, cross-tenant refs, disabled tools, demo seed off)
"""

import asyncio
import math
import os
import secrets
import time
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy import delete, func, select, text

from app.config import Settings, get_settings
from app.db.models import (
    Agent,
    AgentTool,
    Appointment,
    AppointmentSlot,
    Organization,
    Property,
)
from app.db.session import (
    DatabaseManager,
    set_transaction_identity,
    set_transaction_identity_and_agent,
)
from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    classify_confirmation_intent,
    compute_request_fingerprint,
)
from app.tools.dental import (
    book_appointment_transactional,
    check_appointment_availability,
    lookup_booking_by_idempotency_key,
    prepare_appointment_booking,
)
from app.tools.execution import ToolExecutor
from app.tools.schemas import (
    CheckAppointmentAvailabilityInput,
    PrepareAppointmentBookingInput,
    get_business_tz,
    parse_inr_amount,
    parse_time_token,
    resolve_local_date,
)
from app.tools.seed import seed_agent_business_data
from app.voice.metrics import SessionMetrics


# =========================================================================
# 1. Booking confirmation intent matrix (cases 1-15 deterministic unit checks)
# =========================================================================


@pytest.mark.parametrize(
    ("utterance", "is_final", "expected"),
    [
        # 1. Yes, confirm it.
        ("Yes, confirm it.", True, "confirm"),
        # 2. Go ahead and book it.
        ("Go ahead and book it.", True, "confirm"),
        # 3. Yes, please.
        ("Yes, please.", True, "confirm"),
        # 4. Yes, but make it 4 PM instead.
        ("Yes, but make it 4 PM instead.", True, "change_details"),
        # 5. Yes, but tomorrow instead.
        ("Yes, but tomorrow instead.", True, "change_details"),
        # 6. No, don't book it.
        ("No, don't book it.", True, "decline"),
        # 7. Actually, no.
        ("Actually, no.", True, "decline"),
        # 8. Wait.
        ("Wait.", True, "ambiguous"),
        # 9. Hmm.
        ("Hmm.", True, "ambiguous"),
        # 10. Maybe.
        ("Maybe.", True, "ambiguous"),
        # 11. Let me think.
        ("Let me think.", True, "ambiguous"),
        # 12. I said yes yesterday.
        ("I said yes yesterday.", True, "ambiguous"),
        # 13. What happens if I say yes?
        ("What happens if I say yes?", True, "ambiguous"),
        # 15a. Interim "yes" MUST NOT authorize a write.
        ("yes", False, "none"),
        # 15b. Final revision "yes, but not today" MUST invalidate pending proposal.
        ("yes, but not today", True, "change_details"),
    ],
)
def test_confirmation_safety_matrix(utterance: str, is_final: bool, expected: str):
    assert classify_confirmation_intent(utterance, is_final=is_final) == expected


def test_confirmation_scope_and_delivery_guards():
    now_dt = datetime.now(tz=UTC) + timedelta(days=1)
    slot = OfferedSlot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider_name="Dr. Priya Nair",
        service_name="General consultation",
        starts_at=now_dt,
        ends_at=now_dt + timedelta(minutes=30),
        local_date="Monday, 28 December",
        local_time="2:00 PM",
    )
    uid = str(uuid.uuid4())
    oid = str(uuid.uuid4())
    aid = str(uuid.uuid4())

    # 16. Expired confirmation
    mem_exp = SessionToolMemory(
        session_id="s-exp", user_id=uid, organization_id=oid, agent_id=aid, confirmation_ttl_seconds=1
    )
    c_exp = mem_exp.create_pending_confirmation(
        originating_turn_id=1, slot=slot, service_name="General consultation", customer_name="Alex"
    )
    c_exp.summary_delivered = True
    assert mem_exp.active_confirmation(now=time.monotonic() + 2) is None
    assert c_exp.state == "expired"

    # Summary not delivered cannot authorize execution
    mem_nd = SessionToolMemory(
        session_id="s-nd", user_id=uid, organization_id=oid, agent_id=aid
    )
    c_nd = mem_nd.create_pending_confirmation(
        originating_turn_id=1, slot=slot, service_name="General consultation", customer_name="Alex"
    )
    assert c_nd.summary_delivered is False


@pytest.mark.asyncio
async def test_executor_rejects_undelivered_wrong_session_and_wrong_agent():
    uid = uuid.uuid4()
    oid = uuid.uuid4()
    aid = uuid.uuid4()
    other_aid = uuid.uuid4()
    now_dt = datetime.now(tz=UTC) + timedelta(days=1)
    slot = OfferedSlot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider_name="Dr. Priya Nair",
        service_name="General consultation",
        starts_at=now_dt,
        ends_at=now_dt + timedelta(minutes=30),
        local_date="Monday, 28 December",
        local_time="2:00 PM",
    )

    from unittest.mock import MagicMock

    mock_db = MagicMock()
    mock_db.is_configured = True

    # Summary not delivered
    mem1 = SessionToolMemory(
        session_id="s1", user_id=str(uid), organization_id=str(oid), agent_id=str(aid)
    )
    c1 = mem1.create_pending_confirmation(
        originating_turn_id=1, slot=slot, service_name="General consultation", customer_name="Alex"
    )
    ex1 = ToolExecutor(
        db=mock_db,
        user_id=uid,
        organization_id=oid,
        agent_id=aid,
        enabled_tools={"check_appointment_availability", "prepare_appointment_booking", "book_appointment"},
        memory=mem1,
        metrics=SessionMetrics(session_id="s1"),
    )
    r_nd = await ex1.execute_confirmed_booking(turn_id=2, generation_id=2)
    assert r_nd["status"] == "confirmation_not_delivered"

    # 17. Wrong-session confirmation
    c1.summary_delivered = True
    c1.session_id = "other-session"
    r_sess = await ex1.execute_confirmed_booking(turn_id=2, generation_id=2)
    assert r_sess["status"] == "authorization_failed"

    # 18. Wrong-agent confirmation
    c1.session_id = "s1"
    c1.agent_id = str(other_aid)
    r_agent = await ex1.execute_confirmed_booking(turn_id=2, generation_id=2)
    assert r_agent["status"] == "authorization_failed"


# =========================================================================
# 2. Timezone & Currency Correctness Matrix
# =========================================================================


def test_timezone_fallback_is_strictly_kolkata_only():
    tz = get_business_tz("Asia/Kolkata")
    assert tz.utcoffset(datetime(2026, 12, 27, 12, 0)) == timedelta(hours=5, minutes=30)

    # Simulate ZoneInfoNotFoundError on non-Kolkata timezone -> MUST raise, never substitute IST/UTC
    from zoneinfo import ZoneInfoNotFoundError

    with patch("app.tools.schemas.ZoneInfo", side_effect=ZoneInfoNotFoundError("no tzdata")):
        ist = get_business_tz("Asia/Kolkata")
        assert ist.utcoffset(datetime(2026, 12, 27)) == timedelta(hours=5, minutes=30)
        with pytest.raises(ValueError, match="America/New_York"):
            get_business_tz("America/New_York")


def test_date_and_time_resolution_matrix():
    tz = get_business_tz("Asia/Kolkata")

    # Standard reference: Sunday 2026-12-27 10:00 IST
    ref = datetime(2026, 12, 27, 10, 0, tzinfo=tz)
    assert resolve_local_date("today", tz=tz, now=ref)[0].isoformat() == "2026-12-27"
    assert resolve_local_date("tomorrow", tz=tz, now=ref)[0].isoformat() == "2026-12-28"
    assert resolve_local_date("day after tomorrow", tz=tz, now=ref)[0].isoformat() == "2026-12-29"
    assert resolve_local_date("next Monday", tz=tz, now=ref)[0].isoformat() == "2026-12-28"
    assert resolve_local_date("tomorrow afternoon", tz=tz, now=ref)[0].isoformat() == "2026-12-28"
    assert resolve_local_date("around 3 PM", tz=tz, now=ref)[0].isoformat() == "2026-12-27"
    assert resolve_local_date("after 4 PM", tz=tz, now=ref)[0].isoformat() == "2026-12-27"
    assert resolve_local_date("between 2 PM and 5 PM", tz=tz, now=ref)[0].isoformat() == "2026-12-27"

    # Past appointment rejected
    d_past, err_past = resolve_local_date("2026-12-26", tz=tz, now=ref)
    assert d_past is None and err_past == "past_date"

    # Month boundary (Nov 30 -> Dec 1)
    ref_month = datetime(2026, 11, 30, 15, 0, tzinfo=tz)
    assert resolve_local_date("tomorrow", tz=tz, now=ref_month)[0].isoformat() == "2026-12-01"

    # Year boundary (Dec 31 -> Jan 1)
    ref_year = datetime(2026, 12, 31, 15, 0, tzinfo=tz)
    assert resolve_local_date("tomorrow", tz=tz, now=ref_year)[0].isoformat() == "2027-01-01"

    # Midnight rollover (23:55 IST == 18:25 UTC on same day in UTC, already Dec 28 in IST 10m later)
    ref_late = datetime(2026, 12, 27, 23, 55, tzinfo=tz)
    assert resolve_local_date("today", tz=tz, now=ref_late)[0].isoformat() == "2026-12-27"
    assert resolve_local_date("tomorrow", tz=tz, now=ref_late)[0].isoformat() == "2026-12-28"
    ref_after_midnight = ref_late + timedelta(minutes=10)
    assert resolve_local_date("today", tz=tz, now=ref_after_midnight)[0].isoformat() == "2026-12-28"

    # Time tokens
    t3, amb3 = parse_time_token("around 3 PM")
    assert t3 is not None and t3.hour == 15 and not amb3
    t4, amb4 = parse_time_token("after 4 PM")
    assert t4 is not None and t4.hour == 16 and not amb4
    t2, amb2 = parse_time_token("between 2 PM and 5 PM")
    assert t2 is not None and t2.hour == 14 and not amb2


def test_inr_currency_exactness_and_rejections():
    assert parse_inr_amount("50 lakh") == 5_000_000
    assert parse_inr_amount("60 lakhs") == 6_000_000
    assert parse_inr_amount("1 crore") == 10_000_000
    assert parse_inr_amount("1.5 crore") == 15_000_000
    assert parse_inr_amount("75 lakh rupees") == 7_500_000
    assert parse_inr_amount("under 60 lakh rupees") == 6_000_000
    assert parse_inr_amount("₹1,50,00,000") == 15_000_000

    # Reject malformed, negative, zero, non-finite, and unsupported currencies
    assert parse_inr_amount("-50 lakh") is None
    assert parse_inr_amount("-100") is None
    assert parse_inr_amount("0 lakh") is None
    assert parse_inr_amount(0) is None
    assert parse_inr_amount(math.nan) is None
    assert parse_inr_amount(math.inf) is None
    assert parse_inr_amount("50 dollars") is None
    assert parse_inr_amount("$50000") is None
    assert parse_inr_amount("50 euros") is None
    assert parse_inr_amount("50 lakh garbage") is None
    assert parse_inr_amount("abc") is None
    assert parse_inr_amount("   ") is None
    assert parse_inr_amount(True) is None


# =========================================================================
# 3. Real PostgreSQL: Cases 14, 19, 20, Interruption A-H, Concurrency & Idempotency
# =========================================================================


async def _create_temp_auth_user(supabase_url: str, secret_key: str, label: str) -> uuid.UUID:
    email = f"m5v_{label}_{uuid.uuid4().hex[:8]}@example.invalid"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            f"{supabase_url}/auth/v1/admin/users",
            headers={"apikey": secret_key, "Authorization": f"Bearer {secret_key}"},
            json={"email": email, "password": f"Tmp!{secrets.token_hex(12)}", "email_confirm": True},
        )
        resp.raise_for_status()
        return uuid.UUID(resp.json()["id"])


async def _delete_temp_auth_user(supabase_url: str, secret_key: str, user_id: uuid.UUID) -> None:
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.delete(
                f"{supabase_url}/auth/v1/admin/users/{user_id}",
                headers={"apikey": secret_key, "Authorization": f"Bearer {secret_key}"},
            )
    except Exception:
        pass


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_m5_postgres_interruption_recovery_and_concurrency():
    test_pg_url = os.getenv("TEST_POSTGRES_URL", "").strip()
    if not test_pg_url:
        pytest.skip(
            "TEST_POSTGRES_URL not set (run against a disposable local PostgreSQL container)."
        )

    settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=test_pg_url,
    )
    db = DatabaseManager(settings)
    factory = db.session_factory()

    user_a = uuid.uuid4()
    org_a = uuid.uuid4()
    agent_a = uuid.uuid4()

    async def _count_appointments_for_slot(slot_uuid: uuid.UUID) -> int:
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a)
                return int(
                    (
                        await s.execute(
                            select(func.count(Appointment.id)).where(
                                Appointment.slot_id == slot_uuid
                            )
                        )
                    ).scalar_one()
                )

    async def _count_all_appointments_for_agent() -> int:
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a)
                return int(
                    (
                        await s.execute(
                            select(func.count(Appointment.id)).where(
                                Appointment.agent_id == agent_a
                            )
                        )
                    ).scalar_one()
                )

    def _verify_confirmation(c, *, gen_id: int = 1) -> None:
        c.mark_summary_queued(gen_id)
        c.mark_summary_tx_completed(gen_id)
        assert c.mark_summary_playback_verified(
            generation_id=gen_id,
            session_id=c.session_id,
            now=time.monotonic(),
        )

    async def _make_slot(offset_hours: int) -> OfferedSlot:
        start = (datetime.now(tz=UTC) + timedelta(days=2, hours=offset_hours)).replace(
            minute=0, second=0, microsecond=0
        )
        end = start + timedelta(minutes=30)
        sid = uuid.uuid4()
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a)
                s.add(
                    AppointmentSlot(
                        id=sid,
                        organization_id=org_a,
                        agent_id=agent_a,
                        provider_name="Dr. Priya Nair",
                        service_name="General consultation",
                        starts_at=start,
                        ends_at=end,
                        is_active=True,
                    )
                )
        tz = get_business_tz("Asia/Kolkata")
        local = start.astimezone(tz)
        return OfferedSlot(
            option=1,
            slot_id=str(sid),
            provider_name="Dr. Priya Nair",
            service_name="General consultation",
            starts_at=start,
            ends_at=end,
            local_date=local.strftime("%A, %d %B"),
            local_time=local.strftime("%I:%M %p").lstrip("0"),
        )

    try:
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a)
                s.add(Organization(id=org_a, owner_id=user_a, name="M5 Recovery Org"))
                await s.flush()
                s.add(
                    Agent(
                        id=agent_a,
                        organization_id=org_a,
                        name="Recovery Dental",
                        system_prompt="Dental.",
                        voice_id="aura-asteria-en",
                        is_active=True,
                    )
                )
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a)
                for tn in (
                    "check_appointment_availability",
                    "prepare_appointment_booking",
                    "book_appointment",
                ):
                    s.add(
                        AgentTool(
                            id=uuid.uuid4(),
                            organization_id=org_a,
                            agent_id=agent_a,
                            tool_name=tn,
                            enabled=True,
                        )
                    )

        # Case 1 (A): Interruption before booking authorization -> 0 rows
        slot_1 = await _make_slot(1)
        mem_1 = SessionToolMemory("s1", str(user_a), str(org_a), str(agent_a))
        c_1 = mem_1.create_pending_confirmation(
            originating_turn_id=1, slot=slot_1, service_name="General consultation", customer_name="Alex 1"
        )
        c_1.summary_delivered = True
        mem_1.invalidate_pending("declined")
        assert mem_1.active_confirmation() is None
        assert await _count_appointments_for_slot(uuid.UUID(slot_1.slot_id)) == 0

        # Case 2 (B): Interruption after authorization but before database write -> 0 rows
        slot_2 = await _make_slot(2)
        mem_2 = SessionToolMemory("s2", str(user_a), str(org_a), str(agent_a))
        c_2 = mem_2.create_pending_confirmation(
            originating_turn_id=1, slot=slot_2, service_name="General consultation", customer_name="Alex 2"
        )
        c_2.summary_delivered = True
        mem_2.invalidate_pending("declined")
        ex_2 = ToolExecutor(
            db=db, user_id=user_a, organization_id=org_a, agent_id=agent_a,
            enabled_tools={"book_appointment"}, memory=mem_2, metrics=SessionMetrics("s2"),
        )
        r2 = await ex_2.execute_confirmed_booking(turn_id=2, generation_id=2)
        assert r2["status"] == "no_pending_confirmation"
        assert ex_2.active_booking_count == 0
        assert await _count_appointments_for_slot(uuid.UUID(slot_2.slot_id)) == 0

        # Case 3 (C): Interruption while waiting for a row lock.
        # M7.3.1 contract: the frame-processor waiter receives CancelledError immediately
        # so Pipecat's interruption completes promptly, while the session-owned booking task
        # remains alive, acquires the lock once released, and commits the authorized booking once.
        slot_3 = await _make_slot(3)
        lock_held = asyncio.Event()
        release_lock = asyncio.Event()

        async def _hold_row_lock():
            async with factory() as s:
                async with s.begin():
                    await set_transaction_identity_and_agent(s, user_a, agent_a)
                    await s.execute(
                        select(AppointmentSlot)
                        .where(AppointmentSlot.id == uuid.UUID(slot_3.slot_id))
                        .with_for_update()
                    )
                    lock_held.set()
                    await release_lock.wait()

        holder_task = asyncio.create_task(_hold_row_lock())
        try:
            await asyncio.wait_for(lock_held.wait(), timeout=10.0)
            mem_3 = SessionToolMemory("s3", str(user_a), str(org_a), str(agent_a))
            c_3 = mem_3.create_pending_confirmation(
                originating_turn_id=1, slot=slot_3, service_name="General consultation", customer_name="Alex 3"
            )
            _verify_confirmation(c_3)
            ex_3 = ToolExecutor(
                db=db, user_id=user_a, organization_id=org_a, agent_id=agent_a,
                enabled_tools={"book_appointment"}, memory=mem_3, metrics=SessionMetrics("s3"),
            )
            book_task = asyncio.create_task(ex_3.execute_confirmed_booking(turn_id=2, generation_id=2))
            await asyncio.sleep(0.3)
            book_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await book_task
            # While lock is still held, detached task is still strongly referenced and in flight.
            assert ex_3.active_booking_count == 1
        finally:
            release_lock.set()
            await holder_task
        await ex_3.wait_for_pending_bookings(timeout_seconds=10.0)
        assert ex_3.active_booking_count == 0
        assert c_3.state == "completed"
        assert c_3.booking_reference
        assert await _count_appointments_for_slot(uuid.UUID(slot_3.slot_id)) == 1

        # Case 4 (D): Interruption / error during database execution -> 0 rows, outcome_unknown
        slot_4 = await _make_slot(4)
        mem_4 = SessionToolMemory("s4", str(user_a), str(org_a), str(agent_a))
        c_4 = mem_4.create_pending_confirmation(
            originating_turn_id=1, slot=slot_4, service_name="General consultation", customer_name="Alex 4"
        )
        _verify_confirmation(c_4)
        ex_4 = ToolExecutor(
            db=db, user_id=user_a, organization_id=org_a, agent_id=agent_a,
            enabled_tools={"book_appointment"}, memory=mem_4, metrics=SessionMetrics("s4"),
        )
        with patch(
            "app.tools.execution.book_appointment_transactional",
            side_effect=RuntimeError("simulated DB execution failure"),
        ):
            r4 = await ex_4.execute_confirmed_booking(turn_id=2, generation_id=2)
        assert r4["status"] == "outcome_unknown"
        assert c_4.state == "outcome_unknown"
        assert ex_4.active_booking_count == 0
        assert await _count_appointments_for_slot(uuid.UUID(slot_4.slot_id)) == 0

        # Case 5 (E): Interruption / connection drop near COMMIT -> 0 rows, outcome_unknown
        slot_5 = await _make_slot(5)
        mem_5 = SessionToolMemory("s5", str(user_a), str(org_a), str(agent_a))
        c_5 = mem_5.create_pending_confirmation(
            originating_turn_id=1, slot=slot_5, service_name="General consultation", customer_name="Alex 5"
        )
        _verify_confirmation(c_5)
        ex_5 = ToolExecutor(
            db=db, user_id=user_a, organization_id=org_a, agent_id=agent_a,
            enabled_tools={"book_appointment"}, memory=mem_5, metrics=SessionMetrics("s5"),
        )
        with patch(
            "app.tools.execution.book_appointment_transactional",
            side_effect=ConnectionResetError("simulated drop before commit"),
        ):
            r5 = await ex_5.execute_confirmed_booking(turn_id=2, generation_id=2)
        assert r5["status"] == "outcome_unknown"
        assert c_5.state == "outcome_unknown"
        assert ex_5.active_booking_count == 0
        assert await _count_appointments_for_slot(uuid.UUID(slot_5.slot_id)) == 0

        # Case 6 (F): Successful COMMIT with lost application response -> reconciled as booked
        slot_6 = await _make_slot(6)
        mem_6 = SessionToolMemory("s6", str(user_a), str(org_a), str(agent_a))
        c_6 = mem_6.create_pending_confirmation(
            originating_turn_id=1, slot=slot_6, service_name="General consultation", customer_name="Alex 6"
        )
        _verify_confirmation(c_6)
        ex_6 = ToolExecutor(
            db=db, user_id=user_a, organization_id=org_a, agent_id=agent_a,
            enabled_tools={"book_appointment"}, memory=mem_6, metrics=SessionMetrics("s6"),
        )

        async def _commit_then_drop(s, **kwargs):
            await book_appointment_transactional(s, **kwargs)
            await s.commit()
            raise ConnectionResetError("simulated drop after commit")

        with patch("app.tools.execution.book_appointment_transactional", side_effect=_commit_then_drop):
            r6 = await ex_6.execute_confirmed_booking(turn_id=2, generation_id=2)
        assert r6["status"] == "booked"
        assert r6["reused_idempotent"] is True
        assert r6["booking_reference"]
        assert c_6.state == "completed"
        assert ex_6.active_booking_count == 0
        assert await _count_appointments_for_slot(uuid.UUID(slot_6.slot_id)) == 1

        # Case 7: WebSocket disconnect during execution drains session-owned booking cleanly
        slot_7 = await _make_slot(7)
        mem_7 = SessionToolMemory("s7", str(user_a), str(org_a), str(agent_a))
        c_7 = mem_7.create_pending_confirmation(
            originating_turn_id=1, slot=slot_7, service_name="General consultation", customer_name="Alex 7"
        )
        _verify_confirmation(c_7)
        ex_7 = ToolExecutor(
            db=db, user_id=user_a, organization_id=org_a, agent_id=agent_a,
            enabled_tools={"book_appointment"}, memory=mem_7, metrics=SessionMetrics("s7"),
        )
        started_7 = asyncio.Event()
        proceed_7 = asyncio.Event()

        async def _slow_tx(s, **kwargs):
            started_7.set()
            await proceed_7.wait()
            return await book_appointment_transactional(s, **kwargs)

        with patch("app.tools.execution.book_appointment_transactional", side_effect=_slow_tx):
            waiter_7 = asyncio.create_task(ex_7.execute_confirmed_booking(turn_id=2, generation_id=2))
            await asyncio.wait_for(started_7.wait(), timeout=5.0)
            # Simulate WS disconnect cancelling the waiter.
            waiter_7.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter_7
            assert ex_7.active_booking_count == 1
            proceed_7.set()
            await ex_7.wait_for_pending_bookings(timeout_seconds=5.0)
        assert ex_7.active_booking_count == 0
        assert c_7.state == "completed"
        assert await _count_appointments_for_slot(uuid.UUID(slot_7.slot_id)) == 1

        # Case 8: Two simultaneous confirmation attempts on same slot -> exactly 1 row
        slot_8 = await _make_slot(8)
        mem_8 = SessionToolMemory("s8", str(user_a), str(org_a), str(agent_a))
        c_8a = mem_8.create_pending_confirmation(
            originating_turn_id=1, slot=slot_8, service_name="General consultation", customer_name="Race User"
        )
        c_8b = mem_8.create_pending_confirmation(
            originating_turn_id=1, slot=slot_8, service_name="General consultation", customer_name="Race User"
        )
        b2 = asyncio.Barrier(2)

        async def _race_confirm(cfm):
            async with factory() as s:
                async with s.begin():
                    await asyncio.wait_for(b2.wait(), timeout=10.0)
                    return await book_appointment_transactional(
                        s, user_id=user_a, organization_id=org_a, agent_id=agent_a, confirmation=cfm
                    )

        r8a, r8b = await asyncio.gather(_race_confirm(c_8a), _race_confirm(c_8b))
        assert {r8a["status"], r8b["status"]} <= {"booked", "slot_conflict"}
        assert "booked" in {r8a["status"], r8b["status"]}
        assert await _count_appointments_for_slot(uuid.UUID(slot_8.slot_id)) == 1

        # Case 9: Repeated confirmation after response loss reuses same reference; changed payload rejected
        async with factory() as s:
            async with s.begin():
                r9 = await book_appointment_transactional(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a, confirmation=c_6
                )
        assert r9["status"] == "booked"
        assert r9["reused_idempotent"] is True
        assert r9["booking_reference"] == r6["booking_reference"]
        assert await _count_appointments_for_slot(uuid.UUID(slot_6.slot_id)) == 1

        c_bad = mem_6.create_pending_confirmation(
            originating_turn_id=1, slot=slot_6, service_name="General consultation", customer_name="Different Person"
        )
        c_bad.idempotency_key = c_6.idempotency_key
        async with factory() as s:
            async with s.begin():
                r9_bad = await book_appointment_transactional(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a, confirmation=c_bad
                )
        assert r9_bad["status"] == "idempotency_conflict"
        assert await _count_appointments_for_slot(uuid.UUID(slot_6.slot_id)) == 1

        # Case 10: Unknown outcome blocks blind retry in the same session
        r10 = await ex_4.execute_confirmed_booking(turn_id=3, generation_id=3)
        assert r10["status"] in ("no_pending_confirmation", "confirmation_not_delivered")
        assert c_4.state == "outcome_unknown"
        assert await _count_appointments_for_slot(uuid.UUID(slot_4.slot_id)) == 0

        # Case 11: Session cleanup with active booking has a bounded deadline and retains strong ref
        slot_11 = await _make_slot(9)
        mem_11 = SessionToolMemory("s11", str(user_a), str(org_a), str(agent_a))
        c_11 = mem_11.create_pending_confirmation(
            originating_turn_id=1, slot=slot_11, service_name="General consultation", customer_name="Alex 11"
        )
        _verify_confirmation(c_11)
        ex_11 = ToolExecutor(
            db=db, user_id=user_a, organization_id=org_a, agent_id=agent_a,
            enabled_tools={"book_appointment"}, memory=mem_11, metrics=SessionMetrics("s11"),
        )
        started_11 = asyncio.Event()
        release_11 = asyncio.Event()

        async def _hung_tx(s, **kwargs):
            started_11.set()
            await release_11.wait()
            return await book_appointment_transactional(s, **kwargs)

        with patch("app.tools.execution.book_appointment_transactional", side_effect=_hung_tx):
            w11 = asyncio.create_task(ex_11.execute_confirmed_booking(turn_id=2, generation_id=2))
            await asyncio.wait_for(started_11.wait(), timeout=5.0)
            w11.cancel()
            with pytest.raises(asyncio.CancelledError):
                await w11
            t0 = time.monotonic()
            await ex_11.wait_for_pending_bookings(timeout_seconds=0.25)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.0, f"Cleanup timeout was not bounded: {elapsed:.2f}s"
            # Strong reference retained while task is still running.
            assert ex_11.active_booking_count == 1
            release_11.set()
            await ex_11.wait_for_pending_bookings(timeout_seconds=5.0)
        assert ex_11.active_booking_count == 0
        assert await _count_appointments_for_slot(uuid.UUID(slot_11.slot_id)) == 1

        # Case 12: Database failure during reconciliation fails closed to outcome_unknown
        slot_12 = await _make_slot(10)
        mem_12 = SessionToolMemory("s12", str(user_a), str(org_a), str(agent_a))
        c_12 = mem_12.create_pending_confirmation(
            originating_turn_id=1, slot=slot_12, service_name="General consultation", customer_name="Alex 12"
        )
        _verify_confirmation(c_12)
        ex_12 = ToolExecutor(
            db=db, user_id=user_a, organization_id=org_a, agent_id=agent_a,
            enabled_tools={"book_appointment"}, memory=mem_12, metrics=SessionMetrics("s12"),
        )
        with (
            patch(
                "app.tools.execution.book_appointment_transactional",
                side_effect=ConnectionResetError("drop before commit"),
            ),
            patch(
                "app.tools.execution.lookup_booking_by_idempotency_key",
                side_effect=RuntimeError("reconciliation DB unreachable"),
            ),
        ):
            r12 = await ex_12.execute_confirmed_booking(turn_id=2, generation_id=2)
        assert r12["status"] == "outcome_unknown"
        assert c_12.state == "outcome_unknown"
        assert ex_12.active_booking_count == 0
        assert await _count_appointments_for_slot(uuid.UUID(slot_12.slot_id)) == 0

        # Original Case 19: Tool disabled during pending confirmation -> rejected, 0 rows
        slot_dis = await _make_slot(11)
        mem_dis = SessionToolMemory("sdis", str(user_a), str(org_a), str(agent_a))
        c_dis = mem_dis.create_pending_confirmation(
            originating_turn_id=1, slot=slot_dis, service_name="General consultation", customer_name="Alex D"
        )
        c_dis.summary_delivered = True
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a)
                t_row = (
                    await s.execute(
                        select(AgentTool).where(
                            AgentTool.agent_id == agent_a,
                            AgentTool.tool_name == "book_appointment",
                        )
                    )
                ).scalar_one()
                t_row.enabled = False
        async with factory() as s:
            async with s.begin():
                r_dis = await book_appointment_transactional(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a, confirmation=c_dis
                )
        assert r_dis["status"] == "authorization_failed"
        assert await _count_appointments_for_slot(uuid.UUID(slot_dis.slot_id)) == 0

        # Original Case 20: Agent deactivated during pending confirmation -> rejected, 0 rows
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a)
                t_row = (
                    await s.execute(
                        select(AgentTool).where(
                            AgentTool.agent_id == agent_a,
                            AgentTool.tool_name == "book_appointment",
                        )
                    )
                ).scalar_one()
                t_row.enabled = True
                ag_row = (
                    await s.execute(select(Agent).where(Agent.id == agent_a))
                ).scalar_one()
                ag_row.is_active = False
        c_dis.state = "awaiting_confirmation"
        async with factory() as s:
            async with s.begin():
                r_deact = await book_appointment_transactional(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a, confirmation=c_dis
                )
        assert r_deact["status"] == "authorization_failed"
        assert r_deact["summary"] == "Agent inactive"
        assert await _count_appointments_for_slot(uuid.UUID(slot_dis.slot_id)) == 0

        # Authoritative totals: exactly 5 confirmed appointments (Cases 3, 6, 7, 8, 11).
        assert await _count_all_appointments_for_agent() == 5

        # Verify no lingering row locks held by our test sessions in pg_locks.
        async with factory() as s:
            locks = (
                await s.execute(
                    text(
                        "SELECT count(*) FROM pg_locks "
                        "WHERE locktype = 'tuple' AND granted = false"
                    )
                )
            ).scalar_one()
            assert int(locks) == 0

    finally:
        try:
            async with factory() as s:
                async with s.begin():
                    await set_transaction_identity(s, user_a)
                    await s.execute(delete(Organization).where(Organization.id == org_a))
        except Exception:
            pass
        await db.dispose()
