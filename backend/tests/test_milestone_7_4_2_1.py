"""Milestone 7.4.2.1 tests: service integrity, real cancellation, refusal routing, concise speech, late STT recovery."""

from __future__ import annotations

import os
import time
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.tools.confirmation import (
    OfferedSlot,
    PendingBookingConfirmation,
    PendingCancellationConfirmation,
    SessionToolMemory,
    is_unambiguous_cancellation_decline,
)
from app.tools.dental import (
    book_appointment_transactional,
    cancel_appointment_transactional,
    prepare_appointment_booking,
    prepare_appointment_cancellation,
)
from app.tools.registry import TOOL_REGISTRY, validate_tool_selection
from app.tools.schemas import CancelAppointmentInput, PrepareAppointmentBookingInput
from app.tools.spoken import render_spoken_tool_result
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import count_spoken_words


def _make_memory(
    *,
    session_id: str = "sess-1",
    user_id: str | None = None,
    org_id: str | None = None,
    agent_id: str | None = None,
) -> SessionToolMemory:
    return SessionToolMemory(
        session_id=session_id,
        user_id=user_id or str(uuid.uuid4()),
        organization_id=org_id or str(uuid.uuid4()),
        agent_id=agent_id or str(uuid.uuid4()),
        confirmation_ttl_seconds=120,
    )


def _make_slot(
    *,
    option: int = 2,
    service_name: str = "Dental cleaning",
    provider_name: str = "Dr. Priya Nair",
    hour: int = 11,
) -> OfferedSlot:
    starts = datetime(2026, 12, 29, hour - 5, 30 if hour == 11 else 0, tzinfo=UTC)
    return OfferedSlot(
        option=option,
        slot_id=str(uuid.uuid4()),
        provider_name=provider_name,
        service_name=service_name,
        starts_at=starts,
        ends_at=starts + timedelta(minutes=30),
        local_date="Tuesday, 29 December",
        local_time=f"{hour}:00 AM" if hour < 12 else f"{hour - 12 or 12}:00 PM",
    )


def _fake_db_session_for_slot(slot_obj: object) -> AsyncMock:
    session = AsyncMock()
    exec_result = MagicMock()
    exec_result.scalar_one_or_none.return_value = slot_obj
    session.execute = AsyncMock(return_value=exec_result)
    return session


# ---------------------------------------------------------------------------
# 1. Registry & schema security
# ---------------------------------------------------------------------------


def test_cancel_appointment_schema_rejects_confirmed_authority_flag() -> None:
    with pytest.raises(ValidationError):
        CancelAppointmentInput.model_validate({"confirmed": True})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CancelAppointmentInput.model_validate({"appointment_id": str(uuid.uuid4())})  # type: ignore[arg-type]


def test_cancel_appointment_registry_requires_booking_dependencies() -> None:
    assert "cancel_appointment" in TOOL_REGISTRY
    spec = TOOL_REGISTRY["cancel_appointment"]
    assert spec.display_name == "Cancel appointment"
    assert spec.classification == "confirmation_required"
    assert "book_appointment" in spec.requires_tools

    _, err = validate_tool_selection(["cancel_appointment"])
    assert err is not None and "requires" in err.lower()

    ordered, err_ok = validate_tool_selection(
        [
            "check_appointment_availability",
            "prepare_appointment_booking",
            "book_appointment",
            "cancel_appointment",
        ]
    )
    assert err_ok is None
    assert "cancel_appointment" in ordered


# ---------------------------------------------------------------------------
# 2. P0 service mismatch fix (never silently overwrite cleaning -> consultation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_service_override_triggers_clarification_instead_of_silent_change() -> None:
    mem = _make_memory()
    cleaning_slot = _make_slot(option=2, service_name="Dental cleaning", hour=11)
    mem.set_recent_slots([cleaning_slot])
    mem.set_presented_slots([cleaning_slot], complete=True, intended=True)

    slot_row = MagicMock()
    slot_row.id = uuid.UUID(cleaning_slot.slot_id)
    slot_row.service_name = "Dental cleaning"
    slot_row.provider_name = "Dr. Priya Nair"
    slot_row.starts_at = cleaning_slot.starts_at
    slot_row.ends_at = cleaning_slot.ends_at

    session = _fake_db_session_for_slot(slot_row)
    res = await prepare_appointment_booking(
        session,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        turn_id=3,
        args=PrepareAppointmentBookingInput(
            slot_option=1,
            service_name="General consultation",
            customer_name="Asis",
        ),
        memory=mem,
        set_identity=False,
    )
    assert res["status"] == "service_clarification"
    assert res["mismatch_reason"] == "requested_service_conflict"
    assert "dental cleaning" in res["message"].lower()
    assert mem.pending_booking is None
    assert mem.selected_service_name == "Dental cleaning"


@pytest.mark.asyncio
async def test_symptom_on_cleaning_slot_asks_neutral_clarification() -> None:
    mem = _make_memory()
    mem.caller_mentioned_symptom = True
    cleaning_slot = _make_slot(option=2, service_name="Dental cleaning", hour=11)
    mem.set_recent_slots([cleaning_slot])
    mem.set_presented_slots([cleaning_slot], complete=True, intended=True)

    slot_row = MagicMock()
    slot_row.id = uuid.UUID(cleaning_slot.slot_id)
    slot_row.service_name = "Dental cleaning"
    slot_row.provider_name = "Dr. Priya Nair"
    slot_row.starts_at = cleaning_slot.starts_at
    slot_row.ends_at = cleaning_slot.ends_at

    session = _fake_db_session_for_slot(slot_row)
    res = await prepare_appointment_booking(
        session,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        turn_id=2,
        args=PrepareAppointmentBookingInput(slot_option=1, customer_name="Asis"),
        memory=mem,
        set_identity=False,
    )
    assert res["status"] == "service_clarification"
    assert "dental cleaning" in res["message"].lower()
    assert "would you like that service" in res["message"].lower()

    # Once caller explicitly accepts the service and provides verified name, proposal preserves Dental cleaning.
    mem.service_clarification_accepted = True
    mem.record_patient_name("Asis", source="current_session_patient_statement", verified=True)
    res2 = await prepare_appointment_booking(
        session,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        turn_id=3,
        args=PrepareAppointmentBookingInput(slot_option=1, customer_name="Asis"),
        memory=mem,
        set_identity=False,
    )
    assert res2["status"] == "confirmation_required"
    assert res2["confirmation"]["service_name"] == "Dental cleaning"
    assert "dental cleaning" in res2["confirmation_prompt"].lower()


@pytest.mark.asyncio
async def test_booking_tx_rejects_if_slot_service_changed_after_approval() -> None:
    mem = _make_memory()
    slot = _make_slot(option=2, service_name="Dental cleaning", hour=11)
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=slot,
        service_name="Dental cleaning",
        customer_name="Asis",
    )
    cfm.mark_summary_queued(10)
    cfm.mark_summary_tx_completed(10)
    cfm.mark_summary_playback_verified(10, session_id=mem.session_id)

    # Simulate DB slot service changed between approval and commit.
    changed_slot = MagicMock()
    changed_slot.id = uuid.UUID(slot.slot_id)
    changed_slot.service_name = "General consultation"
    changed_slot.provider_name = slot.provider_name
    changed_slot.starts_at = slot.starts_at

    auth_res = MagicMock()
    auth_res.one_or_none.return_value = (True, True)
    idem_res = MagicMock()
    idem_res.scalar_one_or_none.return_value = None
    slot_res = MagicMock()
    slot_res.scalar_one_or_none.return_value = changed_slot

    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[auth_res, idem_res, slot_res])
    session.add = MagicMock()

    from unittest.mock import patch

    with patch("app.tools.dental.set_transaction_identity_and_agent", new=AsyncMock()):
        out = await book_appointment_transactional(
            session,
            user_id=uuid.UUID(mem.user_id),
            organization_id=uuid.UUID(mem.organization_id),
            agent_id=uuid.UUID(mem.agent_id),
            confirmation=cfm,
        )
    assert out["status"] == "slot_details_changed"
    assert cfm.state == "failed"
    session.add.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Capability-bound cancellation state machine & session scope
# ---------------------------------------------------------------------------


def test_booking_and_cancellation_approvals_are_mutually_isolated() -> None:
    mem = _make_memory()
    slot = _make_slot(option=2, service_name="Dental cleaning", hour=11)
    booking_cfm = mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=slot,
        service_name="Dental cleaning",
        customer_name="Asis",
    )
    assert booking_cfm.action_type == "book_appointment"

    # Requesting cancellation invalidates any conflicting pending booking.
    cxl = mem.create_pending_cancellation(
        originating_turn_id=2,
        appointment_id=str(uuid.uuid4()),
        booking_reference="AV-ABC123",
        slot_id=slot.slot_id,
        provider_name=slot.provider_name,
        service_name=slot.service_name,
        customer_name="Asis",
        local_date=slot.local_date,
        local_time=slot.local_time,
        starts_at_iso=slot.starts_at.isoformat(),
    )
    assert cxl.action_type == "cancel_appointment"
    assert mem.active_confirmation() is None
    assert mem.active_cancellation() is cxl

    # Cannot confirm cancellation before summary playback is verified.
    ok, reason = cxl.can_confirm()
    assert not ok
    assert reason == "summary_generation_missing"

    cxl.mark_summary_queued(42)
    cxl.mark_summary_tx_completed(42)
    ok_verified, _ = cxl.mark_summary_playback_verified(42, session_id=mem.session_id)
    assert ok_verified
    ok2, _ = cxl.can_confirm(expected_revision=cxl.proposal_revision)
    assert ok2

    # Stale revision rejected.
    ok_stale, stale_reason = cxl.can_confirm(expected_revision=cxl.proposal_revision - 1)
    assert not ok_stale and stale_reason == "stale_proposal_revision"

    # Starting a new booking invalidates unresolved cancellation.
    mem.create_pending_confirmation(
        originating_turn_id=3,
        slot=slot,
        service_name="Dental cleaning",
        customer_name="Asis",
    )
    assert mem.active_cancellation() is None


def test_session_scoped_cancellation_target_resolution() -> None:
    mem = _make_memory()
    # No committed bookings
    target, err = mem.resolve_committed_booking_target()
    assert target is None and err == "no_committed_booking"

    # Arbitrary guessed reference is rejected
    target, err = mem.resolve_committed_booking_target(booking_reference="AV-GUESSED")
    assert target is None and err == "not_in_session"

    # One committed booking resolves cleanly
    mem.record_committed_booking(
        {
            "appointment_id": str(uuid.uuid4()),
            "booking_reference": "AV-111AAA",
            "service_name": "Dental cleaning",
            "local_time": "11:00 AM",
        }
    )
    target, err = mem.resolve_committed_booking_target()
    assert err is None and target is not None and target["booking_reference"] == "AV-111AAA"

    # Two committed bookings require disambiguation
    mem.record_committed_booking(
        {
            "appointment_id": str(uuid.uuid4()),
            "booking_reference": "AV-222BBB",
            "service_name": "General consultation",
            "local_time": "2:00 PM",
        }
    )
    target, err = mem.resolve_committed_booking_target()
    assert target is None and err == "ambiguous_target"

    target, err = mem.resolve_committed_booking_target(booking_reference="AV-222BBB")
    assert err is None and target is not None and target["booking_reference"] == "AV-222BBB"


def test_cancellation_decline_phrases() -> None:
    assert is_unambiguous_cancellation_decline("No.")
    assert is_unambiguous_cancellation_decline("Don't cancel it.")
    assert is_unambiguous_cancellation_decline("Keep the appointment.")
    assert is_unambiguous_cancellation_decline("I changed my mind.")
    assert not is_unambiguous_cancellation_decline("Yes, cancel it.")
    assert not is_unambiguous_cancellation_decline("What is your cancellation policy?")


# ---------------------------------------------------------------------------
# 4. Concise spoken availability (5–30 words, single provider mention)
# ---------------------------------------------------------------------------


def test_spoken_availability_is_concise_and_preserves_order() -> None:
    payload = {
        "status": "available",
        "date": "Tuesday, 29 December",
        "slots": [
            {"option": 1, "date": "Tuesday, 29 December", "time": "10:00 AM", "provider": "Dr. Priya Nair", "service": "General consultation"},
            {"option": 2, "date": "Tuesday, 29 December", "time": "11:00 AM", "provider": "Dr. Priya Nair", "service": "Dental cleaning"},
            {"option": 3, "date": "Tuesday, 29 December", "time": "2:00 PM", "provider": "Dr. Priya Nair", "service": "General consultation"},
        ],
    }
    spoken = render_spoken_tool_result("check_appointment_availability", payload)
    assert spoken is not None
    words = count_spoken_words(spoken)
    assert 5 <= words <= 30, f"Expected <=30 words, got {words}: {spoken!r}"
    # Provider mentioned once, not repeated 3 times.
    assert spoken.count("Dr. Priya Nair") == 1
    # Exact slot order preserved.
    assert spoken.index("10 AM") < spoken.index("11 AM") < spoken.index("2 PM")
    assert "cleaning" in spoken.lower()


def test_spoken_cancellation_rendering() -> None:
    cxl_prompt = render_spoken_tool_result(
        "cancel_appointment",
        {
            "status": "cancellation_confirmation_required",
            "confirmation_prompt": "Shall I cancel Asis's dental cleaning with Dr. Priya Nair on Tuesday, 29 December at 11:00 AM?",
        },
    )
    assert cxl_prompt is not None and "cancel" in cxl_prompt.lower()
    assert count_spoken_words(cxl_prompt) <= 30

    done = render_spoken_tool_result(
        "cancel_appointment",
        {"status": "cancelled", "booking_reference": "AV-ABC123"},
    )
    assert done is not None and "AV-ABC123" in done and count_spoken_words(done) <= 20


# ---------------------------------------------------------------------------
# 5. Late Gemini STT turn recovery & orphan detection
# ---------------------------------------------------------------------------


def test_late_stt_final_recovers_original_turn_id_when_no_new_utterance() -> None:
    m = SessionMetrics(session_id="late-stt-1", vad_enabled=True)
    tid = m.start_user_turn()
    m.mark_vad_speech_started_raw(tid)
    m.mark_vad_speech_stopped_raw(tid)
    m.abandon_turn(tid, reason="empty_transcript")

    # Late final arrives with no new VAD onset -> recovers original turn ID.
    recovered_tid = m.mark_final_transcript()
    assert recovered_tid == tid
    assert m._late_transcript_count == 1


def test_late_stt_final_after_new_utterance_does_not_steal_new_turn_id() -> None:
    m = SessionMetrics(session_id="late-stt-2", vad_enabled=True)
    t1 = m.start_user_turn()
    m.mark_vad_speech_started_raw(t1)
    m.mark_vad_speech_stopped_raw(t1)
    m.abandon_turn(t1, reason="empty_transcript")

    # A brand new independent utterance starts before the old final arrives.
    t2 = m.start_user_turn()
    m.mark_vad_speech_started_raw(t2)
    final_tid = m.mark_final_transcript()
    assert final_tid == t2
    assert t2 != t1


# ---------------------------------------------------------------------------
# 6. Optional disposable local PostgreSQL integration tests
# ---------------------------------------------------------------------------

_TEST_DB_URL = os.environ.get("M7421_TEST_DATABASE_URL", "")


@pytest.mark.skipif(not _TEST_DB_URL, reason="M7421_TEST_DATABASE_URL not set")
@pytest.mark.asyncio
async def test_postgres_cancel_and_rebook_lifecycle() -> None:
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.db.models import Agent, AgentTool, Appointment, AppointmentSlot, Organization
    from app.tools.schemas import CancelAppointmentInput

    engine = create_async_engine(_TEST_DB_URL, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        user_id = uuid.uuid4()
        org_id = uuid.uuid4()
        agent_id = uuid.uuid4()
        other_user_id = uuid.uuid4()
        other_org_id = uuid.uuid4()
        other_agent_id = uuid.uuid4()
        slot_id = uuid.uuid4()
        starts = datetime(2026, 12, 29, 5, 30, tzinfo=UTC)

        async with factory() as s:
            async with s.begin():
                s.add(Organization(id=org_id, owner_id=user_id, name="Test Dental Clinic"))
                s.add(Organization(id=other_org_id, owner_id=other_user_id, name="Other Clinic"))
                await s.flush()
                s.add(
                    Agent(
                        id=agent_id,
                        organization_id=org_id,
                        name="Clinic A",
                        system_prompt="Help callers.",
                        voice_id="aura-2-vesta-en",
                        is_active=True,
                    )
                )
                s.add(
                    Agent(
                        id=other_agent_id,
                        organization_id=other_org_id,
                        name="Clinic B",
                        system_prompt="Help callers.",
                        voice_id="aura-2-vesta-en",
                        is_active=True,
                    )
                )
                await s.flush()
                for tn in (
                    "check_appointment_availability",
                    "prepare_appointment_booking",
                    "book_appointment",
                    "cancel_appointment",
                ):
                    s.add(
                        AgentTool(
                            organization_id=org_id,
                            agent_id=agent_id,
                            tool_name=tn,
                            enabled=True,
                        )
                    )
                s.add(
                    AppointmentSlot(
                        id=slot_id,
                        organization_id=org_id,
                        agent_id=agent_id,
                        provider_name="Dr. Priya Nair",
                        service_name="Dental cleaning",
                        starts_at=starts,
                        ends_at=starts + timedelta(minutes=30),
                        is_active=True,
                    )
                )

        mem = _make_memory(
            session_id="pg-sess-1",
            user_id=str(user_id),
            org_id=str(org_id),
            agent_id=str(agent_id),
        )
        slot_obj = OfferedSlot(
            option=1,
            slot_id=str(slot_id),
            provider_name="Dr. Priya Nair",
            service_name="Dental cleaning",
            starts_at=starts,
            ends_at=starts + timedelta(minutes=30),
            local_date="Tuesday, 29 December",
            local_time="11:00 AM",
        )
        cfm = mem.create_pending_confirmation(
            originating_turn_id=1,
            slot=slot_obj,
            service_name="Dental cleaning",
            customer_name="Asis",
        )
        cfm.mark_summary_queued(1)
        cfm.mark_summary_tx_completed(1)
        cfm.mark_summary_playback_verified(1, session_id=mem.session_id)

        # Book appointment
        async with factory() as s:
            async with s.begin():
                booked = await book_appointment_transactional(
                    s,
                    user_id=user_id,
                    organization_id=org_id,
                    agent_id=agent_id,
                    confirmation=cfm,
                )
        assert booked["status"] == "booked"
        assert booked["service_name"] == "Dental cleaning"
        mem.record_committed_booking(booked)
        ref = booked["booking_reference"]

        # Cross-tenant cancellation attempt must fail
        other_mem = _make_memory(
            session_id="pg-sess-other",
            user_id=str(other_user_id),
            org_id=str(other_org_id),
            agent_id=str(other_agent_id),
        )
        other_mem.record_committed_booking(booked)
        async with factory() as s:
            async with s.begin():
                cross = await prepare_appointment_cancellation(
                    s,
                    user_id=other_user_id,
                    organization_id=other_org_id,
                    agent_id=other_agent_id,
                    turn_id=1,
                    args=CancelAppointmentInput(booking_reference=ref),
                    memory=other_mem,
                )
        assert cross["status"] == "unauthorized_target"

        # Authorized prepare & cancel
        async with factory() as s:
            async with s.begin():
                prep = await prepare_appointment_cancellation(
                    s,
                    user_id=user_id,
                    organization_id=org_id,
                    agent_id=agent_id,
                    turn_id=2,
                    args=CancelAppointmentInput(booking_reference=ref),
                    memory=mem,
                )
        assert prep["status"] == "cancellation_confirmation_required"
        cxl = mem.active_cancellation()
        assert cxl is not None
        cxl.mark_summary_queued(2)
        cxl.mark_summary_tx_completed(2)
        cxl.mark_summary_playback_verified(2, session_id=mem.session_id)

        async with factory() as s:
            async with s.begin():
                cancelled = await cancel_appointment_transactional(
                    s,
                    user_id=user_id,
                    organization_id=org_id,
                    agent_id=agent_id,
                    cancellation=cxl,
                )
        assert cancelled["status"] == "cancelled"
        assert cancelled["booking_reference"] == ref

        # Idempotent replay returns cancelled with same reference
        async with factory() as s:
            async with s.begin():
                replay = await cancel_appointment_transactional(
                    s,
                    user_id=user_id,
                    organization_id=org_id,
                    agent_id=agent_id,
                    cancellation=cxl,
                )
        assert replay["status"] == "cancelled" and replay["reused_idempotent"] is True

        # History retained in DB and slot is bookable again
        async with factory() as s:
            rows = (
                await s.execute(select(Appointment).where(Appointment.slot_id == slot_id))
            ).scalars().all()
        assert len(rows) == 1
        assert rows[0].status == "cancelled"
        assert rows[0].cancelled_at is not None
        assert rows[0].cancelled_by == user_id
        assert rows[0].booking_reference == ref

        # Rebook released slot
        cfm2 = mem.create_pending_confirmation(
            originating_turn_id=3,
            slot=slot_obj,
            service_name="Dental cleaning",
            customer_name="Riya",
        )
        cfm2.mark_summary_queued(3)
        cfm2.mark_summary_tx_completed(3)
        cfm2.mark_summary_playback_verified(3, session_id=mem.session_id)
        async with factory() as s:
            async with s.begin():
                rebooked = await book_appointment_transactional(
                    s,
                    user_id=user_id,
                    organization_id=org_id,
                    agent_id=agent_id,
                    confirmation=cfm2,
                )
        assert rebooked["status"] == "booked"
        assert rebooked["booking_reference"] != ref
    finally:
        await engine.dispose()
