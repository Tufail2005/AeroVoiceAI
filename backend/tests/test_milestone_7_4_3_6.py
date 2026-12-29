"""Milestone 7.4.3.6 — Authoritative Tool Execution, Temporal Integrity & Booking Date Safety."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, time, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.rag.retrieval import RetrievedChunk, RetrievalResult, format_knowledge_context, select_adaptive_context
from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    is_post_cancellation_slot_recheck,
)
from app.tools.dental import (
    book_appointment_transactional,
    check_appointment_availability,
    prepare_appointment_booking,
    resolve_local_prepare_booking,
)
from app.tools.execution import ToolExecutor
from app.tools.schemas import (
    CheckAppointmentAvailabilityInput,
    PrepareAppointmentBookingInput,
    get_business_tz,
    resolve_local_date,
)
from app.tools.spoken import render_spoken_tool_result
from app.voice.metrics import SessionMetrics
from app.voice.routing import route_utterance

DENTAL_TOOLS = {
    "check_appointment_availability",
    "prepare_appointment_booking",
    "cancel_appointment",
}


def _make_memory(tz: str = "Asia/Kolkata") -> SessionToolMemory:
    mem = SessionToolMemory(
        session_id="sess-m7436",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
    )
    mem.default_timezone = tz
    return mem


def _make_slot(
    *,
    option: int,
    slot_id: str,
    provider: str,
    service: str,
    local_date_iso: str,
    hour: int,
    minute: int = 0,
    tz_name: str = "Asia/Kolkata",
) -> OfferedSlot:
    tz = get_business_tz(tz_name)
    d = date.fromisoformat(local_date_iso)
    start_local = datetime.combine(d, time(hour, minute), tzinfo=tz)
    end_local = start_local + timedelta(minutes=30)
    return OfferedSlot(
        option=option,
        slot_id=slot_id,
        provider_name=provider,
        service_name=service,
        starts_at=start_local.astimezone(UTC),
        ends_at=end_local.astimezone(UTC),
        local_date=start_local.strftime("%A, %d %B"),
        local_time=start_local.strftime("%I:%M %p").lstrip("0"),
        business_local_date=local_date_iso,
        timezone_name=tz_name,
    )


def _fake_db_slot_row(
    *,
    slot_id: uuid.UUID,
    org_id: uuid.UUID,
    agent_id: uuid.UUID,
    provider: str,
    service: str,
    starts_at_utc: datetime,
    ends_at_utc: datetime,
) -> MagicMock:
    row = MagicMock()
    row.id = slot_id
    row.organization_id = org_id
    row.agent_id = agent_id
    row.provider_name = provider
    row.service_name = service
    row.starts_at = starts_at_utc
    row.ends_at = ends_at_utc
    row.is_active = True
    return row


class _FakeExecuteResult:
    def __init__(self, row: object = None, rows: list[object] | None = None) -> None:
        self._row = row
        self._rows = rows or []

    def scalar_one_or_none(self) -> object:
        return self._row

    def one_or_none(self) -> object:
        return self._row

    def scalars(self) -> MagicMock:
        s = MagicMock()
        s.all.return_value = self._rows
        return s


# ---------------------------------------------------------------------------
# Part 2 — Tool execution policy classification & ToolExecutor enforcement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected_policy"),
    [
        ("Hi there!", "FORBIDDEN"),
        ("My friend is experiencing toothache.", "FORBIDDEN"),
        ("My name is Tufail Ahmed.", "FORBIDDEN"),
        ("What are your opening hours?", "FORBIDDEN"),
        ("How much does a root canal cost?", "FORBIDDEN"),
        ("What did I just say?", "FORBIDDEN"),
        ("Thanks, sounds good.", "FORBIDDEN"),
        ("Do you have any appointment tomorrow?", "REQUIRED_READ_ONLY"),
        ("Check availability for Friday.", "REQUIRED_READ_ONLY"),
        ("What slots are available today?", "REQUIRED_READ_ONLY"),
        ("Show me another consultation tomorrow.", "REQUIRED_READ_ONLY"),
    ],
)
def test_routing_tool_execution_policy_matrix(utterance: str, expected_policy: str) -> None:
    dec = route_utterance(
        utterance,
        is_final=True,
        enabled_tools=DENTAL_TOOLS,
        has_ready_documents=True,
    )
    assert dec.tool_execution_policy == expected_policy


@pytest.mark.asyncio
async def test_tool_executor_blocks_forbidden_unsolicited_tool_call() -> None:
    mem = _make_memory()
    mem.active_tool_policy = "FORBIDDEN"
    mem.active_allowed_tools = ()
    metrics = MagicMock()
    events: list[tuple[str, dict[str, object]]] = []
    metrics.session_id = "sess-pol"
    metrics.log_event = lambda ev, **kw: events.append((ev, kw))
    db = MagicMock()
    executor = ToolExecutor(
        db=db,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        enabled_tools=DENTAL_TOOLS,
        memory=mem,
        metrics=metrics,
    )
    res = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="call_unsolicited",
        raw_arguments={"date_text": "today"},
        turn_id=2,
        generation_id=2,
    )
    assert res["status"] == "policy_blocked"
    assert any(ev == "unauthorized_tool_request_blocked" for ev, _ in events)
    db.session.assert_not_called()


# ---------------------------------------------------------------------------
# Part 3 — Controlled-clock business timezone date resolution
# ---------------------------------------------------------------------------


def test_controlled_clock_date_resolution_boundaries() -> None:
    ist = get_business_tz("Asia/Kolkata")
    est = timezone(timedelta(hours=-5), name="EST")

    # Dec 29 -> Dec 30
    now_dec29 = datetime(2026, 12, 29, 14, 30, tzinfo=ist)
    assert resolve_local_date("today", tz=ist, now=now_dec29) == (date(2026, 12, 29), None)
    assert resolve_local_date("tomorrow", tz=ist, now=now_dec29) == (date(2026, 12, 30), None)
    assert resolve_local_date("day after tomorrow", tz=ist, now=now_dec29) == (date(2026, 12, 31), None)
    assert resolve_local_date("tomorrow evening", tz=ist, now=now_dec29) == (date(2026, 12, 30), None)
    assert resolve_local_date("this evening", tz=ist, now=now_dec29) == (date(2026, 12, 29), None)
    assert resolve_local_date("Tuesday, December 29", tz=ist, now=now_dec29) == (date(2026, 12, 29), None)
    assert resolve_local_date("Wednesday, 30 December 2026", tz=ist, now=now_dec29) == (date(2026, 12, 30), None)

    # Dec 31 -> Jan 1 year rollover
    now_dec31 = datetime(2026, 12, 31, 23, 45, tzinfo=ist)
    assert resolve_local_date("tomorrow", tz=ist, now=now_dec31) == (date(2027, 1, 1), None)
    assert resolve_local_date("next monday", tz=ist, now=now_dec31) == (date(2027, 1, 4), None)

    # Leap year Feb 28 -> Feb 29 (2028)
    now_leap = datetime(2028, 2, 28, 10, 0, tzinfo=ist)
    assert resolve_local_date("tomorrow", tz=ist, now=now_leap) == (date(2028, 2, 29), None)

    # UTC vs business local date difference (2026-12-29T20:00Z is Dec 30 01:30 in IST, Dec 29 15:00 in EST)
    utc_instant = datetime(2026, 12, 29, 20, 0, tzinfo=UTC)
    assert resolve_local_date("today", tz=ist, now=utc_instant) == (date(2026, 12, 30), None)
    assert resolve_local_date("today", tz=est, now=utc_instant) == (date(2026, 12, 29), None)

    # select_slot derives business-local date, NOT raw UTC date
    mem = _make_memory("Asia/Kolkata")
    slot = OfferedSlot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider_name="Dr. Arjun Rao",
        service_name="General consultation",
        starts_at=utc_instant,
        ends_at=utc_instant + timedelta(minutes=30),
        local_date="Wednesday, 30 December",
        local_time="1:30 AM",
    )
    mem.select_slot(slot, timezone_name="Asia/Kolkata")
    assert mem.requested_date == "2026-12-30"


# ---------------------------------------------------------------------------
# Part 4 — Date intent precedence over stale slot selection
# ---------------------------------------------------------------------------


def test_date_intent_precedence_with_existing_snapshot() -> None:
    dec = route_utterance(
        "Do you have any appointment tomorrow?",
        enabled_tools=DENTAL_TOOLS,
        has_recent_slots=True,
        awaiting_field="slot",
    )
    assert dec.category == "business_tool_request"
    assert dec.sub_intent == "availability_query"
    assert dec.tool_execution_policy == "REQUIRED_READ_ONLY"
    assert dec.required_tool_name == "check_appointment_availability"
    assert dec.requires_fresh_availability is True
    assert dec.explicit_date_text == "tomorrow"

    chg = route_utterance(
        "Actually, make it Friday.",
        enabled_tools=DENTAL_TOOLS,
        has_recent_slots=True,
        awaiting_field="slot",
    )
    assert chg.tool_execution_policy == "REQUIRED_READ_ONLY"
    assert chg.explicit_date_text == "friday"
    assert chg.requires_fresh_availability is True

    wa = route_utterance(
        "What about tomorrow?",
        enabled_tools=DENTAL_TOOLS,
        has_recent_slots=True,
        awaiting_field="slot",
    )
    assert wa.tool_execution_policy == "REQUIRED_READ_ONLY"
    assert wa.explicit_date_text == "tomorrow"

    doc = route_utterance(
        "Is the second doctor available tomorrow?",
        enabled_tools=DENTAL_TOOLS,
        has_recent_slots=True,
        awaiting_field="slot",
    )
    assert doc.tool_execution_policy == "REQUIRED_READ_ONLY"
    assert doc.explicit_date_text == "tomorrow"

    ord_sel = route_utterance(
        "Book the second one.",
        enabled_tools=DENTAL_TOOLS,
        has_recent_slots=True,
        awaiting_field="slot",
    )
    assert ord_sel.sub_intent == "slot_selection"
    assert ord_sel.tool_execution_policy == "WORKFLOW_CONTROLLED"


# ---------------------------------------------------------------------------
# Part 5 & 6 — Snapshot integrity & final transaction date guards
# ---------------------------------------------------------------------------


def test_stale_dec29_snapshot_cannot_satisfy_dec30_request() -> None:
    mem = _make_memory("Asia/Kolkata")
    slot_dec29 = _make_slot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider="Dr. Arjun Rao",
        service="General consultation",
        local_date_iso="2026-12-29",
        hour=15,
        minute=30,
    )
    mem.requested_date = "2026-12-29"
    mem.patient_name = "Asis Dutta"
    mem.set_recent_slots([slot_dec29], requested_date="2026-12-29", timezone_name="Asia/Kolkata")
    mem.set_presented_slots([slot_dec29], complete=True)
    mem.select_slot(slot_dec29)

    # Caller explicitly changes date to Dec 30.
    mem.update_constraints(requested_date="2026-12-30", requested_date_source="user_explicit")
    compat, reason = mem.is_snapshot_compatible()
    assert compat is False
    assert reason == "snapshot_date_mismatch"

    # resolve_slot_selection must refuse to resolve against the incompatible Dec 29 snapshot.
    res = mem.resolve_slot_selection("Dr. Arjun.")
    assert res.status == "none"
    assert res.source == "snapshot_incompatible"

    # resolve_local_prepare_booking must reject wrong-date selected slot.
    _, local_err = resolve_local_prepare_booking(
        PrepareAppointmentBookingInput(slot_option=1, customer_name="Asis Dutta"),
        mem,
    )
    assert local_err is not None
    assert local_err["status"] == "slot_date_mismatch"

    # Invalidating selection preserves patient details.
    mem.invalidate_incompatible_selection(reason="requested_date_changed")
    assert mem.selected_slot_id is None
    assert mem.recent_slots == []
    assert mem.patient_name == "Asis Dutta"
    assert mem.requested_date == "2026-12-30"


@pytest.mark.asyncio
async def test_transaction_date_guard_rejects_mismatched_db_slot_date() -> None:
    mem = _make_memory("Asia/Kolkata")
    org_id = uuid.UUID(mem.organization_id)
    agent_id = uuid.UUID(mem.agent_id)
    user_id = uuid.UUID(mem.user_id)
    slot_uuid = uuid.uuid4()
    ist = get_business_tz("Asia/Kolkata")

    # Proposal says Dec 30 3:30 PM, but DB row returned is Dec 29 3:30 PM!
    slot_dec30 = _make_slot(
        option=1,
        slot_id=str(slot_uuid),
        provider="Dr. Arjun Rao",
        service="General consultation",
        local_date_iso="2026-12-30",
        hour=15,
        minute=30,
    )
    conf = mem.create_pending_confirmation(
        originating_turn_id=7,
        slot=slot_dec30,
        service_name="General consultation",
        customer_name="Asis Dutta",
        timezone_name="Asia/Kolkata",
    )
    dec29_start = datetime(2026, 12, 29, 15, 30, tzinfo=ist).astimezone(UTC)
    db_row = _fake_db_slot_row(
        slot_id=slot_uuid,
        org_id=org_id,
        agent_id=agent_id,
        provider="Dr. Arjun Rao",
        service="General consultation",
        starts_at_utc=dec29_start,
        ends_at_utc=dec29_start + timedelta(minutes=30),
    )

    session = AsyncMock()
    session.execute = AsyncMock(
        side_effect=[
            _FakeExecuteResult(row=None),  # set_transaction_identity_and_agent
            _FakeExecuteResult(row=(True, True)),  # Agent.is_active, AgentTool.enabled
            _FakeExecuteResult(row=None),  # idempotency lookup
            _FakeExecuteResult(row=db_row),  # locked slot row (wrong date!)
        ]
    )
    res = await book_appointment_transactional(
        session,
        user_id=user_id,
        organization_id=org_id,
        agent_id=agent_id,
        confirmation=conf,
    )
    assert res["status"] == "slot_date_mismatch"
    assert conf.state == "failed"
    session.add.assert_not_called()


# ---------------------------------------------------------------------------
# Part 8 — Cancelled slot availability recheck & active booking separation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "Is the canceled slot is available?",
        "Is the cancelled slot available?",
        "Is that slot free again?",
        "Can I get that same appointment?",
        "What about the slot I just cancelled?",
        "Is that time still open?",
        "Is the previous appointment available again?",
    ],
)
def test_post_cancellation_slot_recheck_routing_and_detection(utterance: str) -> None:
    assert is_post_cancellation_slot_recheck(utterance, has_cancelled_booking=True) is True
    dec = route_utterance(
        utterance,
        is_final=True,
        enabled_tools=DENTAL_TOOLS,
        has_cancelled_booking=True,
    )
    assert dec.tool_execution_policy == "REQUIRED_READ_ONLY"
    assert dec.required_tool_name == "check_appointment_availability"
    assert dec.sub_intent == "cancelled_slot_recheck"


def test_cancelled_booking_removed_from_active_committed_booking() -> None:
    mem = _make_memory("Asia/Kolkata")
    mem.record_committed_booking(
        {
            "booking_reference": "AV-123456",
            "slot_id": str(uuid.uuid4()),
            "provider_name": "Dr. Arjun Rao",
            "service_name": "General consultation",
            "local_date": "Wednesday, 30 December",
            "local_time": "3:30 PM",
            "status": "confirmed",
        }
    )
    assert mem.last_committed_booking is not None
    mem.mark_committed_booking_cancelled("AV-123456")
    assert mem.active_committed_bookings() == []
    assert mem.last_committed_booking is None
    assert mem.last_cancelled_booking is not None
    assert mem.last_cancelled_booking["booking_reference"] == "AV-123456"


# ---------------------------------------------------------------------------
# Part 9 — Synthetic opening hours completeness (Monday-Friday, Saturday, Sunday)
# ---------------------------------------------------------------------------


def test_opening_hours_preserves_weekday_saturday_and_sunday_groups() -> None:
    def _chunk(idx: int, text: str, score: float) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=f"c{idx}",
            document_id="doc-hours",
            document_title="Clinic Hours Policy",
            page_start=1,
            page_end=1,
            section_title="Opening Hours",
            chunk_type="text",
            content=text,
            rrf_score=score,
        )

    chunks = [
        _chunk(0, "Our clinic is open Monday to Friday from 9:00 AM to 7:00 PM.", 0.032),
        _chunk(1, "On Saturdays, we are open from 9:00 AM to 2:00 PM.", 0.030),
        _chunk(2, "We are closed on Sundays and public holidays.", 0.029),
        _chunk(3, "Holiday exception: closed on January 1st.", 0.025),
    ]
    selected, meta = select_adaptive_context(
        chunks,
        query="What are your opening hours?",
        target_k=3,
        max_k=5,
    )
    joined = " ".join(c.content for c in selected)
    assert "Monday to Friday" in joined
    assert "Saturday" in joined
    assert "Sunday" in joined
    assert meta["evidence_truncated"] is False
    ctx = format_knowledge_context(
        RetrievalResult(
            status="sufficient",
            chunks=selected,
            fused_candidate_count=len(chunks),
            selected_context_count=len(selected),
        )
    )
    assert "9:00 AM to 2:00 PM" in ctx


# ---------------------------------------------------------------------------
# Part 11 — Replay of session 2587d681381b417cad31e6fdf297501d (fixed clock Dec 29)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_replay_session_2587d681_prevents_wrong_date_booking() -> None:
    ist = get_business_tz("Asia/Kolkata")
    fixed_now = datetime(2026, 12, 29, 14, 30, tzinfo=ist)
    mem = _make_memory("Asia/Kolkata")
    org_id = uuid.UUID(mem.organization_id)
    agent_id = uuid.UUID(mem.agent_id)
    user_id = uuid.UUID(mem.user_id)

    # Turn 2: Symptom statement -> FORBIDDEN (zero tools)
    t2 = route_utterance("My friend is experiencing toothache.", enabled_tools=DENTAL_TOOLS)
    assert t2.tool_execution_policy == "FORBIDDEN"

    # Turn 3: Pricing -> RAG only, zero tools
    t3 = route_utterance("How much is a general consultation?", enabled_tools=DENTAL_TOOLS, has_ready_documents=True)
    assert t3.should_retrieve is True
    assert t3.tool_execution_policy == "FORBIDDEN"

    # Turn 4: Opening hours -> RAG only, zero tools
    t4 = route_utterance("What are your opening hours?", enabled_tools=DENTAL_TOOLS, has_ready_documents=True)
    assert t4.should_retrieve is True
    assert t4.tool_execution_policy == "FORBIDDEN"

    # Seed old Dec 29 snapshot (simulating prior availability)
    dec29_slot = _make_slot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider="Dr. Arjun Rao",
        service="General consultation",
        local_date_iso="2026-12-29",
        hour=15,
        minute=30,
    )
    mem.requested_date = "2026-12-29"
    mem.set_recent_slots([dec29_slot], requested_date="2026-12-29", timezone_name="Asia/Kolkata")
    mem.set_presented_slots([dec29_slot], complete=True)
    old_rev = mem.availability_snapshot_revision

    # Turn 5: "Do you have any appointment tomorrow?" -> REQUIRED_READ_ONLY Dec 30 lookup
    t5 = route_utterance(
        "Do you have any appointment tomorrow?",
        enabled_tools=DENTAL_TOOLS,
        has_recent_slots=True,
        awaiting_field="slot",
    )
    assert t5.tool_execution_policy == "REQUIRED_READ_ONLY"
    assert t5.explicit_date_text == "tomorrow"

    dec30_slot_id = uuid.uuid4()
    dec30_start = datetime(2026, 12, 30, 15, 30, tzinfo=ist).astimezone(UTC)
    db_dec30 = _fake_db_slot_row(
        slot_id=dec30_slot_id,
        org_id=org_id,
        agent_id=agent_id,
        provider="Dr. Arjun Rao",
        service="General consultation",
        starts_at_utc=dec30_start,
        ends_at_utc=dec30_start + timedelta(minutes=30),
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=_FakeExecuteResult(rows=[db_dec30]))
    avail = await check_appointment_availability(
        session,
        user_id=user_id,
        organization_id=org_id,
        agent_id=agent_id,
        args=CheckAppointmentAvailabilityInput(date_text=t5.explicit_date_text),
        memory=mem,
        timezone_name="Asia/Kolkata",
        now=fixed_now,
        set_identity=False,
    )
    assert avail["status"] == "available"
    assert avail["slots"][0]["iso_date"] == "2026-12-30"
    assert mem.availability_snapshot_revision == old_rev + 1
    assert mem.requested_date == "2026-12-30"

    spoken = render_spoken_tool_result("check_appointment_availability", avail)
    assert spoken is not None and "30 December" in spoken
    assert "29 December" not in spoken
    mem.record_presented_slots_from_speech(spoken, complete=True, authoritative=True)

    # Turn 6: "Book with the Arjun." -> resolves Dec 30 slot
    sel = mem.resolve_slot_selection("Book with the Arjun.")
    assert sel.status == "resolved" and sel.slot is not None
    assert sel.slot.business_local_date == "2026-12-30"
    mem.select_slot(sel.slot)

    # Patient name collection preserves Dec 30 with verified provenance
    mem.record_patient_name("Asis Dutta", source="current_session_patient_statement", verified=True)
    assert mem.requested_date == "2026-12-30"

    # Authoritative prepare_appointment_booking creates exactly one proposal for Dec 30
    prep_session = AsyncMock()
    prep_session.execute = AsyncMock(return_value=_FakeExecuteResult(row=db_dec30))
    prep = await prepare_appointment_booking(
        prep_session,
        user_id=user_id,
        organization_id=org_id,
        agent_id=agent_id,
        turn_id=7,
        args=PrepareAppointmentBookingInput(customer_name="Asis Dutta"),
        memory=mem,
        timezone_name="Asia/Kolkata",
        set_identity=False,
    )
    assert prep["status"] == "confirmation_required"
    assert "30 December" in prep["confirmation_prompt"]
    assert "29 December" not in prep["confirmation_prompt"]
    assert mem.active_confirmation() is not None
    assert mem.active_confirmation().proposal_revision == 1


@pytest.mark.asyncio
async def test_unavailable_provider_tomorrow_never_falls_back_to_today() -> None:
    ist = get_business_tz("Asia/Kolkata")
    fixed_now = datetime(2026, 12, 29, 14, 30, tzinfo=ist)
    mem = _make_memory("Asia/Kolkata")
    dec29_slot = _make_slot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider="Dr. Arjun Rao",
        service="General consultation",
        local_date_iso="2026-12-29",
        hour=15,
        minute=30,
    )
    mem.requested_date = "2026-12-29"
    mem.set_recent_slots([dec29_slot], requested_date="2026-12-29", timezone_name="Asia/Kolkata")

    session = AsyncMock()
    session.execute = AsyncMock(return_value=_FakeExecuteResult(rows=[]))
    res = await check_appointment_availability(
        session,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        args=CheckAppointmentAvailabilityInput(date_text="tomorrow", provider_name="Dr. Arjun Rao"),
        memory=mem,
        timezone_name="Asia/Kolkata",
        now=fixed_now,
        set_identity=False,
    )
    assert res["status"] == "unavailable"
    assert "Dr. Arjun Rao" in res["message"]
    assert "30 December" in res["message"]
    assert mem.recent_slots == []
    assert mem.selected_slot_id is None


# ---------------------------------------------------------------------------
# M7.4.3.6 Hotfix — Patient Identity Provenance & Unofficial Approval Guard
# (Session 3c0e3b52470d43858887a17cc7c7c488)
# ---------------------------------------------------------------------------


def test_system_prompt_contains_no_hardcoded_personal_names() -> None:
    from app.voice.agent_config import AgentConfig
    from app.voice.pipeline import PLATFORM_VOICE_INSTRUCTIONS, compose_system_prompt

    cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Sarah",
        system_prompt="You are a helpful dental receptionist.",
        greeting_message="Hello!",
        voice_id="aura-2-vesta-en",
    )
    prompt = compose_system_prompt(cfg, enabled_tools=DENTAL_TOOLS)
    assert "tufail" not in PLATFORM_VOICE_INSTRUCTIONS.lower()
    assert "t u f a i l" not in PLATFORM_VOICE_INSTRUCTIONS.lower()
    assert "tufail" not in prompt.lower()
    assert "ahmed" not in prompt.lower()
    assert "Never guess, assume, or invent" in prompt


def test_identity_provenance_rejects_unverified_and_generic_affirmative() -> None:
    from app.tools.confirmation import extract_explicit_name_reply, is_generic_affirmative

    for aff in ("Yes.", "Okay.", "Sure.", "Go ahead.", "Book it.", "Yeah", "ok please"):
        assert is_generic_affirmative(aff) is True
        assert extract_explicit_name_reply(aff) is None

    # Legitimate names must NOT be blocked by a global blacklist.
    assert extract_explicit_name_reply("Tufail Ahmed") == "Tufail Ahmed"
    assert extract_explicit_name_reply("My name is Priya Sharma") == "Priya Sharma"
    assert extract_explicit_name_reply("It's Rohan Verma.") == "Rohan Verma"

    mem = _make_memory()
    # Direct raw assignment without verified provenance must NOT pass.
    mem.patient_name = "Tufail"
    assert mem.has_verified_patient_identity() is False
    name, src, verified, rej = mem.resolve_authoritative_patient_name("Tufail")
    assert name is None
    assert src == "unknown"
    assert verified is False
    assert rej == "unverified_llm_customer_name"

    # Generic affirmative must never be recorded.
    assert mem.record_patient_name("Yes", source="current_session_patient_statement") is False
    assert mem.has_verified_patient_identity() is False


def test_caller_self_intro_reused_without_repetition() -> None:
    mem = _make_memory()
    mem.record_caller_name("Rohan Verma", source="current_session_explicit_introduction")
    mem.beneficiary = "self"
    name, src, verified, rej = mem.resolve_authoritative_patient_name(None)
    assert name == "Rohan Verma"
    assert src == "current_session_explicit_introduction"
    assert verified is True
    assert rej is None
    assert mem.has_verified_patient_identity() is True


def test_friend_appointment_asks_for_friends_full_name_and_separates_caller() -> None:
    mem = _make_memory()
    slot = _make_slot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider="Dr. Arjun Rao",
        service="General consultation",
        local_date_iso="2026-12-30",
        hour=15,
        minute=30,
    )
    mem.record_caller_name("Rohan Verma", source="current_session_explicit_introduction")
    mem.beneficiary = "other"
    mem.patient_relationship = "friend"
    mem.set_recent_slots([slot], requested_date="2026-12-30", timezone_name="Asia/Kolkata")
    mem.set_presented_slots([slot], complete=True)
    mem.select_slot(slot)

    assert mem.missing_patient_name_prompt() == "What is your friend's full name?"
    chosen, err = resolve_local_prepare_booking(
        PrepareAppointmentBookingInput(customer_name="Rohan Verma"),
        mem,
    )
    assert chosen is None
    assert err is not None
    assert err["status"] == "missing_customer_name"
    assert err["rejected_unverified_identity"] is True
    assert err["patient_identity_verified"] is False
    assert err["message"] == "What is your friend's full name?"

    # Supplying the friend's explicit name keeps caller and patient separate.
    mem.record_patient_name("Kabir Das", source="current_session_patient_statement", verified=True)
    assert mem.caller_name == "Rohan Verma"
    assert mem.patient_name == "Kabir Das"
    chosen_ok, err_ok = resolve_local_prepare_booking(
        PrepareAppointmentBookingInput(customer_name="Kabir Das"),
        mem,
    )
    assert err_ok is None
    assert chosen_ok is not None


def test_explicit_name_correction_and_interrupted_capture() -> None:
    mem = _make_memory()
    slot = _make_slot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider="Dr. Arjun Rao",
        service="General consultation",
        local_date_iso="2026-12-30",
        hour=15,
        minute=30,
    )
    mem.set_recent_slots([slot], requested_date="2026-12-30", timezone_name="Asia/Kolkata")
    mem.set_presented_slots([slot], complete=True)
    mem.select_slot(slot)

    # First name captured, then proposal invalidated by correction.
    assert mem.record_patient_name("Asha Rao", source="current_session_patient_statement", verified=True)
    conf = mem.create_pending_confirmation(
        originating_turn_id=4,
        slot=slot,
        service_name="General consultation",
        customer_name="Asha Rao",
    )
    assert conf.patient_identity_source == "current_session_patient_statement"
    assert conf.patient_identity_verified is True

    # Interrupted/rejected name capture clears identity and invalidates approval.
    mem.invalidate_for_correction(clear_patient=True)
    assert mem.has_verified_patient_identity() is False
    assert mem.active_confirmation() is None
    assert mem.selected_slot_id == slot.slot_id

    # Explicit correction establishes new authoritative identity.
    assert mem.record_patient_name("Asha Menon", source="current_session_explicit_correction", verified=True)
    assert mem.patient_name_source == "current_session_explicit_correction"
    assert mem.has_verified_patient_identity() is True


def test_session_agent_and_org_isolation_of_patient_identity() -> None:
    org_a = str(uuid.uuid4())
    org_b = str(uuid.uuid4())
    agent_1 = str(uuid.uuid4())
    agent_2 = str(uuid.uuid4())
    owner_user = str(uuid.uuid4())

    # Session 1 on org_a/agent_1 has verified patient "Prior Patient".
    s1 = SessionToolMemory(session_id="s1", user_id=owner_user, organization_id=org_a, agent_id=agent_1)
    s1.record_patient_name("Prior Patient", source="current_session_patient_statement", verified=True)

    # Sequential session 2 with the same agent & dashboard owner.
    s2 = SessionToolMemory(session_id="s2", user_id=owner_user, organization_id=org_a, agent_id=agent_1)
    # Different agent in same org.
    s3 = SessionToolMemory(session_id="s3", user_id=owner_user, organization_id=org_a, agent_id=agent_2)
    # Different org.
    s4 = SessionToolMemory(session_id="s4", user_id=str(uuid.uuid4()), organization_id=org_b, agent_id=str(uuid.uuid4()))

    for mem in (s2, s3, s4):
        assert mem.patient_name is None
        assert mem.caller_name is None
        assert mem.patient_name_source == "unknown"
        assert mem.patient_name_verified is False
        name, src, ver, rej = mem.resolve_authoritative_patient_name("Prior Patient")
        assert name is None
        assert src == "unknown"
        assert ver is False
        assert rej == "unverified_llm_customer_name"

    # Clearing session 1 wipes all identity provenance.
    s1.clear()
    assert s1.patient_name is None
    assert s1.patient_name_source == "unknown"
    assert s1.patient_name_verified is False


@pytest.mark.asyncio
async def test_replay_session_3c0e3b52_prevents_fabricated_name_and_unofficial_approval() -> None:
    """Full processor-level replay of session 3c0e3b52470d43858887a17cc7c7c488."""
    from pipecat.frames.frames import (
        LLMContextFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
        TTSSpeakFrame,
    )
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection

    from app.voice.agent_config import AgentConfig
    from app.voice.pipeline import _OutboundEventProcessor, _PreLLMEventProcessor

    class _CapturingMetrics(SessionMetrics):
        def log_event(self, event_name: str, **kwargs: object) -> None:  # type: ignore[override]
            events.append((event_name, kwargs))
            super().log_event(event_name, **kwargs)

    mem = _make_memory("Asia/Kolkata")
    events: list[tuple[str, dict[str, object]]] = []
    metrics = _CapturingMetrics(session_id="3c0e3b52470d43858887a17cc7c7c488")

    db = MagicMock()
    executor = ToolExecutor(
        db=db,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        enabled_tools=DENTAL_TOOLS,
        memory=mem,
        metrics=metrics,
    )
    cfg = AgentConfig(
        agent_id=mem.agent_id,
        organization_id=mem.organization_id,
        name="Sarah",
        system_prompt="You are Sarah, a dental receptionist.",
        greeting_message="Hello!",
        voice_id="aura-2-vesta-en",
    )
    ctx = LLMContext(messages=[{"role": "system", "content": "sys"}])
    pre = _PreLLMEventProcessor(
        session_id=metrics.session_id,
        session_metrics=metrics,
        context=ctx,
        agent_config=cfg,
        tool_executor=executor,
        enabled_tools=DENTAL_TOOLS,
    )
    out = _OutboundEventProcessor(
        session_id=metrics.session_id,
        session_metrics=metrics,
        context=ctx,
        tool_executor=executor,
    )
    pre_pushed: list[object] = []
    out_pushed: list[object] = []

    async def _pre_push(frame: object, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pre_pushed.append(frame)

    async def _out_push(frame: object, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        out_pushed.append(frame)

    pre.push_frame = _pre_push  # type: ignore[method-assign]
    out.push_frame = _out_push  # type: ignore[method-assign]

    # Seed tomorrow's Dr. Arjun Rao consultation slot (2026-12-30 3:30 PM).
    dec30_slot = _make_slot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider="Dr. Arjun Rao",
        service="General consultation",
        local_date_iso="2026-12-30",
        hour=15,
        minute=30,
    )
    mem.requested_date = "2026-12-30"
    mem.requested_date_source = "user_explicit"
    mem.requested_date_text = "Wednesday, 30 December"
    mem.set_recent_slots([dec30_slot], requested_date="2026-12-30", timezone_name="Asia/Kolkata")
    mem.set_presented_slots([dec30_slot], complete=True)

    # Turn 6: "Dr. Arjun Rao consultation." -> resolves slot, immediately prompts missing name!
    user_msg_6 = {"role": "user", "content": "Dr. Arjun Rao consultation."}
    ctx.set_messages([{"role": "system", "content": "sys"}, user_msg_6])
    await pre.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)

    assert mem.selected_slot_id == dec30_slot.slot_id
    assert mem.workflow_state == "awaiting_customer_name"
    assert mem.has_verified_patient_identity() is False
    spoken_6 = [f.text for f in pre_pushed if isinstance(f, TTSSpeakFrame)]
    assert spoken_6 == ["What full name should I use for the appointment?"]
    assert any(ev == "missing_patient_name_prompted" for ev, _ in events)

    # Simulate rogue LLM trying to emit "I have your name as Tufail. Shall I book..." before any proposal!
    pre_pushed.clear()
    await out.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await out.process_frame(
        LLMTextFrame(text="I have your name as Tufail. Shall I book the consultation with Dr. Arjun Rao tomorrow at 3:30 PM?"),
        FrameDirection.DOWNSTREAM,
    )
    await out.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    tts_text = "".join(f.text for f in out_pushed if isinstance(f, LLMTextFrame))
    assert "tufail" not in tts_text.lower()
    assert "shall i book" not in tts_text.lower()
    assert tts_text == "What full name should I use for the appointment?"
    assert any(ev == "unofficial_booking_approval_blocked" for ev, _ in events)

    # Turn 7: User says "Yes." while awaiting_customer_name -> NEVER treated as a name or approval!
    pre_pushed.clear()
    user_msg_7 = {"role": "user", "content": "Yes."}
    ctx.set_messages([{"role": "system", "content": "sys"}, user_msg_6, user_msg_7])
    await pre.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)

    assert mem.patient_name is None
    assert mem.has_verified_patient_identity() is False
    assert mem.selected_slot_id == dec30_slot.slot_id
    assert mem.requested_date == "2026-12-30"
    assert mem.active_confirmation() is None
    spoken_7 = [f.text for f in pre_pushed if isinstance(f, TTSSpeakFrame)]
    assert spoken_7 == ["What full name should I use for the appointment?"]

    # Even if LLM invokes prepare_appointment_booking(customer_name="Tufail"), ToolExecutor rejects it!
    prep_rej = await executor.execute_llm_tool(
        tool_name="prepare_appointment_booking",
        tool_call_id="call_fab_001",
        raw_arguments={"customer_name": "Tufail"},
        turn_id=7,
        generation_id=7,
        bypass_turn_policy=True,
    )
    assert prep_rej["status"] == "missing_customer_name"
    assert prep_rej["rejected_unverified_identity"] is True
    assert mem.active_confirmation() is None
    assert any(ev == "unsupported_patient_identity_rejected" for ev, _ in events)
    db.session_factory.assert_not_called()

    # Verify ZERO names leaked into any captured telemetry event payloads.
    for _ev, payload in events:
        flat = str(payload).lower()
        assert "tufail" not in flat

    # Turn 8: Caller finally provides their real name -> verified, ready for authoritative proposal.
    pre_pushed.clear()
    user_msg_8 = {"role": "user", "content": "Priya Sharma."}
    ctx.set_messages([{"role": "system", "content": "sys"}, user_msg_8])
    await pre.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
    assert mem.patient_name == "Priya Sharma"
    assert mem.patient_name_source == "current_session_patient_statement"
    assert mem.has_verified_patient_identity() is True
    assert mem.workflow_state == "awaiting_booking_approval"
    assert mem.selected_slot_id == dec30_slot.slot_id
    assert mem.requested_date == "2026-12-30"

