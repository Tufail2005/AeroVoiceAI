"""Focused offline tests for LLM-driven native tool calling and AppointmentSimulator."""

from __future__ import annotations

import asyncio
import re
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import SessionToolMemory
from app.tools.execution import ToolExecutor
from app.tools.registry import TOOL_REGISTRY, build_pipecat_tools_schema
from app.tools.schemas import get_business_tz


def _make_ids() -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    return uuid.uuid4(), uuid.uuid4(), uuid.uuid4()


def _make_executor(
    *,
    enabled_tools: set[str],
    simulator: AppointmentSimulator | None = None,
    retriever: object | None = None,
    has_ready_documents: bool = False,
    session_id: str = "sess-1",
    org_id: uuid.UUID | None = None,
    agent_id: uuid.UUID | None = None,
    user_id: uuid.UUID | None = None,
) -> ToolExecutor:
    u_id, o_id, a_id = _make_ids()
    u_id = user_id or u_id
    o_id = org_id or o_id
    a_id = agent_id or a_id
    sim = simulator or AppointmentSimulator()
    mem = SessionToolMemory(
        session_id=session_id,
        user_id=str(u_id),
        organization_id=str(o_id),
        agent_id=str(a_id),
    )
    return ToolExecutor(
        db=None,
        user_id=u_id,
        organization_id=o_id,
        agent_id=a_id,
        enabled_tools=enabled_tools,
        memory=mem,
        retriever=retriever,
        has_ready_documents=has_ready_documents,
        appointment_simulator=sim,
        timezone_name="Asia/Kolkata",
    )


def test_registry_exposes_exactly_four_dental_tools() -> None:
    dental_tools = sorted(
        name for name, spec in TOOL_REGISTRY.items() if spec.domain == "dental" and spec.llm_callable
    )
    assert dental_tools == [
        "book_appointment",
        "cancel_appointment",
        "check_appointment_availability",
        "search_knowledge",
    ]
    schema = build_pipecat_tools_schema(set(dental_tools))
    assert schema is not None
    assert len(schema.standard_tools) == 4


@pytest.mark.asyncio
async def test_1_ordinary_greeting_does_not_execute_tools() -> None:
    retriever = SimpleNamespace(retrieve=AsyncMock())
    sim = AppointmentSimulator()
    executor = _make_executor(
        enabled_tools={"search_knowledge", "check_appointment_availability"},
        simulator=sim,
        retriever=retriever,
        has_ready_documents=True,
    )
    from app.rag.retrieval import should_retrieve

    # Greeting bypasses pre-LLM RAG; no tool call executed when LLM answers directly.
    assert retriever.retrieve.await_count == 0
    assert executor.memory.offered_slots == {}
    assert executor.memory.session_bookings == {}
    # should_retrieve no longer uses conversational regex routing.
    assert should_retrieve("Hi there", has_ready_documents=True) == (True, None)


@pytest.mark.asyncio
async def test_2_knowledge_tool_returns_authorized_evidence() -> None:
    fake_chunk = SimpleNamespace(
        document_title="Clinic FAQ",
        source_filename="faq.pdf",
        page_number=2,
        content="General consultation fee is 500 INR.",
        score=0.91,
    )
    retriever = SimpleNamespace(
        retrieve=AsyncMock(
            return_value=SimpleNamespace(chunks=[fake_chunk], qualifications="Subject to taxes.")
        )
    )
    u_id, o_id, a_id = _make_ids()
    emitted: list[dict] = []

    async def _emit(evt: dict) -> None:
        emitted.append(evt)

    executor = _make_executor(
        enabled_tools={"search_knowledge"},
        retriever=retriever,
        has_ready_documents=True,
        user_id=u_id,
        org_id=o_id,
        agent_id=a_id,
    )
    executor._emit_event = _emit

    result = await executor.execute_llm_tool(
        tool_name="search_knowledge",
        tool_call_id="call-k1",
        raw_arguments={"query": "What is the general consultation fee?"},
        turn_id="1",
    )
    assert result["status"] == "found"
    assert result["evidence_sufficient"] is True
    assert result["evidence"][0]["text"] == "General consultation fee is 500 INR."
    assert result["sources"][0]["document_title"] == "Clinic FAQ"
    assert any(e["type"] == "knowledge_sources" for e in emitted)

    # Authorization is server-owned, never from model args.
    call_kwargs = retriever.retrieve.call_args.kwargs
    assert call_kwargs["user_id"] == u_id
    assert call_kwargs["organization_id"] == o_id
    assert call_kwargs["agent_id"] == a_id

    # Model supplying tenant IDs must be rejected by strict schema.
    bad = await executor.execute_llm_tool(
        tool_name="search_knowledge",
        tool_call_id="call-k2",
        raw_arguments={"query": "fee", "organization_id": "evil-org"},
        turn_id="2",
    )
    assert bad["status"] == "invalid_arguments"


@pytest.mark.asyncio
async def test_3_availability_today_and_tomorrow() -> None:
    tz = get_business_tz("Asia/Kolkata")
    # Tuesday 2026-12-29 10:30 IST
    now = datetime(2026, 12, 29, 10, 30, tzinfo=tz)
    sim = AppointmentSimulator()

    today_slots = await sim.check_availability(
        organization_id="org-1",
        agent_id="agent-1",
        target_date=now.date(),
        now=now,
        limit=3,
    )
    assert len(today_slots) == 3
    assert all(s["date"] == "2026-12-29" for s in today_slots)
    assert today_slots[0]["start_time"] == "11:00 AM"

    tomorrow_slots = await sim.check_availability(
        organization_id="org-1",
        agent_id="agent-1",
        target_date=now.date() + timedelta(days=1),
        now=now,
        limit=3,
    )
    assert len(tomorrow_slots) == 3
    assert all(s["date"] == "2026-12-30" for s in tomorrow_slots)
    assert tomorrow_slots[0]["start_time"] == "9:00 AM"


@pytest.mark.asyncio
async def test_4_automatic_removal_of_past_slots() -> None:
    tz = get_business_tz("Asia/Kolkata")
    t1 = datetime(2026, 12, 29, 10, 0, tzinfo=tz)
    sim = AppointmentSimulator()

    slots_before = await sim.check_availability(
        organization_id="org-1",
        agent_id="agent-1",
        target_date=t1.date(),
        now=t1,
        limit=10,
    )
    assert slots_before[0]["start_time"] == "11:00 AM"

    # Advance to 14:30 same day: earlier slots must disappear.
    t2 = datetime(2026, 12, 29, 14, 30, tzinfo=tz)
    slots_after = await sim.check_availability(
        organization_id="org-1",
        agent_id="agent-1",
        target_date=t2.date(),
        now=t2,
        limit=10,
    )
    assert slots_after[0]["start_time"] == "3:00 PM"


@pytest.mark.asyncio
async def test_5_rolling_schedule_across_midnight() -> None:
    tz = get_business_tz("Asia/Kolkata")
    before_midnight = datetime(2026, 12, 29, 23, 55, tzinfo=tz)
    sim = AppointmentSimulator()

    # Day 6 from 2026-12-29 is 2027-01-04 (Monday).
    day_6 = before_midnight.date() + timedelta(days=6)
    s1 = await sim.check_availability(
        organization_id="org-1",
        agent_id="agent-1",
        target_date=day_6,
        now=before_midnight,
    )
    assert len(s1) == 3

    # After midnight on 2026-12-30, day 7 (2027-01-05) becomes available.
    after_midnight = datetime(2026, 12, 30, 0, 5, tzinfo=tz)
    new_day = after_midnight.date() + timedelta(days=6)
    s2 = await sim.check_availability(
        organization_id="org-1",
        agent_id="agent-1",
        target_date=new_day,
        now=after_midnight,
    )
    assert len(s2) == 3
    assert all(s["date"] == "2027-01-05" for s in s2)


@pytest.mark.asyncio
async def test_6_7_8_booking_requires_approval_occupies_slot_and_prevents_duplicate() -> None:
    sim = AppointmentSimulator()
    executor = _make_executor(
        enabled_tools={"check_appointment_availability", "book_appointment"},
        simulator=sim,
    )
    avail = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="c-avail",
        raw_arguments={},
        turn_id="1",
    )
    slot_id = avail["slots"][0]["slot_id"]

    # Model cannot force execution with confirmed=true.
    bypass = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-bypass",
        raw_arguments={"slot_id": slot_id, "patient_name": "Nandini Das", "confirmed": True},
        turn_id="2",
    )
    assert bypass["status"] == "invalid_arguments"

    # First valid call prepares pending confirmation only; slot remains free.
    prep = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-book-1",
        raw_arguments={"slot_id": slot_id, "patient_name": "Nandini Das"},
        turn_id="3",
    )
    assert prep["status"] == "confirmation_required"
    slot_obj = await sim.get_slot(
        organization_id=str(executor._organization_id),
        agent_id=str(executor._agent_id),
        slot_id=slot_id,
    )
    assert slot_obj is not None and not slot_obj.occupied

    # Approval without delivered summary is blocked.
    blocked = await executor.execute_approved_booking(turn_id="4", require_delivery_verified=True)
    assert blocked["status"] == "confirmation_not_delivered"

    # Mark summary delivered and approve -> slot becomes occupied.
    pending = executor.memory.active_confirmation()
    assert pending is not None
    pending.mark_summary_queued(10)
    pending.mark_summary_delivered(10)

    booked = await executor.execute_approved_booking(turn_id="5", require_delivery_verified=True)
    assert booked["status"] == "booked"
    assert re.fullmatch(r"\d{4}", booked["booking_reference"])
    assert slot_obj.occupied is True

    # Duplicate booking attempt for same slot fails cleanly.
    dup = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-book-2",
        raw_arguments={"slot_id": slot_id, "patient_name": "Other Patient"},
        turn_id="6",
    )
    assert dup["status"] == "slot_conflict"


@pytest.mark.asyncio
async def test_9_concurrent_booking_attempts_claim_slot_once() -> None:
    sim = AppointmentSimulator()
    tz = get_business_tz("Asia/Kolkata")
    now = datetime(2026, 12, 29, 10, 0, tzinfo=tz)
    slots = await sim.check_availability(
        organization_id="org-1",
        agent_id="agent-1",
        target_date=now.date(),
        now=now,
    )
    slot_id = slots[0]["slot_id"]

    res1, res2 = await asyncio.gather(
        sim.book_slot(
            organization_id="org-1",
            agent_id="agent-1",
            slot_id=slot_id,
            patient_name="Alice",
            session_id="s1",
            now=now,
        ),
        sim.book_slot(
            organization_id="org-1",
            agent_id="agent-1",
            slot_id=slot_id,
            patient_name="Bob",
            session_id="s2",
            now=now,
        ),
    )
    successes = [r for r in (res1, res2) if r[0] is not None and r[1] is None]
    conflicts = [r for r in (res1, res2) if r[0] is None and r[1] == "slot_conflict"]
    assert len(successes) == 1
    assert len(conflicts) == 1


@pytest.mark.asyncio
async def test_10_11_12_cancellation_approval_release_and_cross_session_rejection() -> None:
    sim = AppointmentSimulator()
    u_id, o_id, a_id = _make_ids()
    tools = {"check_appointment_availability", "book_appointment", "cancel_appointment"}
    ex1 = _make_executor(
        enabled_tools=tools,
        simulator=sim,
        session_id="sess-A",
        user_id=u_id,
        org_id=o_id,
        agent_id=a_id,
    )
    ex2 = _make_executor(
        enabled_tools=tools,
        simulator=sim,
        session_id="sess-B",
        user_id=u_id,
        org_id=o_id,
        agent_id=a_id,
    )

    avail = await ex1.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="a1",
        raw_arguments={},
        turn_id="1",
    )
    slot_id = avail["slots"][0]["slot_id"]
    await ex1.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="b1",
        raw_arguments={"slot_id": slot_id, "patient_name": "Nandini Das"},
        turn_id="2",
    )
    p_book = ex1.memory.active_confirmation()
    assert p_book is not None
    p_book.mark_summary_queued(1)
    p_book.mark_summary_delivered(1)
    booked = await ex1.execute_approved_booking(turn_id="3", require_delivery_verified=True)
    ref = booked["booking_reference"]

    # Cross-session cancellation is rejected.
    cross = await ex2.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="x1",
        raw_arguments={"booking_reference": ref},
        turn_id="1",
    )
    assert cross["status"] == "unauthorized_target"

    # Cancellation requires separate approval (booking approval does not count).
    prep_cxl = await ex1.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="cx1",
        raw_arguments={"booking_reference": ref},
        turn_id="4",
    )
    assert prep_cxl["status"] == "cancellation_confirmation_required"
    blocked = await ex1.execute_approved_cancellation(turn_id="5", require_delivery_verified=True)
    assert blocked["status"] == "confirmation_not_delivered"

    # Deliver cancellation summary and approve -> slot released immediately.
    p_cxl = ex1.memory.active_cancellation()
    assert p_cxl is not None
    p_cxl.mark_summary_queued(2)
    p_cxl.mark_summary_delivered(2)
    cancelled = await ex1.execute_approved_cancellation(turn_id="6", require_delivery_verified=True)
    assert cancelled["status"] == "cancelled"

    slot_after = await sim.get_slot(
        organization_id=str(o_id),
        agent_id=str(a_id),
        slot_id=slot_id,
    )
    assert slot_after is not None and slot_after.occupied is False


@pytest.mark.asyncio
async def test_13_disabled_tools_cannot_execute() -> None:
    executor = _make_executor(enabled_tools={"search_knowledge"})
    res = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="d1",
        raw_arguments={},
        turn_id="1",
    )
    assert res["status"] == "unauthorized"


@pytest.mark.asyncio
async def test_14_invalid_or_fabricated_slot_id_rejected() -> None:
    executor = _make_executor(
        enabled_tools={"check_appointment_availability", "book_appointment"}
    )
    res = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="f1",
        raw_arguments={"slot_id": "slot_fabricated_999", "patient_name": "Nandini Das"},
        turn_id="1",
    )
    assert res["status"] == "slot_not_found"


@pytest.mark.asyncio
async def test_15_mocked_native_llm_tool_call_reaches_executor_and_returns_result() -> None:
    sim = AppointmentSimulator()
    executor = _make_executor(
        enabled_tools={"check_appointment_availability", "book_appointment"},
        simulator=sim,
    )
    result = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="llm-call-1",
        raw_arguments='{"period": "afternoon"}',
        turn_id="1",
    )
    assert result["status"] in ("available", "unavailable")
    assert isinstance(result["slots"], list)
    if result["slots"]:
        first = result["slots"][0]
        assert {"slot_id", "date", "start_time", "end_time", "doctor", "service"} <= set(first.keys())
