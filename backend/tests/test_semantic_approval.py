"""Focused tests for semantic transaction approval with backend consent authority."""

from __future__ import annotations

import re
import uuid
from types import SimpleNamespace

import pytest

from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import (
    SessionToolMemory,
    format_session_state_note,
    is_explicit_approval,
    is_explicit_decline,
)
from app.tools.execution import ToolExecutor
from app.tools.registry import TOOL_REGISTRY, build_pipecat_tools_schema
from app.tools.spoken import render_spoken_tool_result
from app.voice.llm_provider import LLMTarget, ResilientLLMService


def _make_env(
    *,
    session_id: str = "sess-sem-1",
    sim: AppointmentSimulator | None = None,
) -> tuple[ToolExecutor, SessionToolMemory, AppointmentSimulator]:
    u_id, o_id, a_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    simulator = sim or AppointmentSimulator()
    mem = SessionToolMemory(
        session_id=session_id,
        user_id=str(u_id),
        organization_id=str(o_id),
        agent_id=str(a_id),
    )
    executor = ToolExecutor(
        db=None,
        user_id=u_id,
        organization_id=o_id,
        agent_id=a_id,
        enabled_tools={
            "search_knowledge",
            "check_appointment_availability",
            "book_appointment",
            "cancel_appointment",
        },
        memory=mem,
        appointment_simulator=simulator,
        timezone_name="Asia/Kolkata",
    )
    return executor, mem, simulator


async def _prepare_verified_booking(executor: ToolExecutor, mem: SessionToolMemory) -> tuple[str, str]:
    avail = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="c-avail",
        raw_arguments={},
        turn_id="1",
    )
    slot_id = avail["slots"][0]["slot_id"]
    prep = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-prep",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak"},
        turn_id="6",
    )
    assert prep["status"] == "confirmation_required"
    pending = mem.active_confirmation()
    assert pending is not None
    pending.mark_summary_queued(100, turn_id="6")
    pending.mark_summary_delivered(100)
    return slot_id, pending.confirmation_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "utterance",
    ["Confirm it.", "Please proceed.", "Book that one.", "Yes, go ahead."],
)
async def test_natural_approval_executes_with_backend_verification(utterance: str) -> None:
    executor, mem, _ = _make_env()
    slot_id, _ = await _prepare_verified_booking(executor, mem)

    res = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id=f"c-app-{utterance[:4]}",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "decision": "approve"},
        turn_id="7",
        source_user_transcript=utterance,
        source_user_turn_id="7",
    )
    assert res["status"] == "booked"
    assert re.fullmatch(r"\d{4}", res["booking_reference"])
    assert len(mem.session_bookings) == 1


def test_repeated_affirmations_general_normalization() -> None:
    assert is_explicit_approval("Yes. Yes.") is True
    assert is_explicit_approval("yes, yes!") is True
    assert is_explicit_approval("ok ok") is True
    # Non-approvals must remain False.
    assert is_explicit_approval("Yes, but change the date.") is False
    assert is_explicit_approval("No, keep it.") is False
    assert is_explicit_approval("I am not sure.") is False
    assert is_explicit_approval("Did you book it?") is False
    assert is_explicit_approval("Yes, Google.") is False
    # Repeated decline stays decline, never approval.
    assert is_explicit_decline("No. No.") is True
    assert is_explicit_approval("No. No.") is False


@pytest.mark.asyncio
async def test_status_question_returns_pending_status_without_execution() -> None:
    executor, mem, _ = _make_env()
    slot_id, cfm_id = await _prepare_verified_booking(executor, mem)

    note = format_session_state_note(mem)
    assert "NOT yet booked" in note
    assert f"confirmation_id={cfm_id}" in note
    assert "summary_verified=true" in note

    res = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-status-q",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "decision": "approve"},
        turn_id="7",
        source_user_transcript="Has the booking been completed?",
        source_user_turn_id="7",
    )
    assert res["status"] == "awaiting_confirmation"
    assert "not been booked yet" in res["message"].lower()
    assert len(mem.session_bookings) == 0


@pytest.mark.asyncio
async def test_material_correction_invalidates_old_proposal_without_executing() -> None:
    executor, mem, _ = _make_env()
    slot_id, old_cfm_id = await _prepare_verified_booking(executor, mem)

    # Same slot, different patient name while passing decision="approve".
    res = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-corr",
        raw_arguments={"slot_id": slot_id, "patient_name": "Riya Sen", "decision": "approve"},
        turn_id="7",
        source_user_transcript="Yes, but change the name to Riya Sen.",
        source_user_turn_id="7",
    )
    assert res["status"] == "confirmation_required"
    assert res["reused"] is False
    assert res["confirmation"]["confirmation_id"] != old_cfm_id
    assert res["confirmation"]["proposal_revision"] == 2
    assert len(mem.session_bookings) == 0


@pytest.mark.asyncio
async def test_unsafe_consent_evidence_never_executes() -> None:
    executor, mem, _ = _make_env()
    slot_id, _ = await _prepare_verified_booking(executor, mem)

    # 1. confirmed=true is still strictly rejected by Pydantic extra="forbid".
    bypass = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-bypass",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "confirmed": True},
        turn_id="7",
        source_user_transcript="Confirm it.",
        source_user_turn_id="7",
    )
    assert bypass["status"] == "invalid_arguments"

    # 2. Missing transcript / turn identity rejected.
    no_tx = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-notx",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "decision": "approve"},
        turn_id="7",
        source_user_transcript="",
        source_user_turn_id="7",
    )
    assert no_tx["status"] == "consent_unverified"

    # 3. Same turn as summary (not after playback) rejected.
    same_turn = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-same",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "decision": "approve"},
        turn_id="6",
        source_user_transcript="Confirm it.",
        source_user_turn_id="6",
    )
    assert same_turn["status"] == "consent_unverified"

    # 4. Contradictory explicit decline vetoed even if LLM asks to approve.
    veto = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-veto",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "decision": "approve"},
        turn_id="7",
        source_user_transcript="No, keep it.",
        source_user_turn_id="7",
    )
    assert veto["status"] == "consent_unverified"
    assert len(mem.session_bookings) == 0


@pytest.mark.asyncio
async def test_reused_verified_proposal_does_not_repeat_full_summary() -> None:
    executor, mem, _ = _make_env()
    slot_id, cfm_id = await _prepare_verified_booking(executor, mem)

    reused = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-reuse",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak"},
        turn_id="8",
        source_user_transcript="Hello?",
        source_user_turn_id="8",
    )
    assert reused["status"] == "confirmation_required"
    assert reused["reused"] is True
    assert reused["already_delivered"] is True
    assert reused["confirmation"]["confirmation_id"] == cfm_id
    spoken = render_spoken_tool_result("book_appointment", reused)
    assert spoken is not None
    assert "still awaiting your confirmation" in spoken.lower()
    assert not spoken.startswith("Shall I book")
    # Delivery verification must remain intact.
    pending = mem.active_confirmation()
    assert pending is not None and pending.is_delivery_verified() is True


@pytest.mark.asyncio
async def test_interrupted_summary_replays_instead_of_executing() -> None:
    executor, mem, _ = _make_env()
    slot_id, _ = await _prepare_verified_booking(executor, mem)
    pending = mem.active_confirmation()
    assert pending is not None
    pending.mark_summary_interrupted(100)

    res = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-int",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "decision": "approve"},
        turn_id="7",
        source_user_transcript="Confirm it.",
        source_user_turn_id="7",
    )
    assert res["status"] == "confirmation_required"
    assert res["replayed"] is True
    spoken = render_spoken_tool_result("book_appointment", res)
    assert spoken is not None and spoken.startswith("Shall I book")
    assert len(mem.session_bookings) == 0


@pytest.mark.asyncio
async def test_separate_cancellation_authorization_and_duplicate_prevention() -> None:
    executor, mem, _ = _make_env()
    slot_id, _ = await _prepare_verified_booking(executor, mem)

    booked = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-b-ok",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "decision": "approve"},
        turn_id="7",
        source_user_transcript="Confirm it.",
        source_user_turn_id="7",
    )
    assert booked["status"] == "booked"
    ref = booked["booking_reference"]

    # Duplicate approval on already consumed booking cannot re-execute.
    dup = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c-b-dup",
        raw_arguments={"slot_id": slot_id, "patient_name": "Mustak", "decision": "approve"},
        turn_id="8",
        source_user_transcript="Confirm it.",
        source_user_turn_id="8",
    )
    assert dup["status"] == "no_pending_confirmation"

    # Cancellation requires its own proposal and verified playback.
    c_prep = await executor.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="c-cxl-prep",
        raw_arguments={"booking_reference": ref},
        turn_id="9",
    )
    assert c_prep["status"] == "cancellation_confirmation_required"
    p_cxl = mem.active_cancellation()
    assert p_cxl is not None
    p_cxl.mark_summary_queued(200, turn_id="9")
    p_cxl.mark_summary_delivered(200)

    # Mismatched reference cannot execute.
    mismatch = await executor.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="c-cxl-mis",
        raw_arguments={"booking_reference": "AV-WRONG1", "decision": "approve"},
        turn_id="10",
        source_user_transcript="Yes, cancel it.",
        source_user_turn_id="10",
    )
    assert mismatch["status"] == "consent_unverified"

    c_ok = await executor.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="c-cxl-ok",
        raw_arguments={"booking_reference": ref, "decision": "approve"},
        turn_id="11",
        source_user_transcript="Yes, cancel it.",
        source_user_turn_id="11",
    )
    assert c_ok["status"] == "cancelled"
    assert mem.session_bookings[ref].status == "cancelled"


@pytest.mark.asyncio
async def test_gemini_and_groq_receive_complete_tool_schemas_including_search_knowledge() -> None:
    dental_tools = {
        name for name, spec in TOOL_REGISTRY.items() if spec.domain == "dental" and spec.llm_callable
    }
    assert len(dental_tools) == 4
    tools_schema = build_pipecat_tools_schema(dental_tools)

    from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
    from pipecat.processors.aggregators.llm_context import LLMContext

    context = LLMContext(
        messages=[
            {"role": "system", "content": "Use search_knowledge for clinic facts."},
            {"role": "user", "content": "How much is a consultation?"},
        ],
        tools=tools_schema,
    )
    adapter = OpenAILLMAdapter()
    inv = await adapter.get_llm_invocation_params(context, system_instruction=None, convert_developer_to_user=False)

    gemini_target = LLMTarget(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        api_key="test-gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        reasoning_effort="minimal",
    )
    groq_target = LLMTarget(
        provider="groq",
        model="openai/gpt-oss-20b",
        api_key="test-groq",
        base_url="https://api.groq.com/openai/v1",
        reasoning_effort="low",
    )
    from app.voice.metrics import SessionMetrics

    svc = ResilientLLMService(
        targets=[gemini_target, groq_target],
        session_id="sess-schema-test",
        session_metrics=SessionMetrics(session_id="sess-schema-test"),
        max_completion_tokens=160,
    )
    for target in (gemini_target, groq_target):
        params = svc._build_params(target, inv)
        tool_map = {t["function"]["name"]: t["function"] for t in params["tools"]}
        assert set(tool_map.keys()) == dental_tools
        assert "query" in tool_map["search_knowledge"]["parameters"]["properties"]
        assert tool_map["book_appointment"]["parameters"]["properties"]["decision"]["enum"] == [
            "propose",
            "approve",
            "decline",
        ]
        assert tool_map["cancel_appointment"]["parameters"]["properties"]["decision"]["enum"] == [
            "propose",
            "approve",
            "decline",
        ]
