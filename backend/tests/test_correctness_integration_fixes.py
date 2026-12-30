"""Focused integration tests for AeroVoiceAI LLM-driven correctness fixes."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pipecat.frames.frames import LLMContextFrame, TTSTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.rag.retrieval import RetrievedChunk, RetrievalResult
from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import (
    SessionToolMemory,
    format_session_state_note,
    is_explicit_approval,
    normalize_name_for_match,
)
from app.tools.execution import ToolExecutor
from app.tools.registry import TOOL_REGISTRY, build_pipecat_tools_schema
from app.tools.schemas import get_business_tz
from app.tools.spoken import format_booking_approval_prompt, format_booking_confirmed_message
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    _OutboundEventProcessor,
    _PostTTSEventProcessor,
    _PreLLMEventProcessor,
    _contains_unofficial_booking_approval,
    trim_conversation_context,
)
from app.voice.protocol import ALLOWED_SERVER_EVENTS
from app.voice.serializer import PCMWebSocketSerializer


def _make_setup(
    *,
    session_id: str = "sess-1",
    simulator: AppointmentSimulator | None = None,
    retriever: Any = None,
    has_ready_documents: bool = False,
) -> tuple[ToolExecutor, SessionToolMemory, AppointmentSimulator, list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    sim = simulator or AppointmentSimulator()
    mem = SessionToolMemory(
        session_id=session_id,
        user_id=str(user_id),
        organization_id=str(org_id),
        agent_id=str(agent_id),
    )
    events: list[dict[str, Any]] = []
    metric_logs: list[tuple[str, dict[str, Any]]] = []

    class _Metrics:
        def log_event(self, event: str, **kwargs: Any) -> None:
            metric_logs.append((event, kwargs))

        def record_tool_call(self, **_kwargs: Any) -> None:
            pass

    async def _emit(payload: dict[str, Any]) -> None:
        events.append(payload)

    executor = ToolExecutor(
        db=None,
        user_id=user_id,
        organization_id=org_id,
        agent_id=agent_id,
        enabled_tools={
            "search_knowledge",
            "check_appointment_availability",
            "book_appointment",
            "cancel_appointment",
        },
        memory=mem,
        metrics=_Metrics(),
        retriever=retriever,
        has_ready_documents=has_ready_documents,
        appointment_simulator=sim,
        emit_event=_emit,
    )
    return executor, mem, sim, events, metric_logs


def test_exactly_four_dental_tools_registered() -> None:
    dental = sorted(
        name for name, spec in TOOL_REGISTRY.items() if spec.domain == "dental" and spec.llm_callable
    )
    assert dental == [
        "book_appointment",
        "cancel_appointment",
        "check_appointment_availability",
        "search_knowledge",
    ]
    schema = build_pipecat_tools_schema(set(dental))
    assert schema is not None


@pytest.mark.asyncio
async def test_search_knowledge_success_metadata_and_serializer_allowlist() -> None:
    class _Retriever:
        async def retrieve(
            self,
            *,
            user_id: uuid.UUID,
            organization_id: uuid.UUID,
            agent_id: uuid.UUID,
            query: str,
        ) -> RetrievalResult:
            assert isinstance(user_id, uuid.UUID)
            assert isinstance(organization_id, uuid.UUID)
            assert isinstance(agent_id, uuid.UUID)
            assert query == "consultation price"
            chunk = RetrievedChunk(
                chunk_id="c1",
                document_id="doc-1",
                document_title="SmileCare-Dental.pdf",
                content="General consultation costs INR 500 and includes examination only.",
                page_start=2,
                page_end=2,
                section_title="Fees",
                chunk_type="text",
                source_label="S1",
                chunk_index=14,
            )
            return RetrievalResult(status="sufficient", chunks=[chunk], retrieval_total_ms=123.4)

    executor, _, _, events, logs = _make_setup(retriever=_Retriever(), has_ready_documents=True)
    result = await executor.execute_llm_tool(
        tool_name="search_knowledge",
        tool_call_id="call_k1",
        raw_arguments={"query": "consultation price"},
        turn_id="1",
        generation_id=1,
    )
    assert result["status"] == "found"
    assert result["evidence_sufficient"] is True
    ks_events = [e for e in events if e["type"] == "knowledge_sources"]
    assert len(ks_events) == 1
    ev = ks_events[0]
    assert ev["type"] in ALLOWED_SERVER_EVENTS
    assert ev["duration_ms"] == 123.4
    assert ev["sources"][0]["chunk_index"] == 14
    assert ev["sources"][0]["source_id"] == "S1"
    assert ev["sources"][0]["page_start"] == 2
    assert any(name == "retrieval_completed" and kw.get("selected_context_count") == 1 for name, kw in logs)


@pytest.mark.asyncio
async def test_search_knowledge_failure_preserves_unavailable_status() -> None:
    class _FailingRetriever:
        async def retrieve(self, **_kwargs: Any) -> RetrievalResult:
            raise RuntimeError("db down")

    executor, _, _, events, logs = _make_setup(retriever=_FailingRetriever(), has_ready_documents=True)
    result = await executor.execute_llm_tool(
        tool_name="search_knowledge",
        tool_call_id="call_kf",
        raw_arguments={"query": "root canal price"},
        turn_id="1",
        generation_id=1,
    )
    assert result["status"] == "failed"
    assert result["evidence_sufficient"] is False
    assert result["evidence_status"] == "unavailable"
    assert result["evidence"] == []
    assert any(e["type"] == "knowledge_sources" and e["evidence_status"] == "unavailable" for e in events)
    assert any(name == "retrieval_failed" for name, _ in logs)


@pytest.mark.asyncio
async def test_post_tts_suppresses_duplicate_assistant_context_append() -> None:
    metrics = SessionMetrics(session_id="sess-dup")
    proc = _PostTTSEventProcessor(session_id="sess-dup", session_metrics=metrics)
    pushed: list[Any] = []

    async def _cap(frame: Any, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    proc.push_frame = _cap  # type: ignore[method-assign]
    from pipecat.utils.text.base_text_aggregator import TextType
    frame = TTSTextFrame(text="Hello there.", text_type=TextType.SENTENCE)
    frame.append_to_context = True
    await proc.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert frame.append_to_context is False


def test_trim_conversation_context_no_orphan_tools() -> None:
    ctx = LLMContext(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "content": "{}"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a3"},
        ]
    )
    trim_conversation_context(ctx, max_history_messages=3)
    msgs = ctx.get_messages()
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] != "tool"


def test_name_normalization_and_approval_punctuation() -> None:
    assert normalize_name_for_match("A S H I S") == "ashis"
    assert normalize_name_for_match("A-S-H-I-S") == "ashis"
    assert normalize_name_for_match("Ashis") == "ashis"
    assert normalize_name_for_match("Así") == "asi"
    assert is_explicit_approval("Yes, go ahead.") is True
    assert is_explicit_approval("Yes, please.") is True
    assert is_explicit_approval("Book it.") is True
    assert is_explicit_approval("Wait, can I change the time?") is False


def test_spoken_formatters_never_emit_iso_dates() -> None:
    prompt = format_booking_approval_prompt(
        service="General consultation",
        doctor="Dr. Priya Nair",
        patient_name="Ashis",
        iso_date="2026-12-30",
        start_time="5:00 PM",
    )
    assert "2026-12-30" not in prompt
    assert "Wednesday, 30 December" in prompt
    assert "Doctor Priya Nair" in prompt
    assert "5 PM" in prompt
    assert "Ashis" in prompt
    confirmed = format_booking_confirmed_message(
        booking_reference="AV-ABC3D9",
        service="General consultation",
        doctor="Dr. Priya Nair",
        patient_name="Ashis",
        iso_date="2026-12-30",
        start_time="5:00 PM",
    )
    assert "2026-12-30" not in confirmed
    assert "AV-ABC3D9" in confirmed


@pytest.mark.asyncio
async def test_booking_reuse_invalidation_exact_once_cancellation_and_post_booking() -> None:
    sim = AppointmentSimulator()
    executor, mem, _, events, logs = _make_setup(session_id="sess-a", simulator=sim)

    # 1. Availability lookup emits allowlisted tool_completed with slots.
    av = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="call_av",
        raw_arguments={},
        turn_id="1",
        generation_id=1,
    )
    assert av["status"] == "available"
    slot_id = av["slots"][0]["slot_id"]
    assert any(e["type"] == "tool_completed" and e["tool_name"] == "check_appointment_availability" for e in events)
    assert any(name == "availability_check_completed" for name, _ in logs)

    # 2. Provider name rejected as patient name.
    bad_name = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="call_bad_doc",
        raw_arguments={"slot_id": slot_id, "patient_name": "Dr. Priya Nair"},
        turn_id="2",
        generation_id=2,
    )
    assert bad_name["status"] == "invalid_arguments"

    # 3. Initial proposal created (wrong spelling "Así").
    p1 = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="call_b1",
        raw_arguments={"slot_id": slot_id, "patient_name": "Así"},
        turn_id="3",
        generation_id=3,
    )
    assert p1["status"] == "confirmation_required"
    cfm1_id = p1["confirmation"]["confirmation_id"]
    rev1 = p1["confirmation"]["proposal_revision"]

    # 4. Corrected spelling "Ashis" invalidates previous proposal and creates a new one.
    p2 = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="call_b2",
        raw_arguments={"slot_id": slot_id, "patient_name": "Ashis"},
        turn_id="4",
        generation_id=4,
    )
    assert p2["status"] == "confirmation_required"
    cfm2_id = p2["confirmation"]["confirmation_id"]
    rev2 = p2["confirmation"]["proposal_revision"]
    assert cfm2_id != cfm1_id
    assert rev2 > rev1

    # 5. Repeated identical call REUSES the active proposal (same confirmation_id & revision).
    p3 = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="call_b3",
        raw_arguments={"slot_id": slot_id, "patient_name": "Ashis"},
        turn_id="5",
        generation_id=5,
    )
    assert p3["status"] == "confirmation_required"
    assert p3["reused"] is True
    assert p3["confirmation"]["confirmation_id"] == cfm2_id
    assert p3["confirmation"]["proposal_revision"] == rev2
    assert any(name == "booking_proposal_reused" for name, _ in logs)

    # 6. Mark summary delivered & execute once.
    pending = mem.active_confirmation()
    assert pending is not None
    pending.mark_summary_queued(5)
    assert pending.mark_summary_playback_verified(5, session_id="sess-a")[0] is True

    booked = await executor.execute_approved_booking(
        turn_id="6", generation_id=6, require_delivery_verified=True
    )
    assert booked["status"] == "booked"
    ref = booked["booking_reference"]
    assert ref in mem.session_bookings
    assert mem.session_bookings[ref].patient_name == "Ashis"
    assert mem.session_bookings[ref].status == "confirmed"
    assert any(e["type"] == "confirmation_resolved" and e["status"] == "booked" and e["generation_id"] == 6 for e in events)
    assert any(name == "booking_execution_completed" for name, _ in logs)

    # 7. Post-booking guard allows truthful confirmed status statement.
    assert _contains_unofficial_booking_approval("Your appointment is confirmed for 5 PM.", has_confirmed_booking=True) is False
    assert _contains_unofficial_booking_approval("Your appointment is confirmed for 5 PM.", has_confirmed_booking=False) is True

    # 8. Session state note exposes the committed booking across trimming.
    note = format_session_state_note(mem)
    assert ref in note
    assert "Ashis" in note
    assert "confirmed" in note

    # 9. Booked slot disappears from availability.
    av_after = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="call_av2",
        raw_arguments={},
        turn_id="7",
        generation_id=7,
    )
    assert slot_id not in [s["slot_id"] for s in av_after["slots"]]

    # 10. Cross-session cancellation is rejected.
    other_exec, _, _, _, _ = _make_setup(session_id="sess-b", simulator=sim)
    cross_cancel = await other_exec.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="call_cx",
        raw_arguments={"booking_reference": ref},
        turn_id="1",
        generation_id=1,
    )
    assert cross_cancel["status"] == "unauthorized_target"

    # 11. Cancellation requires separate approval; cancelling releases future slot and retains record.
    cp = await executor.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="call_c1",
        raw_arguments={"booking_reference": ref},
        turn_id="8",
        generation_id=8,
    )
    assert cp["status"] == "cancellation_confirmation_required"
    pc = mem.active_cancellation()
    assert pc is not None
    pc.mark_summary_queued(8)
    assert pc.mark_summary_playback_verified(8, session_id="sess-a")[0] is True

    cancelled = await executor.execute_approved_cancellation(
        turn_id="9", generation_id=9, require_delivery_verified=True
    )
    assert cancelled["status"] == "cancelled"
    assert mem.session_bookings[ref].status == "cancelled"  # retained, not deleted
    assert any(e["type"] == "confirmation_resolved" and e["status"] == "cancelled" and e["generation_id"] == 9 for e in events)

    # Released slot is available again.
    av_released = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="call_av3",
        raw_arguments={},
        turn_id="10",
        generation_id=10,
    )
    assert slot_id in [s["slot_id"] for s in av_released["slots"]]

    # 12. All emitted events are allowlisted by PCMWebSocketSerializer.
    for ev in events:
        assert ev["type"] in ALLOWED_SERVER_EVENTS, f"Dropped event type: {ev['type']}"
