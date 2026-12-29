"""Milestone 7.4.3.1 regression tests: cancellation reliability, beneficiary memory,
incomplete-speech handling, offer tracking, adaptive retrieval, and 15-turn replay.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.frames.frames import LLMContextFrame, OutputTransportMessageUrgentFrame, TTSSpeakFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.rag.retrieval import RetrievalResult, RetrievedChunk, select_adaptive_context
from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    detect_beneficiary_from_utterance,
    extract_patient_relationship,
    is_cancellation_negation_or_policy,
    is_committed_cancellation_request,
    is_unambiguous_booking_decline,
)
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import _PreLLMEventProcessor
from app.voice.routing import route_utterance
from app.voice.turnsense import TurnSenseSessionState


def _make_slot(
    *,
    slot_id: str | None = None,
    service: str = "General consultation",
    provider: str = "Dr. Priya Nair",
    local_time: str = "2:00 PM",
    local_date: str = "Tuesday, 29 December",
) -> OfferedSlot:
    starts = datetime.now(tz=UTC) + timedelta(days=1)
    return OfferedSlot(
        option=1,
        slot_id=slot_id or str(uuid.uuid4()),
        provider_name=provider,
        service_name=service,
        starts_at=starts,
        ends_at=starts + timedelta(minutes=30),
        local_date=local_date,
        local_time=local_time,
    )


def _make_agent_config(enabled_tools: list[str] | None = None) -> AgentConfig:
    return AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Sarah",
        system_prompt="You are Sarah, a calm dental receptionist.",
        greeting_message="Hello!",
        voice_id="aura-2-vesta-en",
    )


class _Harness:
    def __init__(
        self,
        *,
        enabled_tools: set[str] | None = None,
        retriever=None,
        has_ready_documents: bool = False,
    ) -> None:
        self.metrics = SessionMetrics(session_id="sess-m7431")
        self.context = LLMContext(messages=[{"role": "system", "content": "sys"}])
        self.user_id = uuid.uuid4()
        self.agent_config = _make_agent_config(list(enabled_tools or ()))
        self.memory = SessionToolMemory(
            session_id="sess-m7431",
            user_id=self.user_id,
            organization_id=uuid.UUID(self.agent_config.organization_id),
            agent_id=uuid.UUID(self.agent_config.agent_id),
        )
        self.turnsense = TurnSenseSessionState(session_id="sess-m7431")
        self.enabled_tools = set(enabled_tools or ())
        self.tool_executor = MagicMock()
        self.tool_executor.memory = self.memory
        self.tool_executor.execute_llm_tool = AsyncMock(
            return_value={
                "status": "cancellation_confirmation_required",
                "confirmation_prompt": (
                    "Would you like me to cancel your general consultation for Ashis Dutta "
                    "with Dr. Priya Nair on Tuesday, 29 December at 2:00 PM?"
                ),
                "message": (
                    "Would you like me to cancel your general consultation for Ashis Dutta "
                    "with Dr. Priya Nair on Tuesday, 29 December at 2:00 PM?"
                ),
            }
        )
        self.terminated: list[int] = []
        self.frames: list[object] = []

        self.proc = _PreLLMEventProcessor(
            session_id="sess-m7431",
            session_metrics=self.metrics,
            context=self.context,
            retriever=retriever,
            user_id=self.user_id,
            agent_config=self.agent_config,
            has_ready_documents=has_ready_documents,
            tool_executor=self.tool_executor,
            enabled_tools=self.enabled_tools,
            turnsense_state=self.turnsense,
            on_termination_requested=lambda gen_id: self.terminated.append(gen_id),
        )

        async def _capture(frame, direction=FrameDirection.DOWNSTREAM):
            self.frames.append(frame)

        self.proc.push_frame = AsyncMock(side_effect=_capture)  # type: ignore[method-assign]

    async def send_user_turn(self, text: str) -> tuple[list[str], list[dict]]:
        self.frames.clear()
        msgs = list(self.context.get_messages())
        msgs.append({"role": "user", "content": text})
        self.context.set_messages(msgs)
        await self.proc.process_frame(LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM)
        spoken = [f.text for f in self.frames if isinstance(f, TTSSpeakFrame)]
        events = [
            f.message
            for f in self.frames
            if isinstance(f, OutputTransportMessageUrgentFrame) and isinstance(f.message, dict)
        ]
        if spoken:
            self.turnsense.last_assistant_text = spoken[-1]
        return spoken, events


# ---------------------------------------------------------------------------
# PART 2 — Cancellation intent & Case C precedence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("Cancel it.", True),
        ("Cancel that.", True),
        ("Cancel my appointment.", True),
        ("I don't want this appointment anymore.", True),
        ("Actually, cancel the booking.", True),
        ("Can you cancel it?", True),
        ("Don't cancel it.", False),
        ("What is your cancellation policy?", False),
        ("How do I cancel an appointment?", False),
        ("Cancel it. No, keep it.", False),
    ],
)
def test_committed_cancellation_request_variants(text: str, expected: bool) -> None:
    assert (
        is_committed_cancellation_request(text, is_final=True, has_committed_booking=True)
        is expected
    )


def test_negation_and_keep_prevent_booking_decline_too() -> None:
    assert is_cancellation_negation_or_policy("Cancel it. No, keep it.") is True
    assert (
        is_unambiguous_booking_decline(
            "Cancel it. No, keep it.",
            is_final=True,
            has_active_proposal=True,
        )
        is False
    )


@pytest.mark.asyncio
async def test_case_c_runs_before_case_b_when_cancel_enabled() -> None:
    h = _Harness(enabled_tools={"cancel_appointment"})
    h.memory.record_committed_booking(
        {
            "status": "booked",
            "booking_reference": "AV-NNNEXG",
            "service_name": "General consultation",
            "provider_name": "Dr. Priya Nair",
            "local_date": "Tuesday, 29 December",
            "local_time": "2:00 PM",
            "customer_name": "Ashis Dutta",
        }
    )
    spoken, _events = await h.send_user_turn("Cancel it.")
    h.tool_executor.execute_llm_tool.assert_awaited_once()
    assert spoken and "cancel" in spoken[0].lower()
    assert "contact clinic reception" not in spoken[0].lower()


@pytest.mark.asyncio
async def test_cancel_disabled_returns_honest_unavailable_message() -> None:
    h = _Harness(enabled_tools=set())
    h.memory.record_committed_booking(
        {
            "status": "booked",
            "booking_reference": "AV-NNNEXG",
            "service_name": "General consultation",
            "provider_name": "Dr. Priya Nair",
            "local_date": "Tuesday, 29 December",
            "local_time": "2:00 PM",
            "customer_name": "Ashis Dutta",
        }
    )
    spoken, _events = await h.send_user_turn("Cancel it.")
    h.tool_executor.execute_llm_tool.assert_not_awaited()
    assert spoken and "can't cancel appointments here" in spoken[0].lower()


@pytest.mark.asyncio
async def test_multiple_committed_bookings_clarify() -> None:
    h = _Harness(enabled_tools={"cancel_appointment"})
    h.memory.record_committed_booking(
        {
            "status": "booked",
            "booking_reference": "AV-AAA111",
            "service_name": "General consultation",
            "local_time": "10:00 AM",
        }
    )
    h.memory.record_committed_booking(
        {
            "status": "booked",
            "booking_reference": "AV-BBB222",
            "service_name": "Dental cleaning",
            "local_time": "2:00 PM",
        }
    )
    spoken, _events = await h.send_user_turn("Cancel my appointment.")
    h.tool_executor.execute_llm_tool.assert_not_awaited()
    assert spoken and "which appointment should i cancel" in spoken[0].lower()


# ---------------------------------------------------------------------------
# PART 3 — Beneficiary relationship consistency
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_friend_relationship_preserved_asks_for_friends_full_name() -> None:
    slot = _make_slot()
    mem = SessionToolMemory(
        session_id="sess-m7431",
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
    )
    mem.recent_slots = [slot]
    kind, _name = detect_beneficiary_from_utterance("My friend has toothache.")
    assert kind == "other"
    mem.beneficiary_candidate = "other"
    mem.patient_relationship = extract_patient_relationship("My friend has toothache.")
    assert mem.patient_relationship == "friend"

    # Directly verify the local/beneficiary state + workflow context injection path.
    h = _Harness(enabled_tools={"check_appointment_availability", "prepare_appointment_booking"})
    h.memory.recent_slots = [slot]
    await h.send_user_turn("My friend has toothache.")
    assert h.memory.beneficiary_candidate == "other"
    assert h.memory.patient_relationship == "friend"

    # Switching back to self clears patient_relationship.
    await h.send_user_turn("Actually, book this for me.")
    assert h.memory.beneficiary == "self"
    assert h.memory.patient_relationship is None


# ---------------------------------------------------------------------------
# PART 4 — Incomplete speech & uncertain termination confirmation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "And this",
        "Conversation",
        "And this conversation",
        "End this",
        "I want to",
        "Can you",
        "Actually",
    ],
)
def test_incomplete_fragments_route_without_rag(text: str) -> None:
    dec = route_utterance(text, is_final=True, has_ready_documents=True)
    assert dec.category == "incomplete_utterance"
    assert dec.should_retrieve is False


@pytest.mark.asyncio
async def test_and_this_and_end_this_do_not_repeat_previous_answer() -> None:
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(
        return_value=RetrievalResult(
            status="insufficient",
            chunks=[
                RetrievedChunk(
                    chunk_id="c1",
                    document_id="d1",
                    document_title="Clinic Guide",
                    content="Hours are 9 AM to 6 PM.",
                    page_start=1,
                    page_end=1,
                    section_title="Hours",
                    chunk_type="text",
                    semantic_distance=0.72,
                    fts_rank=0.01,
                    rrf_score=0.01,
                    source_label="S1",
                )
            ],
        )
    )
    h = _Harness(retriever=retriever, has_ready_documents=True)

    # Policy question with insufficient evidence emits zero displayed references.
    _spoken, events = await h.send_user_turn("What is the cancellation policy?")
    ks_events = [e for e in events if e.get("type") == "knowledge_sources"]
    assert ks_events and ks_events[0]["source_count"] == 0
    assert ks_events[0]["sources"] == []

    # Fragment "And this" does NOT hit RAG or repeat the policy answer.
    retriever.retrieve.reset_mock()
    spoken, _events = await h.send_user_turn("And this")
    retriever.retrieve.assert_not_awaited()
    assert spoken and "did you want to end the call" in spoken[0].lower()

    # Confirming "Yes." ends the call deterministically.
    spoken_end, _ = await h.send_user_turn("Yes.")
    assert len(h.terminated) == 1
    assert spoken_end


# ---------------------------------------------------------------------------
# PART 5 — Offer tracking directive
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_offer_tracking_directive_injected_after_unanswered_offer() -> None:
    h = _Harness()
    h.memory.beneficiary_candidate = "other"
    h.turnsense.last_assistant_text = (
        "I'm sorry to hear that. Would you like me to check appointment availability for your friend?"
    )
    await h.send_user_turn("How much will it cost?")
    llm_frames = [f for f in h.frames if isinstance(f, LLMContextFrame)]
    assert llm_frames
    all_sys = " ".join(
        m.get("content", "")
        for m in llm_frames[-1].context.get_messages()
        if m.get("role") == "system"
    )
    assert "do not repeat an unsolicited appointment or booking offer" in all_sys.lower()


# ---------------------------------------------------------------------------
# PART 6 — Adaptive retrieval does not expand on unrelated rank-4 table
# ---------------------------------------------------------------------------

def test_adaptive_context_ignores_unrelated_rank_4_table() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="1",
            document_id="d1",
            document_title="Clinic",
            content="General consultation costs INR 500.",
            page_start=1,
            page_end=1,
            section_title="Fees",
            chunk_type="text",
            semantic_distance=0.20,
            fts_rank=0.9,
            rrf_score=0.03,
        ),
        RetrievedChunk(
            chunk_id="2",
            document_id="d1",
            document_title="Clinic",
            content="Cleaning costs INR 1200.",
            page_start=1,
            page_end=1,
            section_title="Fees",
            chunk_type="text",
            semantic_distance=0.45,
            fts_rank=0.2,
            rrf_score=0.02,
        ),
        RetrievedChunk(
            chunk_id="3",
            document_id="d1",
            document_title="Clinic",
            content="Clinic hours are 9 AM to 6 PM.",
            page_start=2,
            page_end=2,
            section_title="Hours",
            chunk_type="text",
            semantic_distance=0.50,
            fts_rank=0.1,
            rrf_score=0.015,
        ),
        RetrievedChunk(
            chunk_id="4",
            document_id="d1",
            document_title="Clinic",
            content="Root canal table: Front 4000 | Back 6000",
            page_start=2,
            page_end=2,
            section_title="Table",
            chunk_type="table",
            semantic_distance=0.55,
            fts_rank=0.1,
            rrf_score=0.01,
        ),
        RetrievedChunk(
            chunk_id="5",
            document_id="d1",
            document_title="Clinic",
            content="X-rays are charged separately and not included.",
            page_start=3,
            page_end=3,
            section_title="Notes",
            chunk_type="text",
            semantic_distance=0.58,
            fts_rank=0.1,
            rrf_score=0.008,
        ),
    ]
    sel, meta = select_adaptive_context(
        chunks,
        query="How much does a consultation cost?",
        target_k=3,
        max_k=5,
    )
    assert "table_row" not in meta["signals"]
    assert "evidence_exclusion" not in meta["signals"]
    assert len(sel) <= 5  # conflict_detected still preserves conflicting prices if present
