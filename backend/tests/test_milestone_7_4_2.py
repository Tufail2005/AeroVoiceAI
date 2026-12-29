"""Milestone 7.4.2 regression suite: context-aware booking, routing, parallel RAG ack,
parallel hybrid retrieval, generation lifecycle, and response-length rules.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.frames.frames import LLMContextFrame, TTSSpeakFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.rag.embeddings import EmbeddingError
from app.rag.retrieval import (
    HybridRetriever,
    RetrievalResult,
    RetrievedChunk,
    expand_followup_query,
)
from app.tools.confirmation import OfferedSlot, SessionToolMemory
from app.tools.dental import (
    prepare_appointment_booking,
    resolve_local_prepare_booking,
)
from app.tools.execution import ToolExecutor
from app.tools.schemas import PrepareAppointmentBookingInput
from app.tools.spoken import render_spoken_tool_result
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    PLATFORM_VOICE_INSTRUCTIONS,
    _PreLLMEventProcessor,
    count_spoken_words,
    select_rag_acknowledgement,
)
from app.voice.routing import route_utterance

DENTAL_TOOLS = {"check_appointment_availability", "prepare_appointment_booking"}
PROP_TOOLS = {"search_properties", "get_property_details", "check_property_availability"}


def _make_three_slots() -> list[OfferedSlot]:
    return [
        OfferedSlot(
            1,
            str(uuid.uuid4()),
            "Dr. Priya Nair",
            "General Consultation",
            datetime(2026, 12, 29, 4, 30, tzinfo=UTC),
            datetime(2026, 12, 29, 5, 0, tzinfo=UTC),
            "Tuesday, 29 December",
            "10:00 AM",
        ),
        OfferedSlot(
            2,
            str(uuid.uuid4()),
            "Dr. Priya Nair",
            "Dental Cleaning",
            datetime(2026, 12, 29, 5, 30, tzinfo=UTC),
            datetime(2026, 12, 29, 6, 0, tzinfo=UTC),
            "Tuesday, 29 December",
            "11:00 AM",
        ),
        OfferedSlot(
            3,
            str(uuid.uuid4()),
            "Dr. Priya Nair",
            "General Consultation",
            datetime(2026, 12, 29, 8, 30, tzinfo=UTC),
            datetime(2026, 12, 29, 9, 0, tzinfo=UTC),
            "Tuesday, 29 December",
            "2:00 PM",
        ),
    ]


def _make_memory() -> SessionToolMemory:
    return SessionToolMemory(
        session_id="s-742",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
    )


# ---------------------------------------------------------------------------
# A. Interrupted availability presentation & inline ack protection
# ---------------------------------------------------------------------------
def test_interrupted_availability_and_inline_ack_do_not_overwrite_presented_slots():
    mem = _make_memory()
    slots = _make_three_slots()
    mem.set_recent_slots(slots)

    # Authoritative tool response sets all 3 options.
    mem.record_presented_slots_from_speech(
        "On Tuesday, 29 December, I have 1. 10:00 AM with Dr. Priya Nair for a general consultation, "
        "2. 11:00 AM with Dr. Priya Nair for a dental cleaning, "
        "3. 2:00 PM with Dr. Priya Nair for a general consultation.",
        complete=False,
        authoritative=True,
    )
    assert len(mem.presented_slots) == 3

    # Ordinary inline LLM acknowledgement mentioning only 11 AM MUST NOT overwrite presented_slots.
    mem.record_presented_slots_from_speech(
        "Great, so that's the 11 AM slot with Dr. Priya Nair for a dental cleaning "
        "on Tuesday, 29 December. Let me prepare the booking for you.",
        complete=True,
        authoritative=False,
    )
    assert len(mem.presented_slots) == 3
    assert [s.local_time for s in mem.presented_slots] == ["10:00 AM", "11:00 AM", "2:00 PM"]

    # Second option and explicit times resolve stably to the 11 AM slot.
    assert mem.resolve_slot_option(2).slot_id == slots[1].slot_id
    for phrase in (
        "I will go with second one.",
        "day 11 a.m.",
        "11 AM.",
        "Eleven.",
        "Eleven in the morning.",
        "Today at eleven.",
    ):
        resolved = mem.resolve_contextual_slot(phrase)
        assert resolved is not None, f"Failed to resolve {phrase!r}"
        assert resolved.slot_id == slots[1].slot_id

    assert mem.resolve_contextual_slot("Two PM.").slot_id == slots[2].slot_id
    assert mem.resolve_contextual_slot("The appointment with Dr. Priya.") is None  # ambiguous across 3 slots


def test_clarification_loop_breaks_after_repeated_attempts():
    mem = _make_memory()
    slots = _make_three_slots()
    mem.set_recent_slots(slots)
    mem.set_presented_slots(slots, complete=True, intended=True)

    args = PrepareAppointmentBookingInput(slot_option=5)
    _, r1 = resolve_local_prepare_booking(args, mem)
    _, r2 = resolve_local_prepare_booking(args, mem)
    _, r3 = resolve_local_prepare_booking(args, mem)

    assert r1["clarification_attempts"] == 1
    assert r2["clarification_attempts"] == 2
    assert r3["clarification_attempts"] == 3
    assert r1["message"] != r2["message"]
    assert r2["message"] != r3["message"]
    assert "check availability again" in r3["message"].lower()


# ---------------------------------------------------------------------------
# B. Single offered slot acceptance
# ---------------------------------------------------------------------------
def test_single_offered_slot_accepts_this_one_and_never_asks_which_one():
    mem = _make_memory()
    slot = _make_three_slots()[1]
    mem.set_recent_slots([slot])
    mem.set_presented_slots([slot], complete=True, intended=True)

    for phrase in ("this one", "Yeah, I prefer this one.", "Go with it.", "The previous one."):
        resolved = mem.resolve_contextual_slot(phrase)
        assert resolved is not None and resolved.slot_id == slot.slot_id

    chosen, err = resolve_local_prepare_booking(PrepareAppointmentBookingInput(slot_option=2), mem)
    assert chosen is None and err is not None
    assert "which one would you prefer" not in err["message"].lower()
    assert "11:00 AM" in err["message"]


# ---------------------------------------------------------------------------
# C. Appointment service mismatch clarification
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_symptom_plus_cleaning_triggers_neutral_service_clarification():
    mem = _make_memory()
    mem.caller_mentioned_symptom = True
    slot = _make_three_slots()[1]  # Dental Cleaning at 11:00 AM
    mem.set_recent_slots([slot])
    mem.set_presented_slots([slot], complete=True, intended=True)

    mock_row = MagicMock()
    mock_row.id = uuid.UUID(slot.slot_id)
    mock_row.provider_name = slot.provider_name
    mock_row.service_name = "Dental Cleaning"
    mock_row.starts_at = slot.starts_at
    mock_row.ends_at = slot.ends_at

    mock_res = MagicMock()
    mock_res.scalar_one_or_none.return_value = mock_row
    mock_session = AsyncMock()
    mock_session.execute.return_value = mock_res

    result = await prepare_appointment_booking(
        mock_session,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        turn_id=1,
        args=PrepareAppointmentBookingInput(slot_option=1, customer_name="Ashis"),
        memory=mem,
        set_identity=False,
    )
    assert result["status"] == "service_clarification"
    assert "cleaning" in result["message"].lower()
    assert "would you like that service" in result["message"].lower()
    assert mem.awaiting_field == "service_clarification"
    assert mem.active_confirmation() is None  # Must NOT create booking confirmation!
    spoken = render_spoken_tool_result("prepare_appointment_booking", result)
    assert spoken == result["message"]


# ---------------------------------------------------------------------------
# D. Deterministic routing accuracy (100+ cases + holdout)
# ---------------------------------------------------------------------------
_ROUTING_SKIP_CASES = [
    # Greetings & introductions
    ("Hello", {}),
    ("Hi there", {}),
    ("Good morning", {}),
    ("How are you doing today?", {}),
    ("My name is Tufail Ahmed.", {}),
    ("Actually, call me Ravi.", {}),
    ("Thanks a lot", {}),
    ("Okay, sounds good.", {}),
    # Session memory
    ("What did I just say?", {}),
    ("What is my name?", {}),
    ("Do you remember my name?", {}),
    # Personal / symptom statements
    ("I live in Guwahati.", {}),
    ("I have a toothache since yesterday.", {}),
    ("My friend has tooth pain.", {}),
    ("He's having difficulty sleeping.", {}),
    ("She is feeling gum swelling.", {}),
    # Slot selection / contextual acceptance (active slot workflow)
    ("11 AM.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("day 11 a.m.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("2 p.m.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Eleven.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Eleven in the morning.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("I prefer that one.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Yeah, I prefer this one.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Make it the second one.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Go with the second one.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Go with it.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Take this one.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("The previous one.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("The appointment with Dr. Priya.", {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Second one.", {"has_recent_slots": True}),
    ("Third one.", {"has_recent_slots": True}),
    ("Last one.", {"has_recent_slots": True}),
    ("Today at eleven.", {"has_recent_slots": True}),
    ("Two PM.", {"has_recent_slots": True}),
    # Booking safety / beneficiary / corrections
    ("Book it for my friend.", {"has_pending_booking": True}),
    ("Not for me.", {"has_pending_booking": True}),
    ("Actually, I changed my mind.", {"has_pending_booking": True}),
    ("Yes, but change the name.", {"has_pending_booking": True}),
    ("Confirm it.", {"has_pending_booking": True}),
    ("Don't book it.", {"has_pending_booking": True}),
    # Tool-only availability searches
    ("Do you have an appointment tomorrow?", {}),
    ("Check availability for Monday morning.", {}),
    ("Any slots available today?", {}),
    ("Can I reschedule my slot to 3 PM?", {}),
    ("Is there anything earlier?", {"has_recent_slots": True}),
    ("Is there anything later?", {"has_recent_slots": True}),
    ("Which doctor is that?", {"has_recent_slots": True}),
    # Termination / pause
    ("Stop talking", {}),
    ("Hold on", {}),
    ("End this call", {}),
    ("Hang up please", {}),
    # Real estate tool-only
    ("Find me a 2 BHK apartment.", {"enabled_tools": PROP_TOOLS}),
    ("Show 3 bedroom flats under 80 lakhs.", {"enabled_tools": PROP_TOOLS}),
    ("The second one.", {"enabled_tools": PROP_TOOLS, "has_recent_properties": True}),
    ("Check amenities for that property.", {"enabled_tools": PROP_TOOLS, "has_recent_properties": True}),
    ("Under 50 lakhs.", {"enabled_tools": PROP_TOOLS, "has_recent_properties": True}),
]

_ROUTING_RAG_CASES = [
    ("How much will that appointment cost?", {"has_recent_slots": True}),
    ("Is the cleaning included in the consultation?", {"has_recent_slots": True}),
    ("Does insurance cover this?", {"has_recent_slots": True}),
    ("What is the cancellation policy?", {"has_pending_booking": True}),
    ("How much is the second treatment?", {"has_recent_slots": True}),
    ("What are your opening hours?", {}),
    ("Is the clinic open at 11 AM?", {"has_recent_slots": True}),
    ("Can I get a refund if I cancel?", {"has_pending_booking": True}),
    ("How much does a consultation cost?", {}),
    ("How much does a root canal cost?", {}),
    ("Does that include the crown?", {}),
    ("Where is your clinic located?", {}),
    ("Do you offer teeth whitening?", {}),
    ("Do you accept dental insurance?", {}),
    ("What are the fees for scaling?", {}),
    ("Is there parking available?", {}),
    ("What is your refund policy?", {}),
    ("How long does a dental cleaning take?", {}),
    ("What treatments do you provide?", {}),
    ("Are X-rays included in the consultation fee?", {}),
    ("What is the price of an implant?", {}),
    ("Do you have any discounts?", {}),
    ("Tell me about your warranty.", {}),
    ("What happens if I cancel tomorrow?", {}),
    ("What are your working hours on Saturday?", {}),
    ("How much is a filling?", {}),
    ("Do you offer braces?", {}),
    ("What is the clinic address?", {}),
    ("Explain your cancellation terms.", {}),
    ("Are emergency appointments covered by insurance?", {}),
    ("How much do you charge for extraction?", {}),
    ("Is anesthesia included in the cost?", {}),
    ("Do you have a branch in Bengaluru?", {}),
    ("What services do you offer?", {}),
    ("What is the price for a crown?", {}),
    ("Can I claim insurance reimbursement?", {}),
    ("What is the duration of a root canal?", {}),
    ("How should I prepare for a root canal?", {}),
    ("What is the aftercare after extraction?", {}),
    ("Is GST included in the pricing?", {}),
    ("Do you provide pediatric dentistry?", {}),
    ("How much is the initial checkup fee?", {}),
    ("What is your clinic's location?", {}),
    ("Are consultations free?", {}),
    ("What is the deductible on insurance claims?", {}),
]

_ROUTING_HOLDOUT_CASES = [
    ("Prefer this slot please.", True, {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Yes go with the 11 a.m.", True, {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Actually make it two p.m.", True, {"has_recent_slots": True, "awaiting_field": "slot"}),
    ("Not for me, for my sister.", True, {"has_pending_booking": True}),
    ("I will take the third one.", True, {"has_recent_slots": True}),
    ("What is the price of dental cleaning?", False, {"has_recent_slots": True}),
    ("Are you open on Sundays?", False, {"has_recent_slots": True}),
    ("Does insurance cover root canal?", False, {"has_pending_booking": True}),
    ("Is there a cancellation fee?", False, {"has_pending_booking": True}),
    ("What's your address?", False, {}),
]


def test_routing_100_plus_cases_and_holdout():
    assert len(_ROUTING_SKIP_CASES) + len(_ROUTING_RAG_CASES) + len(_ROUTING_HOLDOUT_CASES) >= 100

    unnecessary_rag = 0
    for text, kw in _ROUTING_SKIP_CASES:
        tools = kw.pop("enabled_tools", DENTAL_TOOLS) if "enabled_tools" in kw else DENTAL_TOOLS
        dec = route_utterance(text, enabled_tools=tools, has_ready_documents=True, **kw)
        if dec.should_retrieve:
            unnecessary_rag += 1
        assert not dec.should_retrieve, f"Expected skip RAG for {text!r}, got {dec}"

    missed_knowledge = 0
    for text, kw in _ROUTING_RAG_CASES:
        dec = route_utterance(text, enabled_tools=DENTAL_TOOLS, has_ready_documents=True, **kw)
        if not dec.should_retrieve:
            missed_knowledge += 1
        assert dec.should_retrieve, f"Expected RAG for {text!r}, got {dec}"

    holdout_unnecessary = 0
    holdout_missed = 0
    for text, expect_skip, kw in _ROUTING_HOLDOUT_CASES:
        dec = route_utterance(text, enabled_tools=DENTAL_TOOLS, has_ready_documents=True, **kw)
        if expect_skip and dec.should_retrieve:
            holdout_unnecessary += 1
        if not expect_skip and not dec.should_retrieve:
            holdout_missed += 1

    assert unnecessary_rag == 0
    assert missed_knowledge == 0
    assert holdout_unnecessary == 0
    assert holdout_missed == 0


# ---------------------------------------------------------------------------
# E. Parallel RAG acknowledgement concurrency
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retrieval_ms,expect_ack",
    [
        (50, False),
        (200, False),
        (500, True),
        (1000, True),
        (2000, True),
    ],
)
async def test_parallel_rag_acknowledgement_behavior(retrieval_ms: int, expect_ack: bool):
    metrics = SessionMetrics(session_id=f"rag-ack-{retrieval_ms}")
    ctx = LLMContext(messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "How much does a consultation cost?"}])
    pushed: list[Any] = []

    class _FakeRetriever:
        async def retrieve(self, **kwargs):
            await asyncio.sleep(retrieval_ms / 1000.0)
            return RetrievalResult(
                status="sufficient",
                chunks=[
                    RetrievedChunk(
                        chunk_id="c1",
                        document_id="d1",
                        document_title="Pricing",
                        content="General consultation is ₹500.",
                        page_start=1,
                        page_end=1,
                        section_title="Fees",
                        chunk_type="text",
                        semantic_distance=0.2,
                        source_label="S1",
                    )
                ],
                retrieval_total_ms=float(retrieval_ms),
            )

    agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Dental Desk",
        system_prompt="Be concise.",
        greeting_message="Hello!",
        voice_id="aura-2-vesta-en",
    )
    proc = _PreLLMEventProcessor(
        session_id=metrics.session_id,
        session_metrics=metrics,
        context=ctx,
        retriever=_FakeRetriever(),
        user_id=uuid.uuid4(),
        agent_config=agent,
        has_ready_documents=True,
        rag_ack_enabled=True,
        rag_ack_delay_seconds=0.35,
        rag_ack_max_words=8,
        rag_ack_cooldown_seconds=8.0,
    )

    async def _capture(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    proc.push_frame = _capture  # type: ignore[method-assign]
    t0 = time.perf_counter()
    await proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ack_frames = [
        f for f in pushed
        if isinstance(f, TTSSpeakFrame) and isinstance(f.metadata, dict) and f.metadata.get("retrieval_ack")
    ]
    assert (len(ack_frames) == 1) is expect_ack
    if expect_ack:
        assert count_spoken_words(ack_frames[0].text) <= 8
        assert "price" in ack_frames[0].text.lower()
        # Acknowledgement must NOT pollute substantive conversation history.
        assert all(m.get("content") != ack_frames[0].text for m in ctx.get_messages())
    # Retrieval must start immediately and finish near retrieval_ms (not delayed by ack).
    assert elapsed_ms < retrieval_ms + 300.0
    assert proc._retrieval_task is None
    assert proc._retrieval_ack_task is None


# ---------------------------------------------------------------------------
# F. Parallel hybrid retrieval & degraded fallback
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_hybrid_retriever_overlaps_embedding_and_fts_and_degrades_safely():
    class _FakeSession:
        @asynccontextmanager
        async def begin(self):
            yield self

        async def execute(self, sql, params=None):
            s = str(sql)
            if "set_config" in s:
                await asyncio.sleep(0.05)
                return MagicMock()
            if "ts_rank_cd" in s:
                await asyncio.sleep(0.15)
                res = MagicMock()
                res.mappings.return_value.all.return_value = [
                    {
                        "chunk_id": "c1",
                        "document_id": "d1",
                        "document_title": "Hours",
                        "content": "Clinic hours are 9 AM to 6 PM.",
                        "page_start": 1,
                        "page_end": 1,
                        "section_title": "Hours",
                        "chunk_type": "text",
                        "numerical_status": "not_applicable",
                        "fts_rank": 0.4,
                    }
                ]
                return res
            res = MagicMock()
            res.mappings.return_value.all.return_value = []
            return res

    class _FakeFactory:
        @asynccontextmanager
        async def __call__(self):
            yield _FakeSession()

    class _FakeDB:
        is_configured = True

        def session_factory(self):
            return _FakeFactory()

    class _SlowEmbedder:
        async def embed_query(self, text: str):
            await asyncio.sleep(0.20)
            return [0.01] * 768

    retriever = HybridRetriever(
        db_manager=_FakeDB(),
        embedding_client=_SlowEmbedder(),  # type: ignore[arg-type]
        timeout_seconds=3.0,
    )
    res = await retriever.retrieve(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        query="What are your opening hours?",
    )
    # Sequential would be ~0.40s (0.20 emb + 0.05 rls + 0.15 fts); parallel is ~0.25s.
    assert res.retrieval_total_ms < 360.0
    assert res.retrieval_first_candidates_ms > 0.0
    assert res.degraded_mode is None

    # Failing embedder degrades cleanly to lexical_only without fabricating evidence.
    class _FailEmbedder:
        async def embed_query(self, text: str):
            raise EmbeddingError("timeout", "Embedding timed out")

    degraded = HybridRetriever(
        db_manager=_FakeDB(),
        embedding_client=_FailEmbedder(),  # type: ignore[arg-type]
        timeout_seconds=3.0,
    )
    dres = await degraded.retrieve(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        query="What are your opening hours?",
    )
    assert dres.degraded_mode == "lexical_only"
    assert dres.status == "sufficient"


def test_followup_query_expansion_uses_subject():
    expanded = expand_followup_query(
        "How much will it cost?",
        [{"role": "user", "content": "My friend has tooth pain."}],
        subject="consultation",
    )
    assert expanded.startswith("consultation ")


# ---------------------------------------------------------------------------
# G. Response length rules & helpers
# ---------------------------------------------------------------------------
def test_response_length_rules_and_ack_templates():
    assert "30 words" in PLATFORM_VOICE_INSTRUCTIONS
    assert "8–20" in PLATFORM_VOICE_INSTRUCTIONS
    for sub in ("knowledge_pricing", "knowledge_hours", "knowledge_policy", "knowledge_services", None):
        ack = select_rag_acknowledgement(sub, max_words=8)
        assert 4 <= count_spoken_words(ack) <= 8


# ---------------------------------------------------------------------------
# H. Generation lifecycle & local workflow resolution
# ---------------------------------------------------------------------------
def test_deterministic_tool_response_closes_parent_llm_generation_and_separates_ack_metrics():
    metrics = SessionMetrics(session_id="gen-life-742")
    turn_id = metrics.ensure_user_turn()
    metrics.mark_turn_committed(turn_id, user_message_ref=None, transcript_text="Check cost")
    parent = metrics.start_generation(turn_id=turn_id, user_message_ref=None)

    ack = metrics.start_retrieval_ack_generation(turn_id=turn_id, source_generation_id=parent.generation_id)
    assert ack.is_retrieval_acknowledgement is True
    ack.tts_first_audio_at = ack.turn_committed_at = time.perf_counter() - 0.5
    ack.first_audio_sent_at = time.perf_counter()
    ack_summary = ack.summary()
    assert ack_summary["turn_commit_to_ack_audio_ms"] is not None
    assert ack_summary["turn_commit_to_substantive_audio_ms"] is None

    # Deterministic tool response closes originating parent LLM generation cleanly.
    resp = metrics.start_tool_response_generation(
        turn_id=turn_id,
        source_generation_id=parent.generation_id,
        tool_call_id="tc_1",
        strategy="deterministic_direct",
    )
    assert parent.is_terminal is True
    assert parent.state == "completed"
    assert metrics.interruptible_generation.generation_id == resp.generation_id


@pytest.mark.asyncio
async def test_local_prepare_booking_bypasses_db_auth():
    mem = _make_memory()
    slots = _make_three_slots()
    mem.set_recent_slots(slots)
    mem.set_presented_slots(slots, complete=True, intended=True)

    fake_db = MagicMock()
    fake_db.is_configured = True
    fake_db.session_factory.side_effect = AssertionError("DB must NOT be called for local clarification")

    executor = ToolExecutor(
        db=fake_db,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        enabled_tools={"prepare_appointment_booking"},
        memory=mem,
        metrics=SessionMetrics(session_id="local-742"),
    )
    res = await executor.execute_llm_tool(
        tool_name="prepare_appointment_booking",
        tool_call_id="tc_local_1",
        raw_arguments={"slot_option": 5},
        turn_id=1,
        generation_id=1,
    )
    assert res["status"] == "clarification_needed"
    assert mem.workflow_resolution_source == "local"
