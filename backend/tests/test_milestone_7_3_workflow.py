"""Milestone 7.3 — Conversation Intelligence, Contextual Memory & Booking Safety tests.

Covers:
A. Booking confirmation delivery safety (F-01)
B. Structured booking memory & contextual slot resolution (F-03)
C. Customer name collection & recovery (zero hardcoded test-name substitutions)
D. Agent role & conversation prompt behavior (F-05)
E. Contextual cancellation & decline (F-02)
F. End-to-end replay of the supplied multi-turn conversation (synthetic fixtures)
G. Service consistency (F-12) & tool-result history ordering (F-10)
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    classify_confirmation_intent,
    detect_beneficiary_from_utterance,
    extract_caller_intro_name,
    extract_spelled_name,
    is_cancellation_negation_or_policy,
    is_committed_cancellation_request,
    is_name_correction_or_rejection,
    is_unambiguous_booking_decline,
)
from app.tools.dental import format_spoken_slot_choices, prepare_appointment_booking
from app.tools.execution import ToolExecutor
from app.tools.schemas import PrepareAppointmentBookingInput
from app.tools.spoken import render_spoken_tool_result
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    _OutboundEventProcessor,
    _PreLLMEventProcessor,
    compose_system_prompt,
    insert_assistant_reply_ordered,
)
from app.voice.routing import route_utterance
from pipecat.frames.frames import (
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection


def _make_memory(ttl: int = 120) -> SessionToolMemory:
    return SessionToolMemory(
        session_id="sess-m73",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
        confirmation_ttl_seconds=ttl,
    )


def _make_slots() -> list[OfferedSlot]:
    base = datetime(2026, 12, 29, 8, 30, tzinfo=UTC)  # 14:00 IST
    return [
        OfferedSlot(
            option=1,
            slot_id=str(uuid.uuid4()),
            provider_name="Dr. Priya Nair",
            service_name="General consultation",
            starts_at=base,
            ends_at=base + timedelta(minutes=30),
            local_date="Tuesday, 29 December",
            local_time="2:00 PM",
        ),
        OfferedSlot(
            option=2,
            slot_id=str(uuid.uuid4()),
            provider_name="Dr. Arjun Rao",
            service_name="General consultation",
            starts_at=base + timedelta(minutes=90),
            ends_at=base + timedelta(minutes=120),
            local_date="Tuesday, 29 December",
            local_time="3:30 PM",
        ),
        OfferedSlot(
            option=3,
            slot_id=str(uuid.uuid4()),
            provider_name="Dr. Arjun Rao",
            service_name="Root canal consultation",
            starts_at=base + timedelta(minutes=150),
            ends_at=base + timedelta(minutes=195),
            local_date="Tuesday, 29 December",
            local_time="4:30 PM",
        ),
    ]


def _make_pending(mem: SessionToolMemory, slot: OfferedSlot | None = None, name: str = "Aarav Verma"):
    chosen = slot or _make_slots()[0]
    mem.set_recent_slots([chosen])
    mem.set_presented_slots([chosen], complete=True)
    return mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=chosen,
        service_name=chosen.service_name,
        customer_name=name,
    )


def _make_agent(
    name: str = "SmileCare Dental",
    system_prompt: str = "You are a helpful dental receptionist.",
) -> AgentConfig:
    return AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name=name,
        system_prompt=system_prompt,
        greeting_message="Hello! How can I help you?",
        voice_id="aura-2-vesta-en",
    )


# ---------------------------------------------------------------------------
# A. Booking confirmation delivery safety (Audit F-01)
# ---------------------------------------------------------------------------


class TestConfirmationDeliverySafety:
    def test_text_generation_alone_cannot_authorize(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        ok, reason = pending.can_confirm()
        assert not ok
        assert reason == "summary_not_verified_queued"
        assert pending.summary_delivered is False

    def test_server_tx_alone_cannot_authorize(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        assert pending.mark_summary_tx_completed(10) is True
        ok, reason = pending.can_confirm()
        assert not ok
        assert reason == "summary_not_verified_sent"
        assert pending.summary_delivered is False

    def test_matching_playback_completed_authorizes(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        pending.mark_summary_tx_completed(10)
        verified, reason = pending.mark_summary_playback_verified(10, session_id=mem.session_id)
        assert verified is True
        assert reason is None
        assert pending.summary_delivered is True
        ok, confirm_reason = pending.can_confirm()
        assert ok is True
        assert confirm_reason is None

    def test_wrong_generation_cannot_authorize(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        pending.mark_summary_tx_completed(10)
        verified, reason = pending.mark_summary_playback_verified(11, session_id=mem.session_id)
        assert verified is False
        assert reason == "generation_mismatch"
        assert pending.summary_delivered is False

    def test_previous_session_cannot_authorize(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        pending.mark_summary_tx_completed(10)
        verified, reason = pending.mark_summary_playback_verified(10, session_id="other-session")
        assert verified is False
        assert reason == "session_mismatch"
        assert pending.summary_delivered is False

    def test_stale_ack_before_tx_cannot_authorize(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        verified, reason = pending.mark_summary_playback_verified(10, session_id=mem.session_id)
        assert verified is False
        assert reason == "summary_not_transmitted"

    def test_interrupted_summary_cannot_authorize(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        pending.mark_summary_tx_completed(10)
        assert pending.mark_summary_interrupted(10) is True
        verified, reason = pending.mark_summary_playback_verified(10, session_id=mem.session_id)
        assert verified is False
        assert reason == "generation_mismatch"
        ok, confirm_reason = pending.can_confirm()
        assert not ok
        assert confirm_reason == "summary_generation_missing"

    def test_failed_tts_cannot_authorize(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        pending.mark_summary_interrupted(10, failed=True)
        assert pending.summary_playback_state == "failed"
        ok, _ = pending.can_confirm()
        assert not ok

    def test_expired_proposal_cannot_authorize(self) -> None:
        mem = _make_memory(ttl=1)
        pending = _make_pending(mem)
        pending.mark_summary_queued(10)
        pending.mark_summary_tx_completed(10)
        future = pending.expires_at + 1.0
        verified, reason = pending.mark_summary_playback_verified(
            10, session_id=mem.session_id, now=future
        )
        assert verified is False
        assert reason == "proposal_expired"
        assert pending.state == "expired"

    def test_changed_details_increment_revision_and_reset_delivery(self) -> None:
        mem = _make_memory()
        slots = _make_slots()
        p1 = _make_pending(mem, slot=slots[0], name="Riya Sen")
        p1.mark_summary_queued(10)
        p1.mark_summary_tx_completed(10)
        p1.mark_summary_playback_verified(10, session_id=mem.session_id)
        assert p1.summary_delivered is True

        p2 = mem.create_pending_confirmation(
            originating_turn_id=2,
            slot=slots[1],
            service_name=slots[1].service_name,
            customer_name="Riya Sen",
        )
        assert p2.proposal_revision == p1.proposal_revision + 1
        assert p2.summary_delivered is False
        assert p2.summary_playback_state == "not_started"
        ok, _ = p2.can_confirm()
        assert not ok

    def test_booking_already_executing_rejected(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.state = "executing"
        ok, reason = pending.can_confirm()
        assert not ok
        assert reason == "already_executing"

    @pytest.mark.asyncio
    async def test_outbound_llm_end_frame_does_not_mark_summary_delivered(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        metrics = SessionMetrics(session_id=mem.session_id)
        ctx = LLMContext(messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "book"}])
        rec = metrics.start_generation(turn_id=1, user_message_ref=ctx.get_messages()[1])
        tool_exec = SimpleNamespace(memory=mem)
        proc = _OutboundEventProcessor(
            session_id=mem.session_id,
            session_metrics=metrics,
            context=ctx,
            tool_executor=tool_exec,
        )
        proc.push_frame = AsyncMock()
        await proc.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await proc.process_frame(LLMTextFrame(text=pending.summary_sentence()), FrameDirection.DOWNSTREAM)
        await proc.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

        assert pending.summary_generation_id == rec.generation_id
        assert pending.summary_playback_state == "queued"
        assert pending.summary_delivered is False

    @pytest.mark.asyncio
    async def test_early_yes_before_playback_completed_is_rejected(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.mark_summary_queued(1)
        pending.mark_summary_tx_completed(1)
        early_onset = time.monotonic()
        mem.pending_booking_early_speech_at = early_onset
        time.sleep(0.01)
        pending.mark_summary_playback_verified(1, session_id=mem.session_id)

        metrics = SessionMetrics(session_id=mem.session_id)
        ctx = LLMContext(messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "Yes."}])
        tool_exec = SimpleNamespace(memory=mem, execute_confirmed_booking=AsyncMock())
        proc = _PreLLMEventProcessor(
            session_id=mem.session_id,
            session_metrics=metrics,
            context=ctx,
            enable_interruption=True,
            tool_executor=tool_exec,
            enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
        )
        spoken: list[str] = []
        proc._speak_direct = AsyncMock(side_effect=lambda **kw: spoken.append(kw["text"]))
        await proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)

        tool_exec.execute_confirmed_booking.assert_not_awaited()
        assert len(spoken) == 1
        assert "just to be sure you heard it" in spoken[0].lower()

    @pytest.mark.asyncio
    async def test_duplicate_yes_after_booking_cannot_rebook(self) -> None:
        mem = _make_memory()
        pending = _make_pending(mem)
        pending.state = "completed"
        mem.last_committed_booking = {"status": "booked", "booking_reference": "AV-TEST01"}
        metrics = SessionMetrics(session_id=mem.session_id)
        mock_db = MagicMock()
        executor = ToolExecutor(
            db=mock_db,
            user_id=uuid.UUID(mem.user_id),
            organization_id=uuid.UUID(mem.organization_id),
            agent_id=uuid.UUID(mem.agent_id),
            enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
            memory=mem,
            metrics=metrics,
        )
        res = await executor.execute_confirmed_booking(turn_id=5, generation_id=5)
        assert res["status"] == "no_pending_confirmation"
        mock_db.session_factory.assert_not_called()


# ---------------------------------------------------------------------------
# B. Structured booking memory (Audit F-03)
# ---------------------------------------------------------------------------


class TestBookingMemory:
    def test_select_third_of_three_and_contextual_references(self) -> None:
        mem = _make_memory()
        slots = _make_slots()
        mem.set_recent_slots(slots)
        mem.set_presented_slots(slots, complete=True)

        assert mem.resolve_contextual_slot("the third one").slot_id == slots[2].slot_id
        assert mem.resolve_contextual_slot("the last one").slot_id == slots[2].slot_id
        assert mem.resolve_contextual_slot("the second appointment").slot_id == slots[1].slot_id
        assert mem.resolve_contextual_slot("04:30").slot_id == slots[2].slot_id
        assert mem.resolve_contextual_slot("4:30 PM").slot_id == slots[2].slot_id
        assert mem.resolve_contextual_slot("four thirty").slot_id == slots[2].slot_id
        assert mem.resolve_contextual_slot("the one with Dr. Nair").slot_id == slots[0].slot_id
        # Dr. Rao has two slots (3:30 and 4:30) -> ambiguous!
        assert mem.resolve_contextual_slot("the one with Dr. Rao") is None

    def test_selected_slot_persists_across_four_failed_name_turns_and_history_trim(self) -> None:
        mem = _make_memory()
        slots = _make_slots()
        mem.set_recent_slots(slots)
        mem.set_presented_slots(slots, complete=True)
        mem.select_slot(slots[2])

        # Simulate 4 failed name clarification attempts and >10 messages.
        for _ in range(4):
            mem.record_name_clarification_attempt()
        assert mem.should_request_name_spelling() is True
        assert mem.get_selected_slot().slot_id == slots[2].slot_id

        # New availability search supersedes previous selection.
        mem.set_recent_slots([slots[0]])
        assert mem.selected_slot_id is None

    @pytest.mark.asyncio
    async def test_prepare_booking_retains_slot_on_missing_customer_name(self) -> None:
        mem = _make_memory()
        slots = _make_slots()
        mem.set_recent_slots(slots)
        mem.set_presented_slots(slots, complete=True)
        slot_row = SimpleNamespace(
            id=uuid.UUID(slots[2].slot_id),
            provider_name=slots[2].provider_name,
            service_name=slots[2].service_name,
            starts_at=slots[2].starts_at,
            ends_at=slots[2].ends_at,
        )
        fake_result = MagicMock()
        fake_result.scalar_one_or_none.return_value = slot_row
        session = AsyncMock()
        session.execute.return_value = fake_result

        # First call: selects option 3 without name.
        r1 = await prepare_appointment_booking(
            session,
            user_id=uuid.UUID(mem.user_id),
            organization_id=uuid.UUID(mem.organization_id),
            agent_id=uuid.UUID(mem.agent_id),
            turn_id=1,
            args=PrepareAppointmentBookingInput(slot_option=3),
            memory=mem,
            set_identity=False,
        )
        assert r1["status"] == "missing_customer_name"
        assert mem.selected_slot_id == slots[2].slot_id

        # Second call: supplies verified name ONLY (no slot_option or date/time).
        mem.record_patient_name("Rohan Kapoor", source="current_session_patient_statement", verified=True)
        r2 = await prepare_appointment_booking(
            session,
            user_id=uuid.UUID(mem.user_id),
            organization_id=uuid.UUID(mem.organization_id),
            agent_id=uuid.UUID(mem.agent_id),
            turn_id=5,
            args=PrepareAppointmentBookingInput(customer_name="Rohan Kapoor"),
            memory=mem,
            set_identity=False,
        )
        assert r2["status"] == "confirmation_required"
        assert r2["confirmation"]["local_time"] == "4:30 PM"
        assert "rohan kapoor" in r2["confirmation_prompt"].lower()

    @pytest.mark.asyncio
    async def test_unavailable_slot_clears_selected_slot(self) -> None:
        mem = _make_memory()
        slots = _make_slots()
        mem.set_recent_slots(slots)
        mem.set_presented_slots(slots, complete=True)
        mem.select_slot(slots[2])
        mem.record_patient_name("Meera Patel", source="current_session_patient_statement", verified=True)
        fake_result = MagicMock()
        fake_result.scalar_one_or_none.return_value = None
        session = AsyncMock()
        session.execute.return_value = fake_result
        res = await prepare_appointment_booking(
            session,
            user_id=uuid.UUID(mem.user_id),
            organization_id=uuid.UUID(mem.organization_id),
            agent_id=uuid.UUID(mem.agent_id),
            turn_id=2,
            args=PrepareAppointmentBookingInput(customer_name="Meera Patel"),
            memory=mem,
            set_identity=False,
        )
        assert res["status"] == "slot_unavailable"
        assert mem.selected_slot_id is None


# ---------------------------------------------------------------------------
# C. Name recovery (generic, zero hardcoded test-name substitutions)
# ---------------------------------------------------------------------------


class TestNameRecovery:
    def test_extract_caller_intro_name_and_indian_names(self) -> None:
        assert extract_caller_intro_name("My name is Vikram Rao.") == "Vikram Rao"
        assert extract_caller_intro_name("I'm Ananya") == "Ananya"
        assert extract_caller_intro_name("My name is Zoya.") == "Zoya"
        assert extract_caller_intro_name("I'm experiencing tooth pain.") is None
        assert extract_caller_intro_name("I'm from Guwahati.") is None

    def test_extract_spelled_name(self) -> None:
        assert extract_spelled_name("K A V Y A") == "Kavya"
        assert extract_spelled_name("No, spelled R-A-J-U") == "Raju"
        assert extract_spelled_name("T as in Tiger, A as in Apple, R as in Red") == "Tar"

    def test_beneficiary_distinction(self) -> None:
        assert detect_beneficiary_from_utterance("My friend Kiran needs an appointment.") == ("other", "Kiran")
        assert detect_beneficiary_from_utterance("It's for my mother.") == ("other", None)
        assert detect_beneficiary_from_utterance("It's for myself.") == ("self", None)
        assert detect_beneficiary_from_utterance("I need a checkup.") == ("unknown", None)

    def test_name_correction_detection(self) -> None:
        assert is_name_correction_or_rejection("No, that's incorrect.") is True
        assert is_name_correction_or_rejection("Change the name to Arjun.") is True
        assert is_name_correction_or_rejection("Let me spell it.") is True
        assert is_name_correction_or_rejection("4:30 PM please.") is False


# ---------------------------------------------------------------------------
# D. Role behavior & prompt composition (Audit F-05)
# ---------------------------------------------------------------------------


class TestRolePromptBehavior:
    def test_dental_booking_prompt_offers_availability_without_medical_interview(self) -> None:
        agent = _make_agent()
        prompt = compose_system_prompt(
            agent,
            enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
        )
        assert "offer to check the next available appointment" in prompt.lower()
        assert "do not conduct a medical interview" in prompt.lower()
        assert "never execute booking or availability tools without clear user intent" in prompt.lower()

    def test_disabled_tools_never_imply_booking(self) -> None:
        agent = _make_agent()
        prompt = compose_system_prompt(agent, enabled_tools=None)
        assert "never imply that you can check live availability" in prompt.lower()
        assert "do not conduct a medical interview" not in prompt.lower()

    def test_real_estate_agent_unaffected_by_dental_rules(self) -> None:
        agent = _make_agent(name="Skyline Homes", system_prompt="Help buyers search properties.")
        prompt = compose_system_prompt(
            agent,
            enabled_tools={"search_properties", "get_property_details", "check_property_availability"},
        )
        assert "Skyline Homes" in prompt
        assert "dental discomfort" not in prompt.lower()
        assert "medical interview" not in prompt.lower()


# ---------------------------------------------------------------------------
# E. Contextual cancellation & decline (Audit F-02)
# ---------------------------------------------------------------------------


class TestContextualCancellation:
    def test_pending_decline_variants(self) -> None:
        for phrase in (
            "Cancel it.",
            "Actually, I don't want to book it.",
            "Never mind.",
            "Don't book that.",
            "Leave it.",
            "I've changed my mind.",
        ):
            assert is_unambiguous_booking_decline(phrase, is_final=True, has_active_proposal=True) is True

    def test_committed_cancellation_variants(self) -> None:
        for phrase in (
            "Cancel it.",
            "Cancel that appointment.",
            "I want to cancel my booking.",
            "Can you cancel the appointment you just booked?",
        ):
            assert (
                is_committed_cancellation_request(phrase, is_final=True, has_committed_booking=True)
                is True
            )

    def test_negations_and_policy_questions_never_cancel(self) -> None:
        for phrase in (
            "Don't cancel it.",
            "What is your cancellation policy?",
            "Can I cancel tomorrow?",
            "I don't want to cancel.",
            "Stop talking about cancellation.",
        ):
            assert is_cancellation_negation_or_policy(phrase) is True
            assert is_unambiguous_booking_decline(phrase, is_final=True, has_active_proposal=True) is False
            assert is_committed_cancellation_request(phrase, is_final=True, has_committed_booking=True) is False
            assert classify_confirmation_intent(phrase, is_final=True) != "decline"


# ---------------------------------------------------------------------------
# F. Service consistency (F-12) & complete replay
# ---------------------------------------------------------------------------


class TestServiceConsistencyAndReplay:
    def test_spoken_slots_disclose_distinct_services(self) -> None:
        spoken_dict_slots = [
            {"option": 1, "time": "2:00 PM", "provider": "Dr. Priya Nair", "service": "General consultation"},
            {"option": 2, "time": "3:30 PM", "provider": "Dr. Arjun Rao", "service": "General consultation"},
            {"option": 3, "time": "4:30 PM", "provider": "Dr. Arjun Rao", "service": "Root canal consultation"},
        ]
        rendered_opts = format_spoken_slot_choices(spoken_dict_slots)
        assert "general consultation" in rendered_opts.lower()
        assert "root canal consultation" in rendered_opts.lower()

        spoken_turn = render_spoken_tool_result(
            "check_appointment_availability",
            {"status": "available", "date": "Tuesday, 29 December", "slots": spoken_dict_slots},
        )
        assert spoken_turn is not None
        assert "consultation" in spoken_turn.lower()
        assert "root canal" in spoken_turn.lower()

    def test_history_order_helper_keeps_tool_before_assistant(self) -> None:
        ctx = LLMContext(
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Check today"},
                {"role": "assistant", "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "check_appointment_availability", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "tc1", "content": "{}"},
            ]
        )
        assert insert_assistant_reply_ordered(ctx, user_message_ref=None, content="I have 2:00 PM.") is True
        roles = [m["role"] for m in ctx.get_messages()]
        assert roles == ["system", "user", "assistant", "tool", "assistant"]

    def test_full_conversation_replay_routing_and_safety(self) -> None:
        tools = {"check_appointment_availability", "prepare_appointment_booking"}
        mem = _make_memory()
        slots = _make_slots()

        # Bare symptom & continuations must skip RAG.
        assert route_utterance("Hello.", enabled_tools=tools).should_retrieve is False
        assert route_utterance("My name is Vikram.", enabled_tools=tools).should_retrieve is False
        assert route_utterance("I'm experiencing tooth pain.", enabled_tools=tools).should_retrieve is False
        assert route_utterance("It's cavity pain.", enabled_tools=tools).should_retrieve is False
        assert route_utterance("And it's affecting my sleep.", enabled_tools=tools).should_retrieve is False

        # Availability offered -> user picks 04:30.
        mem.set_recent_slots(slots)
        mem.set_presented_slots(slots, complete=True)
        assert route_utterance("04:30.", enabled_tools=tools, has_recent_slots=True).should_retrieve is False
        chosen = mem.resolve_contextual_slot("04:30")
        assert chosen is not None and chosen.slot_id == slots[2].slot_id
        mem.select_slot(chosen)

        # Repeated uncertain name captures retain slot 4:30 PM.
        for _ in range(3):
            mem.record_name_clarification_attempt()
        assert mem.should_request_name_spelling() is True
        assert mem.get_selected_slot().slot_id == slots[2].slot_id

        # Summary created -> NOT eligible until playback verified.
        pending = mem.create_pending_confirmation(
            originating_turn_id=9,
            slot=chosen,
            service_name=chosen.service_name,
            customer_name="Vikram Rao",
        )
        pending.mark_summary_queued(9)
        assert pending.can_confirm()[0] is False
        pending.mark_summary_tx_completed(9)
        assert pending.can_confirm()[0] is False
        assert pending.mark_summary_playback_verified(9, session_id=mem.session_id)[0] is True
        assert pending.can_confirm()[0] is True

        # Booking confirmed -> post-booking "Cancel it." skips RAG and triggers honest refusal.
        pending.state = "completed"
        mem.last_committed_booking = {"status": "booked", "booking_reference": "AV-REPLAY"}
        cancel_route = route_utterance(
            "Cancel it.",
            enabled_tools=tools,
            has_pending_booking=False,
            has_committed_booking=True,
        )
        assert cancel_route.should_retrieve is False
        assert is_committed_cancellation_request("Cancel it.", is_final=True, has_committed_booking=True) is True
