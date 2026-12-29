"""Milestone 7.4.3.2 regression, normalization, replay, and latency tests."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.frames.frames import LLMContextFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import FrameDirection
from pipecat.processors.aggregators.llm_context import LLMContext

from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    classify_approval_intent,
    classify_cancellation_approval,
    detect_beneficiary_from_utterance,
    extract_patient_relationship,
)
from app.tools.dental import resolve_local_prepare_booking
from app.tools.execution import ToolExecutor
from app.tools.schemas import PrepareAppointmentBookingInput
from app.tools.spoken import render_spoken_tool_result
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import _PreLLMEventProcessor
from app.voice.routing import route_utterance
from app.voice.speech_normalization import (
    normalize_for_speech,
    strip_repeated_unsolicited_offer,
)
from app.voice.streaming_tts import PhraseStreamAggregator, StreamingDeepgramTTSService


def _make_metrics(session_id: str = "sess_m7432") -> tuple[SessionMetrics, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []

    class _CapturingMetrics(SessionMetrics):
        def log_event(self, event: str, **kwargs: Any) -> None:
            events.append({"event": event, **kwargs})
            super().log_event(event, **kwargs)

    return _CapturingMetrics(session_id=session_id), events


def _make_memory(session_id: str = "sess_m7432") -> SessionToolMemory:
    return SessionToolMemory(
        session_id=session_id,
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
    )


def _sample_slot(
    option: int = 1,
    provider: str = "Dr. Priya Nair",
    service: str = "Dental Cleaning",
    hour: int = 10,
    minute: int = 0,
    day_offset: int = 1,
) -> OfferedSlot:
    starts = datetime.now(timezone.utc).replace(
        hour=hour, minute=minute, second=0, microsecond=0
    ) + timedelta(days=day_offset)
    return OfferedSlot(
        option=option,
        slot_id=str(uuid.uuid4()),
        provider_name=provider,
        service_name=service,
        starts_at=starts,
        ends_at=starts + timedelta(minutes=30),
        local_date=starts.strftime("%A, %d %B"),
        local_time=starts.strftime("%I:%M %p").lstrip("0"),
    )


# ---------------------------------------------------------------------------
# PART 1 — P0 Cancellation Approval Classification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "utterance",
    [
        "Yes.",
        "Yes, cancel it.",
        "Yes please cancel it.",
        "Yes, bro, cancel it.",
        "Yeah, cancel it.",
        "Go ahead and cancel it.",
        "Please cancel the appointment.",
        "Confirm cancellation.",
        "Yes, go ahead.",
        "That's right, cancel it.",
        "Sure, cancel it.",
        "Cancel it please.",
    ],
)
def test_cancellation_approval_approve_examples(utterance: str) -> None:
    res = classify_approval_intent(utterance, action="cancel_appointment", is_final=True)
    assert res.action == "cancel_appointment"
    assert res.intent == "APPROVE", f"{utterance!r} -> {res}"


@pytest.mark.parametrize(
    "utterance",
    [
        "No.",
        "No, keep it.",
        "Don't cancel it.",
        "I want to keep the appointment.",
        "Leave it as it is.",
        "Actually, don't cancel.",
        "Cancel the cancellation.",
        "Never mind, keep it.",
    ],
)
def test_cancellation_approval_decline_examples(utterance: str) -> None:
    res = classify_approval_intent(utterance, action="cancel_appointment", is_final=True)
    assert res.intent == "DECLINE", f"{utterance!r} -> {res}"


@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("Yes, but change the date.", {"CORRECTION", "AMBIGUOUS"}),
        ("Yes, but not that one.", {"CORRECTION", "AMBIGUOUS"}),
        ("Cancel it. No, keep it.", {"AMBIGUOUS"}),
        ("No, actually cancel it.", {"AMBIGUOUS"}),
        ("Maybe.", {"AMBIGUOUS"}),
        ("I am not sure.", {"AMBIGUOUS"}),
        ("Yes, can say it.", {"AMBIGUOUS"}),
        ("O 12:00.", {"AMBIGUOUS"}),
        ("What happens if I cancel?", {"INFORMATION_REQUEST"}),
        ("Is cancellation free?", {"INFORMATION_REQUEST"}),
        ("Can you repeat that?", {"INFORMATION_REQUEST"}),
        ("Yes, but wait.", {"AMBIGUOUS"}),
    ],
)
def test_cancellation_approval_ambiguous_and_info_examples(utterance: str, expected: set[str]) -> None:
    res = classify_approval_intent(utterance, action="cancel_appointment", is_final=True)
    assert res.intent in expected, f"{utterance!r} -> {res}"


def test_booking_and_cancellation_actions_are_separated() -> None:
    assert classify_approval_intent("Yes, cancel it.", action="book_appointment").intent == "DECLINE"
    assert classify_approval_intent("Yes, cancel it.", action="cancel_appointment").intent == "APPROVE"
    assert classify_cancellation_approval("Yes, cancel it.", is_final=False).intent == "AMBIGUOUS"


def test_routing_exposes_pending_cancellation_context() -> None:
    dec = route_utterance(
        "Yes, cancel it.",
        is_final=True,
        has_committed_booking=True,
        has_pending_cancellation=True,
        enabled_tools={"cancel_appointment"},
    )
    assert dec.workflow_context == "pending_cancellation"
    assert dec.routing_reason == "pending_cancellation_response"
    assert dec.should_retrieve is False
    assert dec.requires_business_tool is True

    # Information request during pending cancellation still routes to knowledge retrieval.
    info_dec = route_utterance(
        "Is cancellation free?",
        is_final=True,
        has_committed_booking=True,
        has_pending_cancellation=True,
        has_ready_documents=True,
        enabled_tools={"cancel_appointment"},
    )
    assert info_dec.workflow_context == "pending_cancellation"
    assert info_dec.should_retrieve is True


# ---------------------------------------------------------------------------
# PART 2 — P0 Patient Name Extraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "utterance,expected_rel",
    [
        ("My friend is experiencing tooth pain.", "friend"),
        ("My friend has a cavity.", "friend"),
        ("My mother is having tooth pain.", "mother"),
        ("My brother needs an appointment.", "brother"),
        ("My sister wants a consultation.", "sister"),
        ("My son has been experiencing pain.", "son"),
        ("My friend will come tomorrow.", "friend"),
        ("My father was having difficulty.", "father"),
        ("My friend is in pain.", "friend"),
        ("One of my friends needs help.", "friend"),
    ],
)
def test_relationship_without_name_never_invents_name(utterance: str, expected_rel: str) -> None:
    kind, name = detect_beneficiary_from_utterance(utterance)
    assert kind == "other", f"{utterance!r} -> {kind}"
    assert name is None, f"{utterance!r} falsely extracted name={name!r}"
    assert extract_patient_relationship(utterance) == expected_rel


@pytest.mark.parametrize(
    "utterance,expected_name",
    [
        ("My friend Ashis is experiencing pain.", "Ashis"),
        ("My friend Mustaq Ahmed needs a consultation.", "Mustaq Ahmed"),
        ("It's for my friend Ashis.", "Ashis"),
        ("His name is Mustaq Ahmed.", "Mustaq Ahmed"),
        ("Please book it for Priya Sharma.", "Priya Sharma"),
    ],
)
def test_explicit_third_party_names_are_extracted(utterance: str, expected_name: str) -> None:
    kind, name = detect_beneficiary_from_utterance(utterance)
    assert kind == "other", f"{utterance!r} -> {kind}"
    assert name == expected_name, f"{utterance!r} -> {name!r} (expected {expected_name!r})"


# ---------------------------------------------------------------------------
# PART 3 — Centralized Speech Normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("INR 500", "five hundred rupees"),
        ("₹500", "five hundred rupees"),
        ("Rs. 500", "five hundred rupees"),
        ("500 INR", "five hundred rupees"),
        ("INR 1", "one rupee"),
        ("INR 1,500", "one thousand five hundred rupees"),
        ("₹4,500", "four thousand five hundred rupees"),
        ("₹1,00,000", "one lakh rupees"),
        ("₹1,50,000", "one lakh fifty thousand rupees"),
        ("₹1,25,00,000", "one crore twenty-five lakh rupees"),
        ("₹500.50", "five hundred rupees and fifty paise"),
        ("Starts at ₹500–₹1,500 per tooth, excluding GST.", "Starts at five hundred to one thousand five hundred rupees per tooth, excluding GST."),
        ("Dr. Priya Nair", "Doctor Priya Nair"),
        ("Dr Priya Nair", "Doctor Priya Nair"),
        ("10:00 AM", "ten A M"),
        ("2:00 PM", "two P M"),
        ("3:30 PM", "three thirty P M"),
        ("11:15 AM", "eleven fifteen A M"),
        ("12:00 PM", "twelve noon"),
        ("12:00 AM", "twelve midnight"),
        ("AV-8EKHJS", "A V, eight E K H J S"),
        ("RCT starts at ₹4,500.", "R C T starts at four thousand five hundred rupees."),
    ],
)
def test_speech_normalization_examples_and_idempotency(raw: str, expected: str) -> None:
    once = normalize_for_speech(raw)
    assert once == expected
    assert normalize_for_speech(once) == once


def test_speech_normalization_protects_urls_emails_and_unrelated_words() -> None:
    text = "Email info@dr.example.com or visit https://dr.example.com/drive; address is nearby."
    assert normalize_for_speech(text) == text


def test_speech_normalization_fragmented_streaming_tokens() -> None:
    async def _run() -> list[str]:
        agg = PhraseStreamAggregator(min_clause_words=5, min_clause_chars=24)
        chunks = [
            "Dr", ".", " Priya", " Nair", " charges", " IN", "R ", "1,", "500",
            " at ", "10", ":00", " AM", " for ", "AV-", "8EK", "HJS", ". ",
        ]
        emitted: list[str] = []
        for ch in chunks:
            async for item in agg.aggregate(ch):
                emitted.append(normalize_for_speech(item.text))
        tail = await agg.flush()
        if tail is not None:
            emitted.append(normalize_for_speech(tail.text))
        return emitted

    phrases = asyncio.run(_run())
    joined = " ".join(phrases)
    assert "Doctor Priya Nair" in joined
    assert "one thousand five hundred rupees" in joined
    assert "ten A M" in joined
    assert "A V, eight E K H J S" in joined


def test_streaming_deepgram_tts_normalizes_at_ws_boundary_only() -> None:
    async def _run() -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []
        ws = MagicMock()
        ws.state = MagicMock()

        async def _send(payload: str) -> None:
            sent.append(json.loads(payload))

        ws.send = AsyncMock(side_effect=_send)
        svc = StreamingDeepgramTTSService(api_key="test-key", flush_per_phrase=False)
        svc._websocket = ws
        svc._get_websocket = lambda: ws  # type: ignore[method-assign]
        svc.start_tts_usage_metrics = AsyncMock()  # type: ignore[method-assign]

        raw = "Dr. Priya Nair confirmed AV-8EKHJS for ₹500 at 12:00 PM."
        async for _ in svc.run_tts(raw, "ctx_1"):
            pass
        assert raw == "Dr. Priya Nair confirmed AV-8EKHJS for ₹500 at 12:00 PM."
        return sent

    msgs = asyncio.run(_run())
    assert len(msgs) == 1
    assert msgs[0]["type"] == "Speak"
    assert msgs[0]["text"] == (
        "Doctor Priya Nair confirmed A V, eight E K H J S for five hundred rupees at twelve noon."
    )


def test_speech_normalization_performance() -> None:
    sample = (
        "Dr. Priya Nair charges ₹1,500 for RCT at 10:30 AM. "
        "Booking reference AV-8EKHJS starts at Rs. 500 excluding GST."
    )
    t0 = time.perf_counter()
    for _ in range(500):
        normalize_for_speech(sample)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms / 500.0 < 1.0  # well under 1 ms per phrase


# ---------------------------------------------------------------------------
# PART 4 — Natural Deterministic Availability Speech
# ---------------------------------------------------------------------------

def test_availability_speech_provider_and_service_combinations() -> None:
    res = {
        "status": "available",
        "date": "Tuesday, 29 December",
        "slots": [
            {"time": "10:00 AM", "provider": "Dr. Priya Nair", "service": "General Consultation"},
            {"time": "11:00 AM", "provider": "Dr. Priya Nair", "service": "Dental Cleaning"},
            {"time": "12:00 PM", "provider": "Dr. Arjun Rao", "service": "Dental Cleaning"},
        ],
    }
    spoken = render_spoken_tool_result("check_appointment_availability", res)
    assert spoken is not None
    assert "is available at a consultation" not in spoken
    assert "Dr. Priya Nair offers consultations at 10 AM and cleaning at 11 AM." in spoken
    assert "Dr. Arjun Rao offers cleaning at noon." in spoken
    assert spoken.index("10 AM") < spoken.index("11 AM") < spoken.index("noon")


# ---------------------------------------------------------------------------
# PART 5 — Repeated Unsolicited Offer Safeguard
# ---------------------------------------------------------------------------

def test_strip_repeated_unsolicited_offer() -> None:
    prev = "A consultation costs INR 500. Would you like me to check the next available appointment for your friend?"
    curr = "The fee is examination only and excludes treatment. Would you like me to check the next available appointment for your friend?"
    cleaned, stripped = strip_repeated_unsolicited_offer(curr, prev, user_text="Does that include treatment?")
    assert stripped is True
    assert cleaned == "The fee is examination only and excludes treatment."

    # Never strip when user asked about appointments/booking.
    kept, stripped2 = strip_repeated_unsolicited_offer(curr, prev, user_text="Can I book an appointment?")
    assert stripped2 is False
    assert kept == curr


# ---------------------------------------------------------------------------
# PART 6 — Local Missing-Name Short-Circuit
# ---------------------------------------------------------------------------

def test_local_missing_name_short_circuits_before_db() -> None:
    mem = _make_memory()
    slot = _sample_slot()
    mem.set_recent_slots([slot])
    mem.set_presented_slots([slot], complete=True, intended=True)
    mem.beneficiary_candidate = "other"
    mem.patient_relationship = "friend"
    mem.patient_candidate = None

    t0 = time.perf_counter()
    chosen, err = resolve_local_prepare_booking(
        PrepareAppointmentBookingInput(slot_option=1),
        mem,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert chosen is None
    assert err is not None
    assert err["status"] == "missing_customer_name"
    assert err["message"] == "What is your friend's full name?"
    assert elapsed_ms < 50.0


# ---------------------------------------------------------------------------
# PART 8 — Exact Live Conversation Replays (Mocked Providers)
# ---------------------------------------------------------------------------

def _build_replay_processor(
    *,
    cancel_enabled: bool,
    mem: SessionToolMemory,
    metrics: SessionMetrics,
) -> tuple[_PreLLMEventProcessor, list[str], MagicMock]:
    spoken: list[str] = []
    enabled = {"check_appointment_availability", "prepare_appointment_booking", "book_appointment"}
    if cancel_enabled:
        enabled.add("cancel_appointment")

    tool_exec = MagicMock(spec=ToolExecutor)
    tool_exec.memory = mem
    tool_exec.enabled_tools = enabled

    async def _exec_llm_tool(**kwargs: Any) -> dict[str, Any]:
        if kwargs["tool_name"] == "cancel_appointment":
            target = mem.active_committed_bookings()[0]
            prop = mem.create_pending_cancellation(
                originating_turn_id=kwargs["turn_id"],
                appointment_id=target["appointment_id"],
                booking_reference=target["booking_reference"],
                slot_id=target["slot_id"],
                provider_name=target["provider_name"],
                service_name=target["service_name"],
                customer_name=target["customer_name"],
                local_date=target["local_date"],
                local_time=target["local_time"],
                starts_at_iso=target["starts_at_iso"],
            )
            return {
                "status": "cancellation_confirmation_required",
                "confirmation_prompt": prop.summary_sentence(),
                "confirmation": prop.to_event_payload(),
            }
        return {"status": "unavailable"}

    cancel_commits = 0

    async def _exec_cancel(**kwargs: Any) -> dict[str, Any]:
        nonlocal cancel_commits
        cxl = mem.active_cancellation()
        assert cxl is not None
        ok, reason = cxl.can_confirm(expected_revision=kwargs.get("expected_revision"))
        if not ok:
            return {"status": reason or "confirmation_not_delivered", "message": "Please wait."}
        cxl.state = "completed"
        cancel_commits += 1
        mem.mark_committed_booking_cancelled(cxl.booking_reference)
        metrics.log_event(
            "cancellation_execution_started",
            turn_id=kwargs["turn_id"],
            generation_id=kwargs["generation_id"],
        )
        metrics.log_event(
            "cancellation_execution_completed",
            turn_id=kwargs["turn_id"],
            generation_id=kwargs["generation_id"],
            outcome="cancelled",
        )
        metrics.log_event(
            "cancellation_committed",
            turn_id=kwargs["turn_id"],
            generation_id=kwargs["generation_id"],
            booking_reference=cxl.booking_reference,
        )
        return {
            "status": "cancelled",
            "booking_reference": cxl.booking_reference,
            "message": f"Your appointment has been cancelled. The reference was {cxl.booking_reference}.",
        }

    tool_exec.execute_llm_tool = AsyncMock(side_effect=_exec_llm_tool)
    tool_exec.execute_confirmed_cancellation = AsyncMock(side_effect=_exec_cancel)
    tool_exec.cancel_commits = lambda: cancel_commits  # type: ignore[attr-defined]

    ctx = LLMContext(messages=[{"role": "system", "content": "You are a helpful dental assistant."}])
    agent_cfg = AgentConfig(
        agent_id=mem.agent_id,
        organization_id=mem.organization_id,
        name="Sarah",
        system_prompt="You are Sarah.",
        greeting_message="Hello!",
        voice_id="aura-2-vesta-en",
    )
    proc = _PreLLMEventProcessor(
        session_id=mem.session_id,
        session_metrics=metrics,
        context=ctx,
        agent_config=agent_cfg,
        tool_executor=tool_exec,
        enabled_tools=enabled,
        has_ready_documents=True,
    )
    proc.push_frame = AsyncMock()  # type: ignore[method-assign]

    async def _speak(turn_id: int, generation_id: int, text: str) -> None:
        spoken.append(normalize_for_speech(text))
        cxl = mem.active_cancellation()
        if cxl is not None and cxl.summary_playback_state == "queued":
            cxl.mark_summary_tx_completed(generation_id)
            cxl.mark_summary_playback_verified(generation_id, session_id=mem.session_id)

    proc._speak_direct = AsyncMock(side_effect=_speak)  # type: ignore[method-assign]
    return proc, spoken, tool_exec


def _send_turn(proc: _PreLLMEventProcessor, text: str) -> None:
    msg = {"role": "user", "content": text}
    proc._context.add_message(msg)
    frame = LLMContextFrame(context=proc._context)
    asyncio.run(proc.process_frame(frame, FrameDirection.DOWNSTREAM))


def test_replay_session_1_cancel_disabled() -> None:
    metrics, events = _make_metrics("sess_replay_1")
    mem = _make_memory("sess_replay_1")
    slot = _sample_slot()
    mem.record_committed_booking(
        {
            "appointment_id": str(uuid.uuid4()),
            "booking_reference": "AV-BLKG9Y",
            "slot_id": slot.slot_id,
            "provider_name": slot.provider_name,
            "service_name": slot.service_name,
            "customer_name": "Ashis",
            "local_date": slot.local_date,
            "local_time": slot.local_time,
            "starts_at_iso": slot.starts_at.isoformat(),
            "status": "booked",
        }
    )
    proc, spoken, tool_exec = _build_replay_processor(cancel_enabled=False, mem=mem, metrics=metrics)
    _send_turn(proc, "Cancel it.")
    assert "can't cancel appointments here" in spoken[-1].lower()
    assert tool_exec.cancel_commits() == 0
    assert any(e["event"] == "cancellation_requested" for e in events)


@pytest.mark.parametrize("approval_phrase", ["Yes, cancel it.", "Yes, bro, cancel it."])
def test_replay_session_2_cancel_approved_commits_once(approval_phrase: str) -> None:
    metrics, events = _make_metrics("sess_replay_2")
    mem = _make_memory("sess_replay_2")
    slot = _sample_slot()
    mem.record_committed_booking(
        {
            "appointment_id": str(uuid.uuid4()),
            "booking_reference": "AV-8EKHJS",
            "slot_id": slot.slot_id,
            "provider_name": slot.provider_name,
            "service_name": slot.service_name,
            "customer_name": "Ashis",
            "local_date": slot.local_date,
            "local_time": slot.local_time,
            "starts_at_iso": slot.starts_at.isoformat(),
            "status": "booked",
        }
    )
    proc, spoken, tool_exec = _build_replay_processor(cancel_enabled=True, mem=mem, metrics=metrics)

    _send_turn(proc, "Cancel it.")
    assert mem.active_cancellation() is not None
    assert "Doctor Priya Nair" in spoken[-1]

    _send_turn(proc, approval_phrase)
    assert tool_exec.cancel_commits() == 1
    assert mem.active_committed_bookings() == []
    assert "A V, eight E K H J S" in spoken[-1]
    assert any(e["event"] == "cancellation_committed" for e in events)
    assert not any(e["event"] == "cancellation_declined" for e in events)
    # Check sanitized telemetry does not leak raw transcript or patient name.
    rec_events = [e for e in events if e["event"] == "cancellation_approval_received"]
    assert len(rec_events) == 1
    assert rec_events[0]["approval_action"] == "cancel_appointment"
    assert rec_events[0]["approval_intent"] == "APPROVE"
    assert rec_events[0]["approval_playback_verified"] is True
    assert "Ashis" not in json.dumps(rec_events[0])
    assert approval_phrase not in json.dumps(rec_events[0])

    # Repeated cancellation request must not commit a second time.
    _send_turn(proc, "Cancel it.")
    assert tool_exec.cancel_commits() == 1


def test_replay_cancel_decline_ambiguous_early_and_interrupted() -> None:
    metrics, events = _make_metrics("sess_replay_edge")
    mem = _make_memory("sess_replay_edge")
    slot = _sample_slot()
    mem.record_committed_booking(
        {
            "appointment_id": str(uuid.uuid4()),
            "booking_reference": "AV-8EKHJS",
            "slot_id": slot.slot_id,
            "provider_name": slot.provider_name,
            "service_name": slot.service_name,
            "customer_name": "Ashis",
            "local_date": slot.local_date,
            "local_time": slot.local_time,
            "starts_at_iso": slot.starts_at.isoformat(),
            "status": "booked",
        }
    )
    proc, spoken, tool_exec = _build_replay_processor(cancel_enabled=True, mem=mem, metrics=metrics)

    # Decline keeps booking confirmed.
    _send_turn(proc, "Cancel it.")
    _send_turn(proc, "No, keep it.")
    assert tool_exec.cancel_commits() == 0
    assert len(mem.active_committed_bookings()) == 1
    assert "remains confirmed" in spoken[-1].lower()

    # Ambiguous phrasing ("Yes, can say it.") asks bounded clarification.
    _send_turn(proc, "Cancel it.")
    _send_turn(proc, "Yes, can say it.")
    assert tool_exec.cancel_commits() == 0
    assert spoken[-1] == "Should I cancel the appointment or keep it?"

    # Early affirmative before playback verified is blocked.
    cxl = mem.active_cancellation()
    assert cxl is not None
    cxl.summary_delivered = False
    cxl.summary_playback_state = "queued"
    _send_turn(proc, "Yes, cancel it.")
    assert tool_exec.cancel_commits() == 0
    assert any(e["event"] == "cancellation_approval_rejected" for e in events)


# ---------------------------------------------------------------------------
# PART 1 (M7.4.3.2 stabilization) — Spoken Word Limit (<= 30 normalized)
# ---------------------------------------------------------------------------

def test_availability_speech_respects_30_word_normalized_limit() -> None:
    from app.tools.spoken import MAX_ORDINARY_SPOKEN_WORDS

    cases = [
        # 1 slot, long provider name & service
        {
            "status": "available",
            "date": "Tuesday, 29 December",
            "slots": [
                {"time": "10:30 AM", "provider": "Dr. Venkataraman Subramanian", "service": "Root Canal Consultation"},
            ],
        },
        # 2 slots, long provider names & different services
        {
            "status": "available",
            "date": "Tuesday, 29 December",
            "slots": [
                {"time": "10:30 AM", "provider": "Dr. Venkataraman Subramanian", "service": "Root Canal Consultation"},
                {"time": "11:45 AM", "provider": "Dr. Balasubramanian Iyer", "service": "Dental Cleaning"},
            ],
        },
        # 3 slots, long provider names & different services -> drops to fewer slots if needed
        {
            "status": "available",
            "date": "Tuesday, 29 December",
            "slots": [
                {"time": "10:30 AM", "provider": "Dr. Venkataraman Subramanian", "service": "Root Canal Consultation"},
                {"time": "11:45 AM", "provider": "Dr. Balasubramanian Iyer", "service": "Dental Cleaning"},
                {"time": "2:15 PM", "provider": "Dr. Narayanaswamy Krishnan", "service": "General Consultation"},
            ],
        },
        # 3 slots, same service, different providers on same date -> drops to 2 slots <= 30 words
        {
            "status": "available",
            "date": "Tuesday, 29 December",
            "slots": [
                {"time": "3:30 PM", "provider": "Dr. Arjun Rao", "service": "General Consultation"},
                {"time": "4:30 PM", "provider": "Dr. Priya Nair", "service": "General Consultation"},
                {"time": "5:30 PM", "provider": "Dr. Arjun Rao", "service": "General Consultation"},
            ],
        },
    ]

    for payload in cases:
        spoken = render_spoken_tool_result("check_appointment_availability", payload)
        assert spoken is not None
        norm_words = len(normalize_for_speech(spoken).split())
        assert norm_words <= MAX_ORDINARY_SPOKEN_WORDS, f"Expected <=30 words, got {norm_words}: {spoken!r}"
        # Chronological first slot always retained.
        first_time = payload["slots"][0]["time"].replace(":00 ", " ")
        assert first_time in spoken
        # If truncated below len(slots), offer more options.
        all_times_present = all(
            (s["time"].replace(":00 ", " ") in spoken or (s["time"] == "12:00 PM" and "noon" in spoken))
            for s in payload["slots"]
        )
        if not all_times_present:
            assert "more" in spoken.lower()

    # Safety exception: booking approval prompt with material details is NOT truncated.
    long_prompt = (
        "Shall I confirm your Root Canal Consultation for Mustaq Ahmed with "
        "Dr. Venkataraman Subramanian on Tuesday, 29 December at 10:30 AM, "
        "estimated at INR 4,500 excluding GST and crown charges?"
    )
    rendered_approval = render_spoken_tool_result(
        "prepare_appointment_booking",
        {"status": "confirmation_required", "confirmation_prompt": long_prompt},
    )
    assert rendered_approval == long_prompt


# ---------------------------------------------------------------------------
# PART 2 (M7.4.3.2 stabilization) — Pre-TTS Repeated Offer Suppression
# ---------------------------------------------------------------------------

def test_outbound_processor_suppresses_repeated_offer_before_tts() -> None:
    from pipecat.clocks.system_clock import SystemClock
    from pipecat.frames.frames import (
        InterruptionFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
    )
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
    from pipecat.utils.asyncio.task_manager import TaskManager
    from app.voice.pipeline import _OutboundEventProcessor
    from types import SimpleNamespace

    async def _run_case(
        tokens: list[str],
        *,
        prev_assistant: str,
        user_text: str,
        interrupt_after: int | None = None,
    ) -> tuple[str, str, list[dict[str, Any]]]:
        metrics, events = _make_metrics("sess_pre_tts")
        ts = SimpleNamespace(last_assistant_text=prev_assistant, last_assistant_asked_question=False)
        ctx = LLMContext(messages=[])
        t_id = metrics.mark_final_transcript()
        user_msg = {"role": "user", "content": user_text}
        ctx.add_message(user_msg)
        rec = metrics.start_generation(turn_id=t_id, user_message_ref=user_msg)
        metrics.mark_llm_request_started(rec.generation_id)

        task_manager = TaskManager()
        proc = _OutboundEventProcessor(
            session_id="sess_pre_tts",
            session_metrics=metrics,
            context=ctx,
            turnsense_state=ts,
        )
        await proc.setup(
            FrameProcessorSetup(
                clock=SystemClock(),
                task_manager=task_manager,
                pipeline_worker=None,  # type: ignore[arg-type]
            )
        )
        tts_received: list[str] = []
        final_transcript = ""

        async def _capture(frame: Any, _dir: Any = None) -> None:
            nonlocal final_transcript
            if isinstance(frame, LLMTextFrame) and frame.text:
                tts_received.append(frame.text)
            elif hasattr(frame, "message") and isinstance(frame.message, dict):
                if frame.message.get("type") == "transcript" and frame.message.get("is_final"):
                    final_transcript = str(frame.message.get("text") or "")

        proc.push_frame = _capture  # type: ignore[method-assign]

        def _tag(f: Any) -> Any:
            f.metadata = {"turn_id": t_id, "generation_id": rec.generation_id}
            return f

        try:
            await proc.process_frame(_tag(LLMFullResponseStartFrame()), FrameDirection.DOWNSTREAM)
            for idx, tok in enumerate(tokens):
                await proc.process_frame(_tag(LLMTextFrame(text=tok)), FrameDirection.DOWNSTREAM)
                if interrupt_after is not None and idx == interrupt_after:
                    rec.state = "interrupted"
                    await proc.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
                    break
            await proc.process_frame(_tag(LLMFullResponseEndFrame()), FrameDirection.DOWNSTREAM)
        finally:
            await proc.cleanup()
        return "".join(tts_received).strip(), final_transcript, events

    prev = "A consultation costs INR 500. Would you like me to check the next available appointment for your friend?"

    # 1. Fragmented streaming tokens with repeated unsolicited offer -> TTS & transcript BOTH omit it.
    tts_text, final_tx, events = asyncio.run(
        _run_case(
            [
                "The fee is ", "examination only.", " Would ", "you like ",
                "me to check ", "the next available ", "appointment for your friend?",
            ],
            prev_assistant=prev,
            user_text="Does that include treatment?",
        )
    )
    assert tts_text == "The fee is examination only."
    assert final_tx == "The fee is examination only."
    assert any(e["event"] == "repeated_offer_suppressed" for e in events)

    # 2. Normal response without repeated offer -> streams cleanly & matches transcript.
    tts_ok, final_ok, events_ok = asyncio.run(
        _run_case(
            ["The fee is ", "examination only. ", "Treatment is billed separately."],
            prev_assistant=prev,
            user_text="Does that include treatment?",
        )
    )
    assert tts_ok == "The fee is examination only. Treatment is billed separately."
    assert final_ok == tts_ok
    assert not any(e["event"] == "repeated_offer_suppressed" for e in events_ok)

    # 3. User-requested booking follow-up -> offer preserved in both TTS & transcript.
    tts_req, final_req, _ = asyncio.run(
        _run_case(
            ["Sure. ", "Would you like me to check the next available appointment for your friend?"],
            prev_assistant=prev,
            user_text="Can I book an appointment?",
        )
    )
    assert "next available appointment" in tts_req
    assert final_req == tts_req

    # 4. Interruption mid-offer -> held-back offer is never sent to TTS.
    tts_int, final_int, _ = asyncio.run(
        _run_case(
            ["The fee is examination only.", " Would ", "you like me to check the next available appointment?"],
            prev_assistant=prev,
            user_text="Does that include treatment?",
            interrupt_after=1,
        )
    )
    assert "Would" not in tts_int
    assert final_int == ""
