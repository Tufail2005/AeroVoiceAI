"""Milestone 7.2.6 booking replay & sanitized Gemini HTTP 400 fixture tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    classify_confirmation_intent,
)
from app.voice.llm_provider import sanitize_messages_for_provider


def _slot(option: int, time_label: str, provider: str, offset_h: int) -> OfferedSlot:
    start = datetime(2026, 12, 28, 9, 0, tzinfo=UTC) + timedelta(hours=offset_h)
    return OfferedSlot(
        option=option,
        slot_id=f"stable-slot-{option}",
        provider_name=provider,
        service_name="Cleaning",
        starts_at=start,
        ends_at=start + timedelta(minutes=30),
        local_date="Monday, 28 December",
        local_time=time_label,
    )


def test_changed_preferences_invalidates_confirmation_summary() -> None:
    assert classify_confirmation_intent("Yes, but make it 4 PM instead.", is_final=True) == "change_details"
    assert classify_confirmation_intent("Actually change it to Friday morning.", is_final=True) == "change_details"
    assert classify_confirmation_intent("My name is spelled Ahmed, not Ahmad.", is_final=True) == "change_details"
    # Bare hesitation / question never authorizes booking.
    assert classify_confirmation_intent("Hmm, let me think", is_final=True) == "ambiguous"
    assert classify_confirmation_intent("What happens if I say yes?", is_final=True) == "ambiguous"
    assert classify_confirmation_intent("Yes, please book it.", is_final=False) == "none"


def test_no_appointment_committed_without_confirmation_or_name() -> None:
    mem = SessionToolMemory("s1", "u1", "o1", "a1")
    s1 = _slot(1, "10:00 AM", "Dr. Meera", 0)
    s2 = _slot(2, "2:00 PM", "Dr. Priya", 4)
    s3 = _slot(3, "3:30 PM", "Dr. Arjun", 5)
    mem.set_recent_slots([s1, s2, s3])
    mem.record_presented_slots_from_speech(
        "I have two slots: 2:00 PM with Dr. Priya, and 3:30 PM with Dr. Arjun.",
        complete=True,
    )
    chosen = mem.resolve_slot_option(2)
    assert chosen is not None and chosen.slot_id == "stable-slot-3"

    # Create pending confirmation with explicit customer name.
    proposal = mem.create_pending_confirmation(
        originating_turn_id=2,
        slot=chosen,
        service_name="Cleaning",
        customer_name="Tufail Ahmed",
    )
    assert proposal.state == "awaiting_confirmation"
    assert proposal.selected_slot_id == "stable-slot-3"
    # Before confirmation summary is delivered or confirmed, booking cannot be executed.
    assert proposal.summary_delivered is False
    # Ambiguous or bare-name utterances never authorize booking.
    assert classify_confirmation_intent("Okay maybe", is_final=True) != "confirm"
    assert classify_confirmation_intent("Yes, please book it.", is_final=False) == "none"
    assert proposal.state == "awaiting_confirmation"

    # Missing customer name MUST fail validation in PrepareAppointmentBookingInput.
    from app.tools.schemas import PrepareAppointmentBookingInput
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PrepareAppointmentBookingInput(slot_id=chosen.slot_id, service_name="Cleaning", customer_name="")


def test_interrupted_tool_call_history_gemini_400_sanitized() -> None:
    """Reproduces the sanitized Gemini HTTP 400 shape: interrupted assistant tool_call
    with missing tool response + unsigned tool call + empty string content."""
    sanitized_fixture = [
        {"role": "system", "content": "You are a helpful dental receptionist."},
        {"role": "user", "content": "Check availability for tomorrow."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_interrupted_1",
                    "type": "function",
                    "function": {"name": "check_appointment_availability", "arguments": '{"day":"tomorrow"}'},
                }
            ],
        },
        # User interrupted before tool response was appended!
        {"role": "user", "content": "Never mind, tell me your opening hours."},
    ]

    cleaned, diag = sanitize_messages_for_provider(
        sanitized_fixture,
        provider="gemini",
        thought_signatures={},
        target_model="gemini-3.5-flash-lite",
        thought_signature_models={},
    )
    # Must flatten orphan/unsigned tool calls so Gemini does NOT return HTTP 400.
    assert all("tool_calls" not in m for m in cleaned)
    assert all(m.get("role") != "tool" for m in cleaned)
    assert diag["unsigned_tc_converted"] >= 1 or diag["incomplete_tc_converted"] >= 1
    # Ensure user's latest turn is preserved intact.
    assert cleaned[-1]["role"] == "user"
    assert "opening hours" in cleaned[-1]["content"]
