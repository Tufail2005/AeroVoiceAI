"""Milestone 7.4.3.5 tests: Authoritative Booking State, Context Preservation & Slot Resolution."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from app.rag.retrieval import RetrievedChunk, select_adaptive_context
from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    detect_beneficiary_from_utterance,
)
from app.tools.dental import resolve_local_prepare_booking
from app.tools.schemas import PrepareAppointmentBookingInput
from app.voice.metrics import SessionMetrics
from app.voice.routing import route_utterance

IST = timezone(timedelta(hours=5, minutes=30))


def _make_memory(*, phone_required: bool = False) -> SessionToolMemory:
    return SessionToolMemory(
        session_id="7a0d469dd00a4e91a0191a0d1d92bcdc",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
        phone_required=phone_required,
    )


def _live_slots() -> list[OfferedSlot]:
    """Exact three presented slots from session 7a0d469dd00a4e91a0191a0d1d92bcdc."""
    return [
        OfferedSlot(
            option=1,
            slot_id="slot-priya-11",
            provider_name="Dr. Priya Nair",
            service_name="Dental cleaning",
            starts_at=datetime(2026, 12, 30, 11, 0, tzinfo=IST),
            ends_at=datetime(2026, 12, 30, 11, 30, tzinfo=IST),
            local_date="Wednesday, 30 December",
            local_time="11:00 AM",
        ),
        OfferedSlot(
            option=2,
            slot_id="slot-priya-14",
            provider_name="Dr. Priya Nair",
            service_name="General consultation",
            starts_at=datetime(2026, 12, 30, 14, 0, tzinfo=IST),
            ends_at=datetime(2026, 12, 30, 14, 30, tzinfo=IST),
            local_date="Wednesday, 30 December",
            local_time="2:00 PM",
        ),
        OfferedSlot(
            option=3,
            slot_id="slot-arjun-1530",
            provider_name="Dr. Arjun Rao",
            service_name="General consultation",
            starts_at=datetime(2026, 12, 30, 15, 30, tzinfo=IST),
            ends_at=datetime(2026, 12, 30, 16, 0, tzinfo=IST),
            local_date="Wednesday, 30 December",
            local_time="3:30 PM",
        ),
    ]


def _seed_presented(mem: SessionToolMemory, slots: list[OfferedSlot] | None = None) -> list[OfferedSlot]:
    pool = slots or _live_slots()
    mem.update_constraints(
        requested_date="2026-12-30",
        requested_date_source="user_explicit",
        requested_date_text="Wednesday, 30 December",
    )
    mem.set_recent_slots(pool)
    mem.set_presented_slots(pool, complete=True, intended=True)
    return pool


# ---------------------------------------------------------------------------
# Part 11: Deterministic Slot Resolution Matrix (1-6, 15, 24)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance,expected_slot_id",
    [
        ("Dr. Arjun.", "slot-arjun-1530"),
        ("Arjun.", "slot-arjun-1530"),
        ("Doctor Arjun Rao.", "slot-arjun-1530"),
        ("Arjun Rao.", "slot-arjun-1530"),
        ("The third one.", "slot-arjun-1530"),
        ("The last one.", "slot-arjun-1530"),
        ("Three thirty.", "slot-arjun-1530"),
        ("3:30 PM.", "slot-arjun-1530"),
        ("Doctor Arjun at three thirty.", "slot-arjun-1530"),
        ("The consultation with Priya.", "slot-priya-14"),
        ("Priya at two.", "slot-priya-14"),
        ("General consultation at 2 PM.", "slot-priya-14"),
        ("I'll take the later one.", "slot-arjun-1530"),
        ("The second doctor.", "slot-priya-14"),
    ],
)
def test_deterministic_slot_resolution_variants(utterance: str, expected_slot_id: str) -> None:
    mem = _make_memory()
    _seed_presented(mem)
    res = mem.resolve_slot_selection(utterance)
    assert res.status == "resolved", f"{utterance!r} -> {res}"
    assert res.slot is not None
    assert res.slot.slot_id == expected_slot_id


def test_multiple_slots_same_doctor_clarifies_matching_only() -> None:
    mem = _make_memory()
    _seed_presented(mem)
    res = mem.resolve_slot_selection("Dr. Priya.")
    assert res.status == "ambiguous"
    assert [s.slot_id for s in res.candidates] == ["slot-priya-11", "slot-priya-14"]

    mem.clarification_candidate_slot_ids = [s.slot_id for s in res.candidates]
    mem.transition_workflow("awaiting_slot_clarification", reason="multiple_matching_slots")
    assert mem.awaiting_field == "slot_clarification"

    # Follow-up narrows to the single matching candidate.
    follow = mem.resolve_slot_selection("the consultation")
    assert follow.status == "resolved"
    assert follow.slot is not None and follow.slot.slot_id == "slot-priya-14"


def test_affirmative_after_unambiguous_clarification_resolves_candidate() -> None:
    mem = _make_memory()
    _seed_presented(mem)
    mem.clarification_candidate_slot_ids = ["slot-arjun-1530"]
    mem.transition_workflow("awaiting_slot_clarification", reason="single_candidate_check")
    res = mem.resolve_slot_selection("Yes")
    assert res.status == "resolved"
    assert res.slot is not None and res.slot.slot_id == "slot-arjun-1530"
    assert res.source == "clarification_affirmative"


def test_demonstrative_resolves_single_or_selected_slot() -> None:
    mem = _make_memory()
    slots = _seed_presented(mem)
    mem.select_slot(slots[2])
    for phrase in ("That one.", "Yes, that slot."):
        res = mem.resolve_slot_selection(phrase)
        assert res.status == "resolved"
        assert res.slot is not None and res.slot.slot_id == "slot-arjun-1530"


def test_resolution_never_defaults_to_first_raw_slot() -> None:
    mem = _make_memory()
    _seed_presented(mem)
    res = mem.resolve_slot_selection("Dr. Unknown at 5 PM")
    assert res.status in ("not_found", "none")
    assert res.slot is None


def test_interrupted_presentation_blocks_last_ordinal() -> None:
    mem = _make_memory()
    slots = _live_slots()
    mem.set_recent_slots(slots)
    mem.set_presented_slots(slots[:2], complete=False, intended=True)
    res = mem.resolve_slot_selection("the last one")
    assert res.status == "interrupted_partial"
    assert res.slot is None


def test_conflicting_llm_ordinal_does_not_override_selected_slot() -> None:
    mem = _make_memory()
    slots = _seed_presented(mem)
    mem.select_slot(slots[2])  # Dr. Arjun 3:30 PM
    mem.beneficiary = "other"
    mem.record_patient_name("Ashis Dutta", source="current_session_patient_statement", verified=True)

    # LLM erroneously passes slot_option=1 (11 AM cleaning).
    args = PrepareAppointmentBookingInput(slot_option=1, customer_name="Ashis Dutta")
    chosen, err = resolve_local_prepare_booking(args, mem)
    assert err is None
    assert chosen is not None
    assert chosen.slot_id == "slot-arjun-1530"


# ---------------------------------------------------------------------------
# Exact live replay of session 7a0d469dd00a4e91a0191a0d1d92bcdc
# ---------------------------------------------------------------------------


def test_exact_live_conversation_replay_preserves_slot_date_and_patient() -> None:
    mem = _make_memory(phone_required=False)
    slots = _seed_presented(mem)
    assert mem.workflow_state == "awaiting_slot"
    assert mem.requested_date == "2026-12-30"

    # User: "My friend is experiencing toothache."
    b_kind, b_name = detect_beneficiary_from_utterance("My friend is experiencing toothache.")
    assert b_kind == "other"
    assert b_name is None
    mem.beneficiary = "other"
    mem.patient_relationship = "friend"
    mem.caller_mentioned_symptom = True

    # User: "Dr. Arjun." -> immediately selects 3:30 PM slot & advances out of awaiting_slot.
    res = mem.resolve_slot_selection("Dr. Arjun.")
    assert res.status == "resolved" and res.slot is not None
    mem.select_slot(res.slot)
    assert mem.selected_slot_id == "slot-arjun-1530"
    assert mem.selected_provider_name == "Dr. Arjun Rao"
    assert mem.selected_service_name == "General consultation"
    assert mem.workflow_state == "awaiting_customer_name"
    assert mem.awaiting_field == "customer_name"
    assert mem.requested_date == "2026-12-30"

    # User: "Yes, book a book for my friend Ashis Dutta."
    b_kind2, b_name2 = detect_beneficiary_from_utterance("Yes, book a book for my friend Ashis Dutta.")
    assert b_kind2 == "other"
    assert b_name2 == "Ashis Dutta"
    mem.record_patient_name(b_name2, source="current_session_patient_statement", verified=True)  # exact spelling preserved (no Ashis -> Ashish)
    assert mem.patient_name == "Ashis Dutta"
    assert mem.missing_required_fields() == []

    # Even if LLM calls prepare_appointment_booking with slot_option=1, slot stays Arjun 3:30 PM
    # and no redundant phone/name prompt is triggered.
    chosen, err = resolve_local_prepare_booking(
        PrepareAppointmentBookingInput(slot_option=1),
        mem,
    )
    assert err is None
    assert chosen is not None and chosen.slot_id == "slot-arjun-1530"
    assert mem.patient_name == "Ashis Dutta"
    assert mem.requested_date == "2026-12-30"

    # Service correction preserves requested_date (December 30) and patient.
    changed, preserved = mem.update_constraints(requested_service="General consultation")
    assert "requested_service" in changed
    assert preserved >= 1
    assert mem.requested_date == "2026-12-30"
    assert mem.patient_name == "Ashis Dutta"
    assert mem.selected_slot_id == "slot-arjun-1530"

    # Final booking proposal requires exactly ONE approval.
    cfm = mem.create_pending_confirmation(
        originating_turn_id=10,
        slot=slots[2],
        service_name="General consultation",
        customer_name="Ashis Dutta",
    )
    assert mem.workflow_state == "awaiting_booking_approval"
    assert cfm.customer_name == "Ashis Dutta"
    assert cfm.local_date == "Wednesday, 30 December"
    assert cfm.local_time == "3:30 PM"


# ---------------------------------------------------------------------------
# Field-level updates, patient identity, phone, independent booking
# ---------------------------------------------------------------------------


def test_field_level_corrections_preserve_unrelated_constraints() -> None:
    mem = _make_memory()
    slots = _seed_presented(mem)
    mem.beneficiary = "other"
    mem.record_patient_name("Ashis Dutta", source="current_session_patient_statement", verified=True)
    mem.caller_name = "Rahul"
    mem.select_slot(slots[2])

    # Provider correction preserves patient & date.
    mem.update_constraints(preferred_provider="Dr. Priya Nair")
    assert mem.requested_date == "2026-12-30"
    assert mem.patient_name == "Ashis Dutta"
    assert mem.caller_name == "Rahul"

    # Service correction invalidates pending approval but keeps date & patient.
    mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=slots[2],
        service_name="General consultation",
        customer_name="Ashis Dutta",
    )
    changed, _ = mem.update_constraints(requested_service="Dental cleaning")
    assert "requested_service" in changed
    assert mem.active_confirmation() is None
    assert mem.requested_date == "2026-12-30"
    assert mem.patient_name == "Ashis Dutta"


def test_independent_new_booking_clears_stale_constraints() -> None:
    mem = _make_memory()
    slots = _seed_presented(mem)
    mem.beneficiary = "other"
    mem.record_patient_name("Ashis Dutta", source="current_session_patient_statement", verified=True)
    mem.select_slot(slots[2])

    mem.start_independent_booking()
    assert mem.workflow_state == "awaiting_date"
    assert mem.requested_date is None
    assert mem.selected_slot_id is None
    assert mem.patient_name is None
    assert mem.beneficiary == "unknown"


def test_fragmented_phone_collection_never_triggers_ordinal_or_booking() -> None:
    mem = _make_memory(phone_required=True)
    slots = _seed_presented(mem)
    mem.select_slot(slots[2])
    mem.patient_name = "Ashis Dutta"
    mem.transition_workflow("awaiting_phone", reason="missing_required_phone")

    # Digit sequence must NOT resolve as slot ordinal.
    assert mem.resolve_slot_selection("1 2 3 4 5 6 7 8").status == "none"

    buf1, ok1 = mem.append_phone_digits("1 2 3 4 5 6 7 8")
    assert buf1 == "12345678"
    assert ok1 is False
    assert mem.validated_phone is None

    buf2, ok2 = mem.append_phone_digits("9")
    assert buf2 == "123456789"
    assert ok2 is False
    assert mem.validated_phone is None
    assert mem.selected_slot_id == "slot-arjun-1530"

    buf3, ok3 = mem.append_phone_digits("zero")
    assert buf3 == "1234567890"
    assert ok3 is True
    assert mem.validated_phone == "1234567890"


def test_optional_phone_not_requested_by_default() -> None:
    mem = _make_memory()
    assert mem.phone_required is False
    slots = _seed_presented(mem)
    mem.select_slot(slots[2])
    mem.patient_name = "Ashis Dutta"
    assert mem.missing_required_fields() == []


def test_patient_name_preserved_across_disfluencies_and_no_phonetic_mutation() -> None:
    kind, name = detect_beneficiary_from_utterance("Yes, book a book for my friend Ashis Dutta.")
    assert kind == "other"
    assert name == "Ashis Dutta"


def test_workflow_state_and_awaiting_field_stay_synchronized() -> None:
    mem = _make_memory()
    for state, expected_field in [
        ("idle", None),
        ("awaiting_date", "date"),
        ("awaiting_availability", "availability"),
        ("awaiting_slot", "slot"),
        ("awaiting_slot_clarification", "slot_clarification"),
        ("awaiting_service_clarification", "service_clarification"),
        ("awaiting_beneficiary", "beneficiary"),
        ("awaiting_customer_name", "customer_name"),
        ("awaiting_phone", "phone"),
        ("awaiting_booking_approval", "confirmation"),
        ("executing_booking", None),
        ("booking_confirmed", None),
        ("awaiting_cancellation_approval", "confirmation"),
        ("executing_cancellation", None),
        ("cancelled", None),
    ]:
        mem.transition_workflow(state, reason="test")  # type: ignore[arg-type]
        assert mem.workflow_state == state
        assert mem.awaiting_field == expected_field


# ---------------------------------------------------------------------------
# Superseded generation ack classification & duplicate protection
# ---------------------------------------------------------------------------


def test_superseded_ack_classified_as_superseded_not_duplicate(caplog: pytest.LogCaptureFixture) -> None:
    metrics = SessionMetrics(session_id="s-ack")
    src = metrics.start_generation(turn_id=12)
    src.tts_pcm_bytes_received = 1920
    metrics.record_audio_send_succeeded(src.generation_id, 1920)
    metrics.mark_server_tx_completed(src.generation_id)

    # Supersede with deterministic tool response generation.
    metrics.start_tool_response_generation(
        turn_id=12,
        source_generation_id=src.generation_id,
        tool_call_id="tc_1",
        strategy="deterministic_direct",
    )

    with caplog.at_level("INFO", logger="app.voice.metrics"):
        accepted = metrics.acknowledge_browser_playback_completed(src.generation_id)
    assert accepted is False
    assert any(
        getattr(r, "event", None) == "playback_ack_rejected"
        and getattr(r, "reason", None) == "superseded"
        for r in caplog.records
    ) or '"reason": "superseded"' in caplog.text


# ---------------------------------------------------------------------------
# Synthetic weekly opening hours completeness (Part 10)
# ---------------------------------------------------------------------------


def test_opening_hours_preserves_weekday_saturday_and_sunday_closure() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="doc-hours",
            document_title="Clinic Hours",
            content="Opening hours: Monday to Friday, 9:00 AM to 7:00 PM.",
            chunk_type="paragraph",
            page_start=1,
            page_end=1,
            section_title="Hours",
            rrf_score=0.05,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="doc-hours",
            document_title="Clinic Hours",
            content="Saturday hours: 9:00 AM to 2:00 PM. Closed on Sundays and public holidays.",
            chunk_type="paragraph",
            page_start=1,
            page_end=1,
            section_title="Hours",
            rrf_score=0.045,
        ),
    ]
    selected_chunks, _meta = select_adaptive_context(chunks, query="What are the opening hours?", target_k=3, max_k=5)
    combined = " ".join(c.content for c in selected_chunks).lower()
    assert "monday" in combined
    assert "saturday" in combined
    assert "closed on sundays" in combined


def test_incomplete_utterance_routing_baseline() -> None:
    dec = route_utterance(
        "Yeah, look it for.",
        has_recent_slots=True,
        awaiting_field="service_clarification",
        enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
    )
    assert dec.category == "incomplete_utterance"
