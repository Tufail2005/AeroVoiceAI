"""Focused offline tests for Phase 7: endpointing, Gemini Live post-VAD flush, and 4-digit booking refs."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from app.rag.chunking import chunk_document
from app.rag.extraction import ExtractedBlock, ExtractedDocument
from app.rag.retrieval import (
    RetrievalResult,
    RetrievedChunk,
    _build_fts_or_query,
    assess_evidence,
    format_knowledge_context,
)
from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import SessionToolMemory
from app.tools.execution import ToolExecutor
from app.tools.schemas import get_business_tz
from app.tools.spoken import format_booking_confirmed_message, render_spoken_tool_result
from app.voice.agent_config import AgentConfig
from app.voice.pipeline import PLATFORM_VOICE_INSTRUCTIONS, compose_system_prompt
from app.voice.stt_provider import GeminiLiveSTTService
from app.voice.turnsense.endpointing import classify_endpoint, compute_adaptive_endpoint_timeout


class _FakeWebSocket:
    def __init__(self, *, fail_send: bool = False) -> None:
        self.sent: list[dict] = []
        self.closed = False
        self.fail_send = fail_send

    async def send(self, raw: str) -> None:
        if self.fail_send:
            raise RuntimeError("transient send failure")
        self.sent.append(json.loads(raw))

    async def close(self) -> None:
        self.closed = True


class _FakeMetrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def log_event(self, event: str, **kwargs) -> None:
        self.events.append((event, kwargs))


def _make_connected_gemini(
    *,
    delay_ms: int = 30,
    fail_send: bool = False,
) -> tuple[GeminiLiveSTTService, _FakeWebSocket, _FakeMetrics]:
    metrics = _FakeMetrics()
    svc = GeminiLiveSTTService(
        api_key="test-key",
        post_vad_flush_delay_ms=delay_ms,
        session_metrics=metrics,
    )
    ws = _FakeWebSocket(fail_send=fail_send)
    svc._ws = ws
    svc._connected = True
    svc._closed = False
    svc.push_frame = AsyncMock()  # type: ignore[method-assign]
    return svc, ws, metrics


def _make_executor() -> tuple[ToolExecutor, SessionToolMemory]:
    mem = SessionToolMemory(
        session_id="sess-p7-1",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
    )
    ex = ToolExecutor(
        db=None,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        enabled_tools={"check_appointment_availability", "book_appointment", "cancel_appointment"},
        memory=mem,
    )
    return ex, mem


# --- Task 1: 4-digit sequential booking references ---


@pytest.mark.asyncio
async def test_simulator_generates_sequential_4digit_refs_and_speaks_cleanly() -> None:
    sim = AppointmentSimulator()
    tz = get_business_tz("Asia/Kolkata")
    now = datetime(2027, 1, 4, 9, 0, tzinfo=tz)  # Monday morning (clinic open).
    org_id, agent_id = str(uuid.uuid4()), str(uuid.uuid4())

    slots = await sim.check_availability(
        organization_id=org_id,
        agent_id=agent_id,
        target_date=now.date(),
        now=now,
        limit=3,
    )
    assert len(slots) >= 2

    b1, err1 = await sim.book_slot(
        organization_id=org_id,
        agent_id=agent_id,
        slot_id=slots[0]["slot_id"],
        patient_name="Asha",
        session_id="s1",
        now=now,
    )
    b2, err2 = await sim.book_slot(
        organization_id=org_id,
        agent_id=agent_id,
        slot_id=slots[1]["slot_id"],
        patient_name="Vikram",
        session_id="s1",
        now=now,
    )
    assert err1 is None and b1 is not None
    assert err2 is None and b2 is not None
    assert b1["booking_reference"] == "1001"
    assert b2["booking_reference"] == "1002"

    spoken = format_booking_confirmed_message(
        booking_reference=b1["booking_reference"],
        service=b1["service"],
        doctor=b1["doctor"],
        patient_name=b1["patient_name"],
        iso_date=b1["date"],
        start_time=b1["start_time"],
    )
    assert "Your booking reference is 1001." in spoken


@pytest.mark.asyncio
async def test_cancel_resolves_exact_spaced_punctuated_and_omitted_4digit_refs() -> None:
    ex, mem = _make_executor()
    mem.record_session_booking(
        {
            "booking_reference": "1001",
            "slot_id": "slot_1",
            "session_id": mem.session_id,
            "patient_name": "Mustaq",
            "doctor": "Dr. Priya Nair",
            "service": "Dental cleaning",
            "date": "2027-01-05",
            "start_time": "10:00 AM",
            "end_time": "11:00 AM",
        }
    )

    for idx, raw_ref in enumerate(("1001", "10 01", "1001.", "10-01", ""), start=1):
        res = await ex.execute_llm_tool(
            tool_name="cancel_appointment",
            tool_call_id=f"tc-{raw_ref or 'omitted'}",
            raw_arguments={"booking_reference": raw_ref} if raw_ref else {},
            turn_id=str(idx),
        )
        assert res["status"] == "cancellation_confirmation_required", raw_ref
        assert res["confirmation"]["booking_reference"] == "1001"

    # Unknown / cross-session / truncated numeric references must be rejected.
    for idx, bad_ref in enumerate(("1002", "9999", "10"), start=10):
        res = await ex.execute_llm_tool(
            tool_name="cancel_appointment",
            tool_call_id=f"tc-bad-{bad_ref}",
            raw_arguments={"booking_reference": bad_ref},
            turn_id=str(idx),
        )
        assert res["status"] == "unauthorized_target", bad_ref


# --- Task 2: Gemini Live STT post-VAD finalization nudge ---


@pytest.mark.asyncio
async def test_gemini_post_vad_flush_fires_once_when_no_final_arrives() -> None:
    svc, ws, metrics = _make_connected_gemini(delay_ms=25)
    svc._last_interim_text = "Yes"
    svc._active_utterance_open = True

    svc.notify_vad_stopped(turn_id=7)
    # Duplicate stop before flush should debounce, not double-send.
    svc.notify_vad_stopped(turn_id=7)
    await asyncio.sleep(0.08)

    assert ws.sent == [{"realtimeInput": {"audioStreamEnd": True}}]
    assert not ws.closed
    flush_events = [e for e in metrics.events if e[0] == "stt_post_vad_flush_sent"]
    assert len(flush_events) == 1
    assert flush_events[0][1]["turn_id"] == 7
    assert flush_events[0][1]["has_interim"] is True

    # Calling notify_vad_stopped again in the same utterance still must not double-send.
    svc.notify_vad_stopped(turn_id=7)
    await asyncio.sleep(0.06)
    assert len(ws.sent) == 1


@pytest.mark.asyncio
async def test_gemini_post_vad_flush_cancels_on_final_transcript() -> None:
    svc, ws, metrics = _make_connected_gemini(delay_ms=50)
    svc.notify_vad_stopped(turn_id=3)
    await asyncio.sleep(0.01)

    await svc._handle_server_message(
        json.dumps({"serverContent": {"inputTranscription": {"text": "Yes."}}})
    )
    await asyncio.sleep(0.08)

    assert ws.sent == []
    assert not any(e[0] == "stt_post_vad_flush_sent" for e in metrics.events)


@pytest.mark.asyncio
async def test_gemini_post_vad_flush_cancels_when_speech_resumes() -> None:
    svc, ws, metrics = _make_connected_gemini(delay_ms=50)
    svc.notify_vad_stopped(turn_id=4)
    await asyncio.sleep(0.01)

    svc.notify_vad_started()
    await asyncio.sleep(0.08)

    assert ws.sent == []
    assert not any(e[0] == "stt_post_vad_flush_sent" for e in metrics.events)


@pytest.mark.asyncio
async def test_gemini_post_vad_flush_skips_when_no_interim() -> None:
    svc, ws, metrics = _make_connected_gemini(delay_ms=25)
    svc._last_interim_text = ""
    svc._active_utterance_open = False

    svc.notify_vad_stopped(turn_id=10)
    await asyncio.sleep(0.08)

    assert ws.sent == []
    assert not any(e[0] == "stt_post_vad_flush_sent" for e in metrics.events)
    assert svc._post_vad_flush_count == 0


@pytest.mark.asyncio
async def test_gemini_post_vad_flush_handles_send_error_gracefully() -> None:
    svc, ws, _ = _make_connected_gemini(delay_ms=20, fail_send=True)
    svc._last_interim_text = "Yes"
    svc._active_utterance_open = True
    svc.notify_vad_stopped(turn_id=5)
    await asyncio.sleep(0.06)

    assert svc.is_connected is True
    assert ws.closed is False


# --- Task 3: Post-VAD endpointing timeout tuning ---


def test_endpointing_tightens_default_and_recognizes_standalone_times() -> None:
    # Default category post-VAD hold is tightened from 600ms to 350ms.
    cat_name, _ = classify_endpoint("Mustaq", assistant_asked_question=False)
    assert cat_name == "default"
    timeout_name, _ = compute_adaptive_endpoint_timeout(
        "Mustaq", base_timeout=0.6, after_vad_stop=True
    )
    assert timeout_name == pytest.approx(0.35)

    # Standalone time selections should not wait 600ms or 1500ms.
    for phrase in ("2:00 p.m.", "9 AM", "at 10:30", "3 pm"):
        timeout_q, cat_q = compute_adaptive_endpoint_timeout(
            phrase, base_timeout=0.6, assistant_asked_question=True, after_vad_stop=True
        )
        assert cat_q == "short_answer", phrase
        assert timeout_q == pytest.approx(0.12), phrase

        timeout_s, cat_s = compute_adaptive_endpoint_timeout(
            phrase, base_timeout=0.6, assistant_asked_question=False, after_vad_stop=True
        )
        assert cat_s == "complete_statement", phrase
        assert timeout_s == pytest.approx(0.20), phrase

    # Incomplete phrases remain protective (>= 1200ms).
    timeout_inc, cat_inc = compute_adaptive_endpoint_timeout(
        "I would like to book", base_timeout=0.6, after_vad_stop=True
    )
    assert cat_inc == "incomplete_phrase"
    assert timeout_inc >= 1.2


# --- Fix 1: Reject relationship/placeholder patient_name values ---


@pytest.mark.asyncio
async def test_book_appointment_rejects_placeholder_patient_names_and_accepts_real_names() -> None:
    ex, mem = _make_executor()
    sim = ex._simulator
    tz = get_business_tz("Asia/Kolkata")
    now = datetime.now(tz=tz)
    slots = await sim.check_availability(
        organization_id=mem.organization_id,
        agent_id=mem.agent_id,
        now=now,
        limit=2,
    )
    assert slots
    mem.record_offered_slots(slots)
    slot_id = slots[0]["slot_id"]

    for idx, bad_name in enumerate(("friend", "my friend", "mother", "patient", "someone"), start=1):
        res = await ex.execute_llm_tool(
            tool_name="book_appointment",
            tool_call_id=f"tc-bad-name-{idx}",
            raw_arguments={"slot_id": slot_id, "patient_name": bad_name},
            turn_id=str(idx),
        )
        assert res["status"] == "invalid_patient_name", bad_name
        assert mem.active_confirmation() is None, bad_name
        assert render_spoken_tool_result("book_appointment", res) == "What is the patient's name?"

    for idx, real_name in enumerate(("Mustaq", "Asis Dutta"), start=10):
        res = await ex.execute_llm_tool(
            tool_name="book_appointment",
            tool_call_id=f"tc-good-name-{idx}",
            raw_arguments={"slot_id": slot_id, "patient_name": real_name},
            turn_id=str(idx),
        )
        assert res["status"] == "confirmation_required", real_name
        assert res["confirmation"]["patient_name"] == real_name
        mem.clear_pending_booking("cancelled")


# --- Fix 2: Enforce short spoken replies (< 20 words) ---


def test_compose_system_prompt_includes_under_20_word_brevity_rule() -> None:
    agent = AgentConfig(
        agent_id="a1",
        organization_id="o1",
        name="Dental Clinic Receptionist",
        system_prompt="You are a helpful dental clinic receptionist.",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )
    composed = compose_system_prompt(
        agent,
        enabled_tools={
            "search_knowledge",
            "check_appointment_availability",
            "book_appointment",
            "cancel_appointment",
        },
        timezone_name="Asia/Kolkata",
    )
    low = composed.lower()
    assert "under 20 words" in low
    assert "unrequested details" in low
    assert len(PLATFORM_VOICE_INSTRUCTIONS) <= 850
    assert len(composed) <= 2600


def test_location_fts_synonyms_and_context_pack_small_chunks() -> None:
    # 1. Location query expands FTS terms so "located" matches "directions"/"floor"/"address".
    fts_parts = _build_fts_or_query("Where it is located?")
    assert fts_parts is not None
    _, or_query = fts_parts
    terms = set(or_query.split(" | "))
    assert {"located", "address", "directions", "floor", "location"} <= terms

    # 2. Strong FTS hit on location synonym keeps evidence usable even when cosine dist > 0.52.
    chunk_loc = RetrievedChunk(
        chunk_id="c3",
        document_id="d1",
        document_title="SmileCare Dental Clinic",
        content="Second floor of Maple Court, 24 Lakeview Lane, Indiranagar. Directions beside courtyard pharmacy.",
        page_start=1,
        page_end=1,
        section_title=None,
        chunk_type="text",
        numerical_status="not_applicable",
        semantic_distance=0.546,
        fts_rank=0.70,
        rrf_score=0.0257,
        source_label="S1",
        chunk_index=3,
    )
    assert assess_evidence([chunk_loc], query="Where it is located?", semantic_available=True) == "weak"

    # 3. An oversized prose chunk must not break before a smaller table_row chunk fits max_chars.
    big_a = RetrievedChunk(
        chunk_id="c4",
        document_id="d1",
        document_title="SmileCare Dental Clinic",
        content="A" * 1600,
        page_start=1,
        page_end=1,
        section_title=None,
        chunk_type="text",
        numerical_status="not_applicable",
        source_label="S1",
        chunk_index=4,
    )
    big_b = RetrievedChunk(
        chunk_id="c3",
        document_id="d1",
        document_title="SmileCare Dental Clinic",
        content="B" * 1600,
        page_start=1,
        page_end=1,
        section_title=None,
        chunk_type="text",
        numerical_status="not_applicable",
        source_label="S2",
        chunk_index=3,
    )
    small_fee = RetrievedChunk(
        chunk_id="c6",
        document_id="d1",
        document_title="SmileCare Dental Clinic",
        content="Service: Dental consultation | Fee: INR 500",
        page_start=2,
        page_end=2,
        section_title="Services and fees",
        chunk_type="table_row",
        numerical_status="not_applicable",
        source_label="S3",
        chunk_index=6,
    )
    ctx = format_knowledge_context(
        RetrievalResult(status="weak", chunks=[big_a, big_b, small_fee]),
        max_chars=3200,
    )
    assert "INR 500" in ctx


def test_prose_splits_on_qna_and_title_subheadings_without_merging() -> None:
    doc = ExtractedDocument(
        title="SmileCare Dental Clinic",
        page_count=1,
        raw_text_by_page={1: ""},
        blocks=[
            ExtractedBlock(
                block_type="paragraph",
                page_number=1,
                extraction_method="pdfplumber",
                text=(
                    "Where is the clinic?\n"
                    "SmileCare Dental Clinic is on the second floor of Maple Court, 24 Lakeview Lane, Indiranagar.\n"
                    "Enter beside the courtyard pharmacy. Two visitor parking spaces are available behind the building.\n"
                    "Can I come in today?\n"
                    "Walk-ins are welcome during reception hours, but a visit depends on availability.\n"
                    "Check the live calendar for same-day appointments.\n"
                    "What should I bring?\n"
                    "New patients should arrive 15 minutes early to register with a photo ID.\n"
                    "How do I reach reception?\n"
                    "For general enquiries, email reception@smilecare.example.\n"
                    "Reschedule or cancel\n"
                    "Changes are free with at least 24 hours notice. Confirm the requested change before submitting."
                ),
            ),
        ],
    )
    chunks = chunk_document(doc)
    assert len(chunks) == 5
    assert [c.section_title for c in chunks] == [
        "Where is the clinic?",
        "Can I come in today?",
        "What should I bring?",
        "How do I reach reception?",
        "Reschedule or cancel",
    ]
    assert all(c.chunk_type == "text" for c in chunks)
    assert all(len(c.content) <= 750 for c in chunks)
    assert "Maple Court" in chunks[0].content
    assert "Can I come in today?" not in chunks[0].content
