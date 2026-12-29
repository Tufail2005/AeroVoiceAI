"""Milestone 7.2.6 regression tests: booking correctness, decline/400 safety,
incremental streaming TTS, single-TX RAG, FTS stop-word filtering, and voice rules.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.rag.retrieval import (
    HybridRetriever,
    RetrievedChunk,
    assess_evidence,
    search_fts_sql,
)
from app.tools.confirmation import (
    OfferedProperty,
    OfferedSlot,
    SessionToolMemory,
    is_committed_cancellation_request,
    is_unambiguous_booking_decline,
)
from app.tools.dental import format_spoken_slot_choices
from app.voice.llm_provider import (
    describe_messages_structure,
    sanitize_messages_for_provider,
)
from app.voice.metrics import GenerationRecord
from app.voice.pipeline import PLATFORM_VOICE_INSTRUCTIONS
from app.voice.streaming_tts import (
    PhraseStreamAggregator,
    StreamingDeepgramTTSService,
    find_safe_phrase_boundary,
)


def _make_slot(option: int, hour_label: str, provider: str, offset_hours: int) -> OfferedSlot:
    start = datetime(2026, 12, 28, 8, 0, tzinfo=UTC) + timedelta(hours=offset_hours)
    return OfferedSlot(
        option=option,
        slot_id=f"slot-{option}-{offset_hours}",
        provider_name=provider,
        service_name="Cleaning",
        starts_at=start,
        ends_at=start + timedelta(minutes=30),
        local_date="Monday, 28 December",
        local_time=hour_label,
    )


def _make_prop(option: int, ref: str, title: str, location: str) -> OfferedProperty:
    return OfferedProperty(
        option=option,
        property_id=f"prop-{option}",
        listing_reference=ref,
        title=title,
        city="Guwahati",
        location=location,
        bedrooms=2,
        price_inr=4500000,
        availability_status="available",
    )


# ---------------------------------------------------------------------------
# PART 1: Presented-option ordering & ordinal resolution
# ---------------------------------------------------------------------------

def test_partial_presentation_resolves_second_option_correctly() -> None:
    """Reproduces exact live session bug: 3 raw slots, 2 presented -> 'second one' = 3:30 PM."""
    mem = SessionToolMemory(
        session_id="s1",
        user_id="u1",
        organization_id="o1",
        agent_id="a1",
    )
    s1 = _make_slot(1, "10:00 AM", "Dr. Meera Sen", 0)
    s2 = _make_slot(2, "2:00 PM", "Dr. Priya Nair", 4)
    s3 = _make_slot(3, "3:30 PM", "Dr. Arjun Rao", 5)
    mem.set_recent_slots([s1, s2, s3])

    spoken = "I have two openings tomorrow: 1. 2:00 PM with Dr. Priya Nair, and 2. 3:30 PM with Dr. Arjun Rao."
    presented = mem.record_presented_slots_from_speech(spoken, complete=True)
    assert [s.slot_id for s in presented] == [s2.slot_id, s3.slot_id]

    resolved = mem.resolve_slot_option(2)
    assert resolved is not None
    assert resolved.local_time == "3:30 PM"
    assert resolved.provider_name == "Dr. Arjun Rao"
    assert resolved.slot_id == s3.slot_id

    # Must NEVER silently fall back to raw slot 3 when only 2 were presented.
    assert mem.resolve_slot_option(3) is None


def test_reordered_presentation_tracks_spoken_order() -> None:
    mem = SessionToolMemory("s1", "u1", "o1", "a1")
    s1 = _make_slot(1, "10:00 AM", "Dr. A", 0)
    s2 = _make_slot(2, "2:00 PM", "Dr. B", 4)
    mem.set_recent_slots([s1, s2])

    spoken = "You can pick 2:00 PM with Dr. B, or 10:00 AM with Dr. A."
    mem.record_presented_slots_from_speech(spoken, complete=True)
    assert mem.resolve_slot_option(1).slot_id == s2.slot_id  # type: ignore[union-attr]
    assert mem.resolve_slot_option(2).slot_id == s1.slot_id  # type: ignore[union-attr]


def test_interrupted_presentation_rejects_last_ordinal() -> None:
    mem = SessionToolMemory("s1", "u1", "o1", "a1")
    s1 = _make_slot(1, "2:00 PM", "Dr. Priya Nair", 4)
    s2 = _make_slot(2, "3:30 PM", "Dr. Arjun Rao", 5)
    mem.set_recent_slots([s1, s2])
    mem.record_presented_slots_from_speech("I have 2:00 PM with Dr. Priya Nair...", complete=False)
    assert mem.resolve_slot_option(-1) is None
    assert mem.resolve_slot_option(2) is None
    assert mem.resolve_slot_option(1).slot_id == s1.slot_id  # type: ignore[union-attr]


def test_property_presented_order_safeguard() -> None:
    mem = SessionToolMemory("s1", "u1", "o1", "a1")
    p1 = _make_prop(1, "HZ-101", "Beltola 2BHK", "Beltola")
    p2 = _make_prop(2, "HZ-102", "Zoo Road 2BHK", "Zoo Road")
    p3 = _make_prop(3, "HZ-103", "GS Road 3BHK", "GS Road")
    mem.set_recent_properties([p1, p2, p3])
    mem.record_presented_properties_from_speech(
        "Top picks: Zoo Road 2BHK and GS Road 3BHK.", complete=True
    )
    assert mem.resolve_property_option(1).listing_reference == "HZ-102"  # type: ignore[union-attr]
    assert mem.resolve_property_option(2).listing_reference == "HZ-103"  # type: ignore[union-attr]
    assert mem.resolve_property_option(3) is None


def test_format_spoken_slot_choices() -> None:
    out = format_spoken_slot_choices(
        [
            {"option": 1, "time": "2:00 PM", "provider": "Dr. Priya Nair"},
            {"option": 2, "time": "3:30 PM", "provider": "Dr. Arjun Rao"},
        ]
    )
    assert out == "1. 2:00 PM with Dr. Priya Nair 2. 3:30 PM with Dr. Arjun Rao."


# ---------------------------------------------------------------------------
# PART 2: Booking decline, committed cancellation guard & HTTP 400 sanitization
# ---------------------------------------------------------------------------

def test_booking_decline_classification_is_context_aware() -> None:
    # Bare "no" must NOT trigger decline when confirmation summary was not delivered.
    assert not is_unambiguous_booking_decline(
        "No.", is_final=True, has_active_proposal=True, has_delivered_confirmation=False
    )
    # Bare "no" DOES decline when confirmation summary was delivered.
    assert is_unambiguous_booking_decline(
        "No.", is_final=True, has_active_proposal=True, has_delivered_confirmation=True
    )
    # Explicit refusal declines even before confirmation summary is delivered.
    assert is_unambiguous_booking_decline(
        "No. I don't want to book it.",
        is_final=True,
        has_active_proposal=True,
        has_delivered_confirmation=False,
    )
    # Questions and interim transcripts never trigger decline.
    assert not is_unambiguous_booking_decline(
        "Wait, what if I don't want to book it?",
        is_final=True,
        has_active_proposal=True,
        has_delivered_confirmation=False,
    )
    assert not is_unambiguous_booking_decline(
        "I don't want to book it.",
        is_final=False,
        has_active_proposal=True,
        has_delivered_confirmation=True,
    )


def test_committed_cancellation_request_detection() -> None:
    assert is_committed_cancellation_request("Please cancel my appointment.")
    assert is_committed_cancellation_request("Cancel the confirmed booking")
    assert not is_committed_cancellation_request("I don't want to book it.")
    assert not is_committed_cancellation_request("Can I cancel my appointment?")


def test_gemini_model_mismatch_flattens_thought_sig_and_omits_empty_content() -> None:
    messages = [
        {"role": "user", "content": "Check slots tomorrow"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "check_appointment_availability", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": "sig_35"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"available"}'},
        {"role": "user", "content": "No, I don't want to book it."},
    ]
    # Failing over from gemini-3.5-flash-lite to gemini-3.1-flash-lite flattens the tool exchange.
    sanitized, diag = sanitize_messages_for_provider(
        messages,
        provider="gemini",
        thought_signatures={"call_1": "sig_35"},
        target_model="gemini-3.1-flash-lite",
        thought_signature_models={"call_1": "gemini-3.5-flash-lite"},
    )
    assert diag["unsigned_tc_converted"] == 1
    assert all("tool_calls" not in m for m in sanitized)

    # Same model keeps signed tool_call and omits empty string content.
    same_model, _ = sanitize_messages_for_provider(
        messages,
        provider="gemini",
        thought_signatures={"call_1": "sig_35"},
        target_model="gemini-3.5-flash-lite",
        thought_signature_models={"call_1": "gemini-3.5-flash-lite"},
    )
    tc_msg = next(m for m in same_model if m.get("tool_calls"))
    assert "content" not in tc_msg

    # Diagnostics never expose transcripts or tool arguments.
    struct = describe_messages_structure(same_model, has_tools=True, has_tool_choice=False)
    serialized = json.dumps(struct)
    assert "Check slots" not in serialized
    assert "don't want" not in serialized
    assert struct["thought_sig_count"] == 1
    assert struct["tool_call_ids_matched"] is True


# ---------------------------------------------------------------------------
# PART 3: Incremental streaming TTS & safe phrase splitting
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_phrase_stream_aggregator_emits_before_completion_and_preserves_tokens() -> None:
    agg = PhraseStreamAggregator(min_clause_words=5, min_clause_chars=24)
    chunks = [
        "I have two slots available tomorrow, ",
        "2:00 PM with Dr. Priya Nair ",
        "and 3:30 PM with Dr. Arjun Rao.",
    ]
    emitted: list[str] = []
    for c in chunks:
        async for a in agg.aggregate(c):
            emitted.append(a.text)
    rem = await agg.flush()
    if rem:
        emitted.append(rem.text)

    assert len(emitted) >= 2
    assert emitted[0] == "I have two slots available tomorrow,"
    # Never split "Dr. Priya Nair" or "2:00 PM" / "3:30 PM"
    assert "Dr. Priya Nair" in " ".join(emitted[1:])


def test_safe_phrase_boundary_never_splits_currency_times_phones_or_abbrevs() -> None:
    assert find_safe_phrase_boundary("Fillings start at ₹1,500 ") is None
    assert find_safe_phrase_boundary("Your time is 2:30 PM ") is None
    assert find_safe_phrase_boundary("Ask Dr. Priya ") is None
    assert find_safe_phrase_boundary("Call +91 98765, 43210 ") is None
    # Complete sentence splits cleanly.
    s = "Your name is Tufail Ahmed. "
    assert find_safe_phrase_boundary(s) == len("Your name is Tufail Ahmed.")


@pytest.mark.asyncio
async def test_phrase_aggregator_interruption_clears_buffer() -> None:
    agg = PhraseStreamAggregator()
    async for _ in agg.aggregate("One moment while I check"):
        pass
    await agg.handle_interruption()
    assert await agg.flush() is None


@pytest.mark.asyncio
async def test_streaming_deepgram_tts_flushes_per_phrase() -> None:
    sent: list[dict[str, str]] = []
    submitted: list[tuple[str, str]] = []

    class _FakeWS:
        state = None

        async def send(self, payload: str) -> None:
            sent.append(json.loads(payload))

    svc = StreamingDeepgramTTSService(
        api_key="test-key",
        flush_per_phrase=True,
        on_tts_submit=lambda cid, txt: submitted.append((cid, txt)),
    )
    svc._websocket = _FakeWS()  # type: ignore[assignment]
    svc._get_websocket = lambda: svc._websocket  # type: ignore[method-assign]

    frames = [f async for f in svc.run_tts("Hello there,", "ctx-1")]
    assert frames == [None]
    assert sent == [
        {"type": "Speak", "text": "Hello there,"},
        {"type": "Flush"},
    ]
    assert submitted == [("ctx-1", "Hello there,")]


def test_generation_record_summary_includes_streaming_metrics() -> None:
    rec = GenerationRecord(
        session_id="s1",
        turn_id=1,
        generation_id=1,
        turn_committed_at=10.0,
        llm_request_started_at=10.05,
        llm_first_token_at=10.5,
        first_speakable_text_at=10.6,
        first_tts_submission_at=10.65,
        tts_first_audio_at=10.9,
        first_audio_sent_at=10.92,
    )
    summary = rec.summary()
    assert summary["llm_first_token_ms"] == 500.0
    assert summary["first_speakable_text_ms"] == 600.0
    assert summary["first_tts_submission_ms"] == 650.0
    assert summary["first_tts_audio_ms"] == 900.0
    assert summary["first_audio_sent_ms"] == 920.0
    assert summary["first_token_to_first_audio_ms"] == 420.0
    assert summary["first_speakable_to_tts_submission_ms"] == 50.0


# ---------------------------------------------------------------------------
# PART 4 & 5: Single-TX hybrid RAG and FTS stop-word filtering
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_hybrid_retriever_uses_single_transaction() -> None:
    sessions_opened = 0

    class _FakeResult:
        def mappings(self) -> MagicMock:
            m = MagicMock()
            m.all.return_value = []
            return m

    class _FakeBegin:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeSession:
        def begin(self):
            return _FakeBegin()

        async def execute(self, *args, **kwargs):
            return _FakeResult()

        async def __aenter__(self):
            nonlocal sessions_opened
            sessions_opened += 1
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeDB:
        is_configured = True

        def session_factory(self):
            return lambda: _FakeSession()

    class _FakeEmbedder:
        async def embed_query(self, _q: str) -> list[float]:
            return [0.1] * 8

    retriever = HybridRetriever(db_manager=_FakeDB(), embedding_client=_FakeEmbedder())  # type: ignore[arg-type]
    await retriever.retrieve(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        query="What are the opening hours?",
        mode="hybrid",
    )
    assert sessions_opened == 1


@pytest.mark.asyncio
async def test_fts_sql_filters_stop_words_from_or_query() -> None:
    captured: dict[str, object] = {}

    class _FakeResult:
        def mappings(self) -> MagicMock:
            m = MagicMock()
            m.all.return_value = []
            return m

    session = AsyncMock()

    async def _exec(_sql, params):
        captured.update(params)
        return _FakeResult()

    session.execute.side_effect = _exec
    await search_fts_sql(
        session,
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        query="What is the opening hours?",
        limit=5,
    )
    assert captured["or_query"] == "opening | hours"


def test_assess_evidence_ignores_stop_words() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        document_title="Doc",
        content="This document covers general clinic billing only.",
        page_start=1,
        page_end=1,
        section_title=None,
        chunk_type="text",
        semantic_distance=0.45,
        fts_rank=0.06,
    )
    # "what", "is", "the" must not produce false overlap for "opening hours".
    status = assess_evidence(
        [chunk],
        query="What is the opening hours?",
        semantic_available=True,
    )
    assert status == "weak"


# ---------------------------------------------------------------------------
# PART 6: Natural conversation voice instructions
# ---------------------------------------------------------------------------

def test_platform_voice_instructions_enforce_concise_natural_style() -> None:
    assert "8–20" in PLATFORM_VOICE_INSTRUCTIONS
    assert "30 words" in PLATFORM_VOICE_INSTRUCTIONS
    assert "How can I help you today?" in PLATFORM_VOICE_INSTRUCTIONS
    assert "do NOT force a follow-up question" in PLATFORM_VOICE_INSTRUCTIONS
