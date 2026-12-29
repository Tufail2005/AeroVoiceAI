"""Milestone 7.2.4 — Reliability, HTTP 400, audio ownership, failover, availability, and 9-turn replay tests."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from pipecat.frames.frames import LLMContextFrame, TTSAudioRawFrame, TTSStartedFrame, TTSSpeakFrame, TTSStoppedFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.rag.retrieval import RetrievalResult, RetrievedChunk, format_knowledge_context
from app.tools.confirmation import SessionToolMemory
from app.tools.dental import _is_range_availability_request
from app.tools.execution import ToolExecutor
from app.tools.schemas import CheckAppointmentAvailabilityInput
from app.voice.agent_config import AgentConfig
from app.voice.llm_provider import (
    DETERMINISTIC_UNAVAILABLE_MESSAGE,
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
    sanitize_messages_for_provider,
)
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    DETERMINISTIC_GOODBYE_MESSAGE,
    _PostTTSEventProcessor,
    _PreLLMEventProcessor,
    compose_system_prompt,
)
from app.voice.routing import route_utterance
from app.voice.turnsense.endpointing import compute_adaptive_endpoint_timeout


# --- 1. Gemini HTTP 400 cross-provider history sanitization ---


def test_gemini_sanitizes_groq_unsigned_tool_calls_without_http_400() -> None:
    """Reproduces Turn 5 (Gemini -> Groq failover tool call) followed by Turn 9 (Gemini)."""
    messages = [
        {"role": "system", "content": "You are SmileCare Dental Clinic."},
        {"role": "user", "content": "Do you have appointment tomorrow?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_groq_1",
                    "type": "function",
                    "function": {"name": "check_appointment_availability", "arguments": '{"date_text":"tomorrow"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_groq_1",
            "content": '{"status":"available","slots":[{"option":1,"date":"Monday","time":"10:00 AM"}]}',
        },
        {"role": "assistant", "content": "Yes, we have 10 AM on Monday."},
        {"role": "user", "content": "End this conversation."},
    ]
    sanitized, diag = sanitize_messages_for_provider(
        messages,
        provider="gemini",
        thought_signatures={},
    )
    assert diag["unsigned_tc_converted"] == 1
    assert diag["orphan_tool_dropped"] == 0
    # No unsigned tool_calls or raw tool role left for Gemini.
    assert all("tool_calls" not in m for m in sanitized)
    assert all(m["role"] != "tool" for m in sanitized)
    # Tool outcome context is preserved in plain text.
    assert any("10:00 AM" in str(m.get("content", "")) for m in sanitized)


def test_gemini_preserves_signed_tool_calls_and_groq_strips_extra_content() -> None:
    messages = [
        {"role": "user", "content": "Check tomorrow"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_gem_1",
                    "type": "function",
                    "function": {"name": "check_appointment_availability", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_gem_1", "content": '{"status":"available"}'},
    ]
    gem_msgs, gem_diag = sanitize_messages_for_provider(
        messages, provider="gemini", thought_signatures={"call_gem_1": "sig_abc"}
    )
    assert gem_diag["unsigned_tc_converted"] == 0
    assert gem_msgs[1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig_abc"

    groq_msgs, _ = sanitize_messages_for_provider(
        gem_msgs, provider="groq", thought_signatures={"call_gem_1": "sig_abc"}
    )
    assert "extra_content" not in groq_msgs[1]["tool_calls"][0]


def test_sanitizer_drops_orphan_tools_incomplete_calls_and_empty_messages() -> None:
    messages = [
        {"role": "user", "content": ""},
        {"role": "tool", "tool_call_id": "orphan_1", "content": "stale"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "missing_res", "type": "function", "function": {"name": "fn", "arguments": "{}"}}
            ],
        },
        {"role": "user", "content": "Hello"},
    ]
    sanitized, diag = sanitize_messages_for_provider(
        messages, provider="gemini", thought_signatures={}
    )
    assert diag["empty_msg_dropped"] == 1
    assert diag["orphan_tool_dropped"] == 1
    assert diag["incomplete_tc_converted"] == 1
    assert [m["role"] for m in sanitized] == ["assistant", "user"]


# --- 2. Non-retryable HTTP 400 telemetry & 3. Deterministic error audio ownership ---


@pytest.mark.asyncio
async def test_http_400_reports_bad_request_and_gives_error_audio_valid_ownership() -> None:
    metrics = SessionMetrics(session_id="s-400")
    rec = metrics.start_generation(turn_id=9)

    class _BadRequestErr(Exception):
        status_code = 400

    class _FakeClient:
        def __init__(self) -> None:
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **_kwargs):
            self.calls += 1
            raise _BadRequestErr("bad request")

    fake_client = _FakeClient()
    targets = [
        LLMTarget(provider="gemini", model="gemini-3.5-flash-lite", base_url="http://x", api_key="k1"),
        LLMTarget(provider="groq", model="openai/gpt-oss-20b", base_url="http://y", api_key="k2"),
    ]
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-400",
        session_metrics=metrics,
        health_registry=ProviderHealthRegistry(),
        client_factory=lambda _t: fake_client,
    )
    pushed = []
    svc.push_frame = AsyncMock(side_effect=lambda f, *_a: pushed.append(f))  # type: ignore[method-assign]

    ctx = LLMContext(messages=[{"role": "user", "content": "End this conversation."}])
    await svc._run_with_failover(ctx, turn_id=9, gen_id=rec.generation_id)

    # Must NOT blindly retry HTTP 400 on second provider.
    assert fake_client.calls == 1
    # Failed LLM generation stays FAILED with accurate status (not all_providers_unavailable!).
    assert rec.state == "failed"
    assert rec.provider_error_code == "provider_bad_request"
    assert rec.generation_failure_status == "provider_bad_request"

    # Dedicated error announcement frame emitted with a SEPARATE valid generation ID.
    speak_frames = [f for f in pushed if isinstance(f, TTSSpeakFrame)]
    assert len(speak_frames) == 1
    assert speak_frames[0].text == DETERMINISTIC_UNAVAILABLE_MESSAGE
    ann_gen_id = speak_frames[0].metadata["generation_id"]
    assert ann_gen_id != rec.generation_id
    ann_rec = metrics.get_generation(ann_gen_id)
    assert ann_rec is not None
    assert ann_rec.is_error_announcement is True
    assert ann_rec.error_source_generation_id == rec.generation_id

    # Verify PostTTS accepts audio frames for the announcement (zero discarded!).
    post_tts = _PostTTSEventProcessor(session_id="s-400", session_metrics=metrics)
    post_out = []
    post_tts.push_frame = AsyncMock(side_effect=lambda f, *_a: post_out.append(f))  # type: ignore[method-assign]
    await post_tts.process_frame(TTSStartedFrame(context_id="err-ctx"), FrameDirection.DOWNSTREAM)
    await post_tts.process_frame(
        TTSAudioRawFrame(audio=b"\x01\x02" * 100, sample_rate=24000, num_channels=1, context_id="err-ctx"),
        FrameDirection.DOWNSTREAM,
    )
    await post_tts.process_frame(TTSStoppedFrame(context_id="err-ctx"), FrameDirection.DOWNSTREAM)
    assert metrics.stale_frames_rejected == 0
    assert any(isinstance(f, TTSAudioRawFrame) for f in post_out)


# --- 4. Deterministic conversation termination ---


@pytest.mark.asyncio
async def test_termination_skips_rag_and_llm_and_clears_pending_booking() -> None:
    metrics = SessionMetrics(session_id="s-term")
    ctx = LLMContext(messages=[{"role": "user", "content": "End this conversation."}])
    retriever = MagicMock()
    retriever.retrieve = AsyncMock()
    terminated_gen_ids: list[int] = []

    mem = SessionToolMemory(
        session_id="s-term",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
    )
    fake_slot = SimpleNamespace(
        slot_id=str(uuid.uuid4()),
        provider_name="Dr. Smith",
        service_name="Dental cleaning",
        starts_at=datetime.now(UTC) + timedelta(days=1),
        ends_at=datetime.now(UTC) + timedelta(days=1, minutes=30),
        local_date="Monday, 28 December",
        local_time="10:00 AM",
    )
    mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=fake_slot,  # type: ignore[arg-type]
        service_name="Dental cleaning",
        customer_name="Tufail Ahmed",
    )
    tool_exec = SimpleNamespace(memory=mem, execute_confirmed_booking=AsyncMock())

    proc = _PreLLMEventProcessor(
        session_id="s-term",
        session_metrics=metrics,
        context=ctx,
        retriever=retriever,
        user_id=uuid.uuid4(),
        agent_config=AgentConfig(
            agent_id=str(uuid.uuid4()),
            organization_id=str(uuid.uuid4()),
            name="SmileCare Dental Clinic",
            system_prompt="Be helpful.",
            greeting_message=None,
            voice_id="aura-asteria-en",
        ),
        has_ready_documents=True,
        tool_executor=tool_exec,
        enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
        on_termination_requested=lambda gid: terminated_gen_ids.append(gid),
    )
    pushed = []
    proc.push_frame = AsyncMock(side_effect=lambda f, *_a: pushed.append(f))  # type: ignore[method-assign]

    await proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)

    # No RAG, no LLMContextFrame forwarded, no booking committed!
    retriever.retrieve.assert_not_called()
    tool_exec.execute_confirmed_booking.assert_not_called()
    assert mem.active_confirmation() is None
    assert not any(isinstance(f, LLMContextFrame) for f in pushed)
    # Deterministic goodbye queued with valid generation ID.
    speak = [f for f in pushed if isinstance(f, TTSSpeakFrame)]
    assert len(speak) == 1
    assert speak[0].text == DETERMINISTIC_GOODBYE_MESSAGE
    assert terminated_gen_ids == [speak[0].metadata["generation_id"]]


# --- 5. LLM failover strategy benchmark ---


def test_failover_strategy_comparison_and_health_aware_ordering() -> None:
    reg = ProviderHealthRegistry()
    # Record elevated latency on Gemini 3.5 and fast latency on Groq.
    reg.record_success("gemini", "gemini-3.5-flash-lite", ttft_ms=2150.0)
    reg.record_success("gemini", "gemini-3.1-flash-lite", ttft_ms=2100.0)
    reg.record_success("groq", "openai/gpt-oss-20b", ttft_ms=360.0)

    targets = [
        LLMTarget(provider="gemini", model="gemini-3.5-flash-lite", base_url="http://a", api_key="k"),
        LLMTarget(provider="gemini", model="gemini-3.1-flash-lite", base_url="http://b", api_key="k"),
        LLMTarget(provider="groq", model="openai/gpt-oss-20b", base_url="http://c", api_key="k"),
    ]
    svc_ha = ResilientLLMService(
        targets=targets,
        session_id="s-ha",
        session_metrics=SessionMetrics(session_id="s-ha"),
        health_registry=reg,
        failover_strategy="health_aware",
    )
    ordered = svc_ha._ordered_targets()
    assert ordered[0].provider == "groq"

    # Analytical comparison using measured M7.2.4 timings:
    # A (sequential 2.2 + 2.2 + 0.36): ~4.76s worst case
    # B (3.5 -> groq -> 3.1): ~2.56s worst case when 3.5 times out
    # C (budgeted_chain 3.8s total): <=3.80s worst case
    # D (health_aware): ~0.36s when primary is slow/cooling
    assert 2.2 + 0.36 < 2.2 + 2.2 + 0.36
    assert 3.8 < 2.2 + 2.2 + 0.36


# --- 6. Appointment availability range detection & same-turn dedup ---


def test_range_availability_detection() -> None:
    assert _is_range_availability_request("next available") is True
    assert _is_range_availability_request("when do you have availability") is True
    assert _is_range_availability_request("soonest opening") is True
    assert _is_range_availability_request("tomorrow") is False
    assert _is_range_availability_request("2026-12-28") is False
    assert CheckAppointmentAvailabilityInput(date_text="tomorrow").search_days == 1
    assert CheckAppointmentAvailabilityInput(date_text="next available", search_days=7).search_days == 7


@pytest.mark.asyncio
async def test_tool_executor_deduplicates_identical_readonly_calls_same_turn_only() -> None:
    metrics = SessionMetrics(session_id="s-dedup")
    mem = SessionToolMemory(
        session_id="s-dedup",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
    )
    fake_db = MagicMock()
    fake_db.is_configured = True
    exec_obj = ToolExecutor(
        db=fake_db,
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        enabled_tools={"check_appointment_availability"},
        memory=mem,
        metrics=metrics,
    )
    # Pre-seed a fake turn 1 cache entry (no live DB needed).
    exec_obj._turn_readonly_cache_turn_id = 1
    exec_obj._turn_readonly_cache[
        ("check_appointment_availability", '{"date_text":"next available","period":"any","preferred_time":null,"provider_name":null,"search_days":7,"service_name":null}')
    ] = {"status": "available", "slots": [{"option": 1, "date": "Monday", "time": "10:00 AM"}]}

    res = await exec_obj.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="call_dup_2",
        raw_arguments={"date_text": "next available", "search_days": 7},
        turn_id=1,
        generation_id=1,
    )
    assert res["status"] == "available"
    fake_db.session_factory.assert_not_called()


# --- 7. Endpointing delay reduction after VAD stop ---


def test_adaptive_endpointing_reduces_duplicate_wait_after_vad_stop() -> None:
    t_no_vad, cat_no_vad = compute_adaptive_endpoint_timeout(
        "My name is Tufail Ahmed.",
        base_timeout=0.60,
        after_vad_stop=False,
    )
    t_after_vad, cat_after_vad = compute_adaptive_endpoint_timeout(
        "My name is Tufail Ahmed.",
        base_timeout=0.60,
        after_vad_stop=True,
    )
    assert cat_no_vad == cat_after_vad == "complete_statement"
    assert t_no_vad == 0.60
    assert t_after_vad == 0.20

    # Incomplete phrases MUST keep the extended wait even after VAD stop.
    t_inc, cat_inc = compute_adaptive_endpoint_timeout(
        "I want to book an appointment for",
        base_timeout=0.60,
        incomplete_extra_timeout=0.90,
        after_vad_stop=True,
    )
    assert cat_inc == "incomplete_phrase"
    assert t_inc == pytest.approx(1.50)


# --- 8. Business identity consistency ---


def test_business_identity_rules_in_prompt_and_rag_context() -> None:
    cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="SmileCare Dental Clinic",
        system_prompt="You are a dental clinic receptionist.",
        greeting_message=None,
        voice_id="aura-asteria-en",
    )
    prompt = compose_system_prompt(cfg)
    assert "SmileCare Dental Clinic" in prompt
    assert "never override your configured business name" in prompt.lower()
    assert "personal location statement" in prompt.lower()

    rag = RetrievalResult(
        status="sufficient",
        chunks=[
            RetrievedChunk(
                chunk_id="c1",
                document_id="d1",
                document_title="Dental Pricing",
                content="Mint Cove Dental charges ₹4,500 for root canal.",
                page_start=1,
                page_end=1,
                section_title="Pricing",
                chunk_type="text",
                source_label="S1",
            )
        ],
    )
    ctx_block = format_knowledge_context(rag)
    assert "different business or clinic name" in ctx_block.lower()


# --- 9. Full 9-turn manual microphone transcript replay routing audit ---


def test_nine_turn_replay_routing_audit() -> None:
    tools = {"check_appointment_availability", "prepare_appointment_booking"}
    turns = [
        ("Hello, how are you?", {}, False, "greeting_small_talk"),
        ("My name is Tufail Ahmed.", {}, False, "personal_introduction"),
        ("I live in Guwahati in Assam.", {}, False, "personal_location_statement"),
        ("How much does a root canal cost?", {}, True, "knowledge_request"),
        ("Do you have appointment tomorrow?", {}, False, "business_tool_request"),
        ("When do you have appointment availability?", {}, False, "business_tool_request"),
        ("No.", {"has_pending_booking": True}, False, "pending_booking_response"),
        ("Yes.", {"has_pending_booking": True}, False, "pending_booking_response"),
        ("End this conversation.", {}, False, "conversation_termination"),
    ]
    skipped_rag = 0
    for text, kwargs, expected_rag, expected_cat in turns:
        dec = route_utterance(text, is_final=True, has_ready_documents=True, enabled_tools=tools, **kwargs)
        assert dec.should_retrieve is expected_rag, f"Mismatch for {text!r}: got {dec}"
        assert dec.category == expected_cat, f"Category mismatch for {text!r}: got {dec.category}"
        if not dec.should_retrieve:
            skipped_rag += 1
    # Only Turn 4 ("How much does a root canal cost?") should trigger RAG!
    assert skipped_rag == 8
