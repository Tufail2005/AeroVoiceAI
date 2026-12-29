"""Milestone 7.2.5 — Endpointing, turn continuity, intent-aware RAG, cancellation & replay tests."""

from __future__ import annotations

import asyncio
import time
import uuid
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.config import Settings
from app.rag.retrieval import RetrievalResult, RetrievedChunk
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.percentiles import summarize_latency
from app.voice.pipeline import (
    TranscriptSpeechTimeoutStopStrategy,
    _PreLLMEventProcessor,
    build_voice_pipeline,
    compose_system_prompt,
)
from app.voice.routing import route_utterance
from app.voice.turnsense.endpointing import classify_endpoint, compute_adaptive_endpoint_timeout
from app.voice.turnsense.state import TurnSenseSessionState
from tests.test_pipeline import _FakeLLM, _FakeSTT, _FakeTTS, _FakeWebSocket

DENTAL_TOOLS = {"check_appointment_availability", "prepare_appointment_booking"}
PROPERTY_TOOLS = {"search_properties", "get_property_details", "check_property_availability"}


# --- 1. Turn continuity / incomplete speech classification ---


@pytest.mark.parametrize(
    "fragment",
    [
        "My friend,",
        "My friend Ashish has a cavity on his",
        "I haven't",
        "I would like to",
        "Can you tell me about",
        "I want to",
        "The appointment is on",
        "My number is",
        "Actually I meant",
        "Um",
    ],
)
def test_incomplete_fragments_classified_for_continuation_hold(fragment: str) -> None:
    cat, _ = classify_endpoint(fragment)
    assert cat in ("incomplete_phrase", "continuation_number_or_address", "hesitation")
    timeout, _ = compute_adaptive_endpoint_timeout(fragment, base_timeout=0.6, after_vad_stop=True)
    assert timeout > 0.6


@pytest.mark.parametrize("answer", ["Yes.", "No.", "Tomorrow.", "Okay.", "Sure."])
def test_short_complete_answers_are_not_delayed(answer: str) -> None:
    timeout, cat = compute_adaptive_endpoint_timeout(
        answer,
        base_timeout=0.6,
        assistant_asked_question=True,
        after_vad_stop=True,
    )
    assert cat in ("short_answer", "complete_statement")
    assert timeout <= 0.20


# --- 2. Runtime adaptive endpointing re-evaluation after VAD stop ---


@pytest.mark.asyncio
async def test_post_vad_transcript_re_evaluates_timer_fast_and_extends_incomplete() -> None:
    from pipecat.utils.asyncio.task_manager import TaskManager, TaskManagerParams

    ts = TurnSenseSessionState(session_id="s-ep")
    metrics = SessionMetrics(session_id="s-ep")
    strat = TranscriptSpeechTimeoutStopStrategy(
        user_speech_timeout=0.6,
        incomplete_extra_timeout=0.9,
        max_turn_wait=2.5,
        turnsense_state=ts,
        enable_adaptive=True,
        session_metrics=metrics,
    )
    tm = TaskManager()
    tm.setup(TaskManagerParams(loop=asyncio.get_running_loop()))
    strat._task_manager = tm  # type: ignore[assignment]

    stopped_events: list[float] = []
    t_vad_stop = 0.0

    async def _on_stopped(_strategy: object, _params: object) -> None:
        stopped_events.append(time.perf_counter() - t_vad_stop)

    strat.add_event_handler("on_user_turn_stopped", _on_stopped)

    # Case A: VAD stop arrives BEFORE transcript ("My name is Alex.") -> must commit near ~0.20s, not 0.60s.
    t_vad_stop = time.perf_counter()
    await strat.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.6))
    await asyncio.sleep(0.05)
    await strat.process_frame(TranscriptionFrame(text="My name is Alex.", user_id="u1", timestamp=""))
    await asyncio.sleep(0.30)
    assert len(stopped_events) == 1
    assert stopped_events[0] < 0.42, f"Expected fast adaptive commit < 0.42s, got {stopped_events[0]:.3f}s"

    # Case B: Incomplete fragment after VAD stop must NOT commit prematurely at 0.60s.
    stopped_events.clear()
    await strat.handle_user_turn_stopped()
    t_vad_stop = time.perf_counter()
    await strat.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.6))
    await asyncio.sleep(0.05)
    await strat.process_frame(
        TranscriptionFrame(text="My friend has a cavity on his", user_id="u1", timestamp="")
    )
    await asyncio.sleep(0.70)
    assert len(stopped_events) == 0, "Incomplete utterance committed prematurely!"

    # Continuation arrives -> completes the utterance and commits cleanly.
    await strat.process_frame(TranscriptionFrame(text="teeth.", user_id="u1", timestamp=""))
    await asyncio.sleep(0.10)
    assert len(stopped_events) == 1
    await strat.cleanup()


# --- 3. Late transcript attribution bug fix ---


def test_late_transcript_does_not_blame_turn_11_on_abandoned_turn_1() -> None:
    m = SessionMetrics(session_id="s-late")

    # Turn 1 abandoned (empty transcript).
    m.mark_vad_speech_started_raw()
    m.abandon_turn(1, reason="empty_transcript")

    # Turn 2 commits normally -> must clear stale abandonment state.
    m.mark_vad_speech_started_raw()
    m.mark_final_transcript(2)
    m.mark_turn_committed(2, transcript_text="Hello")

    # Simulate a later turn arriving without had_active or vad_start (e.g. turn 11).
    m.mark_final_transcript(11)
    assert m._late_transcript_count == 0


def test_late_transcript_ignores_stale_abandonment_older_than_window() -> None:
    m = SessionMetrics(session_id="s-late-win")
    m.abandon_turn(1, reason="empty_transcript")
    # Simulate 79.4s elapsed.
    m._last_abandoned_at = time.perf_counter() - 79.435
    m.mark_final_transcript(11)
    assert m._late_transcript_count == 0


# --- 4. Intent-aware RAG routing ---


@pytest.mark.parametrize(
    ("text", "expected_cat"),
    [
        ("My friend,", "incomplete_utterance"),
        ("My friend Ashish has a cavity on his", "incomplete_utterance"),
        ("I haven't", "incomplete_utterance"),
        ("I would like to", "incomplete_utterance"),
        ("Can you tell me about", "incomplete_utterance"),
        ("My friend Ashish has a cavity.", "personal_statement"),
        ("I have a toothache.", "personal_statement"),
        ("Sorry, I meant tomorrow.", "conversational_correction"),
        ("No, I meant the morning.", "conversational_correction"),
        ("Actually, I said Rahul.", "conversational_correction"),
    ],
)
def test_routing_skips_rag_for_fragments_symptoms_and_corrections(text: str, expected_cat: str) -> None:
    dec = route_utterance(text, is_final=True, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert dec.category == expected_cat
    assert dec.should_retrieve is False


@pytest.mark.parametrize(
    "text",
    [
        "My friend has a cavity, how much is a filling?",
        "What are your opening hours?",
        "What is the cancellation policy?",
        "Do you accept dental insurance?",
        "Sorry, I meant what is the refund policy?",
        "How much is a root canal and do you have slots tomorrow?",
    ],
)
def test_routing_preserves_rag_for_genuine_and_mixed_knowledge_queries(text: str) -> None:
    dec = route_utterance(text, is_final=True, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert dec.should_retrieve is True


# --- 5. Prompt safety against unsolicited tool calls & prices ---


def test_compose_system_prompt_prevents_unsolicited_tools_and_prices() -> None:
    cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Example Dental",
        voice_id="aura-2-vesta-en",
        system_prompt="You are a helpful receptionist.",
        greeting_message="Hello!",
    )
    prompt = compose_system_prompt(cfg, enabled_tools=DENTAL_TOOLS | PROPERTY_TOOLS)
    assert "unsolicited information, prices, or treatments" in prompt
    assert "Do NOT automatically check appointment availability" in prompt
    assert "Do NOT automatically search properties" in prompt
    assert "different business or clinic name" in prompt
    assert "SmileCare" not in prompt
    assert "Mint Cove" not in prompt


# --- 6. Non-blocking retrieval cancellation + session-local cache ---


@pytest.mark.asyncio
async def test_retrieval_cancellation_does_not_block_or_deliver_stale_result() -> None:
    cancel_finished = asyncio.Event()

    class _SlowRetriever:
        async def retrieve(self, **kwargs):
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                # Simulate slow remote asyncpg teardown (~1.2s, exceeding Pipecat's 1.0s limit).
                await asyncio.sleep(0.15)
                cancel_finished.set()
                raise
            return RetrievalResult(status="sufficient", chunks=[])

    metrics = SessionMetrics(session_id="s-cancel")
    ctx = LLMContext(messages=[{"role": "user", "content": "What is the cancellation policy?"}])
    cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Test Clinic",
        voice_id="aura-2-vesta-en",
        system_prompt="Test.",
        greeting_message="Hello!",
    )
    proc = _PreLLMEventProcessor(
        session_id="s-cancel",
        session_metrics=metrics,
        context=ctx,
        retriever=_SlowRetriever(),
        user_id=uuid.uuid4(),
        agent_config=cfg,
        has_ready_documents=True,
    )
    pushed: list = []

    async def _capture(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    proc.push_frame = _capture  # type: ignore[method-assign]

    req_task = asyncio.create_task(proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM))
    await asyncio.sleep(0.05)

    t0 = time.perf_counter()
    req_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await req_task
    cancel_ms = (time.perf_counter() - t0) * 1000.0
    assert cancel_ms < 80.0, f"Processor cancel blocked for {cancel_ms:.1f}ms"
    assert pushed == [], "Cancelled retrieval must never push stale LLMContextFrame"
    await asyncio.wait_for(cancel_finished.wait(), timeout=1.0)


@pytest.mark.asyncio
async def test_session_local_rag_cache_reuses_equivalent_query_only() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        document_title="Policy.pdf",
        content="Cancel 24 hours in advance.",
        page_start=1,
        page_end=1,
        section_title="Cancellation",
        chunk_type="text",
        source_label="S1",
    )
    retriever = AsyncMock()
    retriever.retrieve.return_value = RetrievalResult(status="sufficient", chunks=[chunk])

    metrics = SessionMetrics(session_id="s-cache")
    cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Test Clinic",
        voice_id="aura-2-vesta-en",
        system_prompt="Test.",
        greeting_message="Hello!",
    )
    ctx = LLMContext(messages=[{"role": "user", "content": "What is the cancellation policy?"}])
    proc = _PreLLMEventProcessor(
        session_id="s-cache",
        session_metrics=metrics,
        context=ctx,
        retriever=retriever,
        user_id=uuid.uuid4(),
        agent_config=cfg,
        has_ready_documents=True,
    )
    proc.push_frame = AsyncMock()  # type: ignore[method-assign]

    await proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
    await proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
    # M7.2.6 Part 4: unsafe 30s RAG cache is disabled until cross-request
    # invalidation (document deletion, visibility change, agent reconfig, revocation)
    # exists, so every equivalent query performs a fresh authorized lookup.
    assert retriever.retrieve.await_count == 2


# --- 7. Real Pipecat pipeline integration test with 20 ms PCM16 frames ---


@pytest.mark.asyncio
async def test_pipeline_accepts_20ms_pcm16_frames_and_routes_cleanly() -> None:
    settings = Settings(
        app_env="test",
        enable_vad=False,
        enable_turnsense=True,
        enable_smart_turn=False,
        enable_interruption=True,
    )
    ws = _FakeWebSocket()
    stt = _FakeSTT()
    llm = _FakeLLM()
    tts = _FakeTTS()
    bundle = build_voice_pipeline(
        websocket=ws,
        session_id="s-m725-pcm",
        settings=settings,
        services=(stt, llm, tts),
    )

    pcm_20ms = b"\x00\x00" * 320  # 16 kHz, 16-bit mono, 20 ms = 640 bytes
    frame = InputAudioRawFrame(audio=pcm_20ms, sample_rate=16000, num_channels=1)
    assert len(frame.audio) == 640

    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.05)
    for _ in range(5):
        await bundle.task.queue_frame(frame)
        await asyncio.sleep(0.02)
    await bundle.task.cancel()
    await asyncio.wait_for(run_task, timeout=2.0)


# --- 8. Deterministic conversational replay summary ---


def test_conversational_sequence_replay_routing_reduction() -> None:
    """Replays a realistic 13-turn sequence with fragments, symptoms, corrections, and knowledge."""
    turns = [
        ("simple", "Hello, how are you?"),
        ("simple", "My name is Alex."),
        ("fragment", "My friend,"),
        ("fragment", "My friend Ashish has a cavity on his"),
        ("symptom", "My friend Ashish has a cavity."),
        ("fragment", "I haven't"),
        ("fragment", "I would like to"),
        ("fragment", "Can you tell me about"),
        ("correction", "Sorry, I meant tomorrow."),
        ("memory", "What is my name?"),
        ("simple", "Thank you."),
        ("knowledge", "What is the cancellation policy?"),
        ("knowledge", "What are your opening hours?"),
    ]
    rag_calls = 0
    rag_by_cat: dict[str, int] = {}
    for bucket, text in turns:
        dec = route_utterance(text, is_final=True, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
        if dec.should_retrieve:
            rag_calls += 1
        rag_by_cat[bucket] = rag_by_cat.get(bucket, 0) + (1 if dec.should_retrieve else 0)

    # Out of 13 turns, ONLY the 2 genuine knowledge turns trigger RAG (down from 11!).
    assert rag_calls == 2, f"Expected 2 RAG calls, got {rag_calls}: {rag_by_cat}"
    assert rag_by_cat["knowledge"] == 2
    assert rag_by_cat["fragment"] == 0
    assert rag_by_cat["symptom"] == 0
    assert rag_by_cat["correction"] == 0
    assert rag_by_cat["memory"] == 0
    assert rag_by_cat["simple"] == 0

    summary = summarize_latency([180.0, 210.0])
    assert summary["count"] == 2
    assert summary["p50"] == 195.0
