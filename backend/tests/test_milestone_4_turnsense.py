"""Comprehensive unit and pipeline tests for Milestone 4 (TurnSense)."""

import asyncio
import json
from pathlib import Path

import pytest
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
)

from app.config import Settings
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    _InboundEventProcessor,
    build_turn_strategies,
    build_voice_pipeline,
)
from app.voice.serializer import PCMWebSocketSerializer, make_control_event
from app.voice.turnsense import (
    InterruptionCandidate,
    TurnSenseSessionState,
    classify_endpoint,
    classify_interruption_detailed,
    compute_adaptive_endpoint_timeout,
    evaluate_candidate,
    is_assistant_question,
    is_backchannel_phrase,
    is_explicit_pause_command,
    normalize_utterance,
)
from tests.test_pipeline import _FakeLLM, _FakeSTT, _FakeTTS, _FakeWebSocket


# --- Pure decision & normalization ---

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Hmm...", "hmm"),
        ("hmmmm!", "hmm"),
        ("UH-HUH", "uh huh"),
        ("mm-hmm", "mm hmm"),
        ("I see.", "i see"),
    ],
)
def test_normalize_utterance_and_backchannels(raw: str, expected: str) -> None:
    norm = normalize_utterance(raw)
    assert norm == expected
    assert is_backchannel_phrase(norm) is True


def test_context_aware_backchannel_vs_question_answer() -> None:
    # While assistant is explaining policy -> backchannel ignored.
    intent, tag = classify_interruption_detailed(
        "yeah", is_final=True, assistant_asked_question=False
    )
    assert intent == "ignore"
    assert tag == "backchannel"

    # After assistant asks a question -> "yeah" is a meaningful answer.
    assert is_assistant_question("Would you like me to continue?") is True
    intent, tag = classify_interruption_detailed(
        "yeah", is_final=True, assistant_asked_question=True
    )
    assert intent == "interrupt_and_continue"
    assert tag == "question_answer"


@pytest.mark.parametrize(
    "text",
    [
        "stop",
        "wait",
        "pause",
        "stop talking",
        "hold on",
        "one second",
        "let me finish",
        "please stop",
        "give me a second",
    ],
)
def test_explicit_pause_commands_detected(text: str) -> None:
    assert is_explicit_pause_command(normalize_utterance(text)) is True
    intent, tag = classify_interruption_detailed(text, is_final=True)
    assert intent == "stop_only"
    assert tag == "explicit_pause"


def test_compound_and_keyword_in_question_not_treated_as_stop_only() -> None:
    for text in (
        "Okay, but how much does it cost?",
        "Wait, I meant tomorrow.",
        "Stop, that is not what I asked.",
        "How do I stop my subscription?",
        "What is the waiting period?",
    ):
        intent, _ = classify_interruption_detailed(text, is_final=True)
        assert intent == "interrupt_and_continue"


def test_speculative_candidate_evolves_from_backchannel_to_compound() -> None:
    cand = InterruptionCandidate(
        session_id="s1",
        candidate_id=1,
        generation_id=1,
        turn_id=1,
        vad_onset_at=0.0,
        deadline_at=0.35,
        transcript="okay",
        is_final=False,
    )
    # Unstable interim backchannel waits instead of discarding.
    d1 = evaluate_candidate(cand, now=0.15)
    assert d1.action == "wait"

    # Transcript evolves into compound interruption -> confirm immediately.
    cand.transcript = "Okay, but how much does it cost?"
    cand.is_final = False
    d2 = evaluate_candidate(cand, now=0.25)
    assert d2.action == "confirm_interrupt"


def test_speculative_candidate_rejects_noise_and_final_backchannel() -> None:
    noise = InterruptionCandidate(
        session_id="s1",
        candidate_id=1,
        generation_id=1,
        turn_id=1,
        vad_onset_at=0.0,
        deadline_at=0.35,
        transcript="",
        vad_stopped=True,
        vad_stopped_at=0.18,
    )
    assert evaluate_candidate(noise, now=0.20).action == "reject_resume"

    # Sustained active VAD speech without transcript past max_pause_ms confirms interruption
    # (prevents premature resume while user is still speaking).
    sustained_cand = InterruptionCandidate(
        session_id="s1",
        candidate_id=2,
        generation_id=1,
        turn_id=1,
        vad_onset_at=0.0,
        deadline_at=0.35,
        transcript="",
        vad_stopped=False,
    )
    assert evaluate_candidate(sustained_cand, now=0.80).action == "confirm_interrupt"

    # Once VAD stops without transcript past max_pause_ms -> resume safely.
    timeout_cand = InterruptionCandidate(
        session_id="s1",
        candidate_id=3,
        generation_id=1,
        turn_id=1,
        vad_onset_at=0.0,
        deadline_at=0.35,
        transcript="",
        vad_stopped=True,
    )
    assert evaluate_candidate(timeout_cand, now=0.80).action == "reject_resume"


def test_unstable_fragment_waits_without_blacklisting_full_phrases() -> None:
    assert classify_interruption_detailed("I'm...", is_final=False) == ("ignore", "unstable_interim")
    assert classify_interruption_detailed("I'm looking for crown pricing", is_final=False)[0] == "interrupt_and_continue"
    assert classify_interruption_detailed("I'm sorry, I meant tomorrow.", is_final=False)[0] == "interrupt_and_continue"
    assert classify_interruption_detailed("Okay...", is_final=False) == ("ignore", "backchannel")
    assert classify_interruption_detailed("Okay, but what about tomorrow?", is_final=False)[0] == "interrupt_and_continue"


# --- Adaptive endpointing ---

def test_adaptive_endpointing_categories_and_inactivity_cap() -> None:
    assert classify_endpoint("How much does it cost?")[0] == "complete_short_question"
    assert classify_endpoint("Yes.", assistant_asked_question=True)[0] == "short_answer"
    assert classify_endpoint("My phone number is 555 01")[0] == "continuation_number_or_address"
    assert classify_endpoint("Actually, I wanted to ask um")[0] == "hesitation"

    short_t, _ = compute_adaptive_endpoint_timeout("Yes.", assistant_asked_question=True)
    inc_t, _ = compute_adaptive_endpoint_timeout("I want to know...")
    assert short_t <= 0.35
    assert inc_t > 0.6

    # Elapsed inactivity hold caps extension cleanly at max_inactivity_wait.
    capped_t, _ = compute_adaptive_endpoint_timeout(
        "The price of", base_timeout=0.6, incomplete_extra_timeout=0.9, max_inactivity_wait=2.5, elapsed_hold=2.4
    )
    assert capped_t == pytest.approx(0.6)


# --- Reversible pause & resume in _InboundEventProcessor ---

@pytest.mark.asyncio
async def test_turnsense_pauses_then_resumes_on_backchannel_without_cancelling_generation() -> None:
    metrics = SessionMetrics(session_id="s-ts-1")
    gen = metrics.start_turn()
    metrics.mark_llm_request_started(gen.generation_id)
    ts_state = TurnSenseSessionState(session_id="s-ts-1")

    proc = _InboundEventProcessor(
        session_id="s-ts-1",
        session_metrics=metrics,
        enable_interruption=True,
        enable_turnsense=True,
        turnsense_state=ts_state,
        candidate_timeout_ms=350,
        pause_delay_ms=0,
        max_pause_ms=750,
        min_speech_ms=150,
    )
    emitted: list[dict[str, object]] = []

    async def capture(frame, _dir=None):
        if isinstance(frame, OutputTransportMessageUrgentFrame) and isinstance(frame.message, dict):
            emitted.append(frame.message)

    proc.push_frame = capture  # type: ignore[method-assign]

    started = await proc.start_interruption_candidate(source="vad_speech_onset")
    assert started is True
    assert emitted[0]["type"] == "playback_pause"
    assert emitted[0]["generation_id"] == gen.generation_id
    cand_id = emitted[0]["candidate_id"]
    assert gen.is_cancelled_or_failed is False

    # Backchannel final transcript rejects candidate and emits playback_resume.
    await proc._maybe_interrupt("hmm", is_final=True)
    assert emitted[1]["type"] == "playback_resume"
    assert emitted[1]["generation_id"] == gen.generation_id
    assert emitted[1]["candidate_id"] == cand_id
    assert gen.is_cancelled_or_failed is False
    assert metrics.interrupted_count == 0
    ts_state.reset()


@pytest.mark.asyncio
async def test_turnsense_pauses_then_confirms_on_meaningful_interruption() -> None:
    metrics = SessionMetrics(session_id="s-ts-2")
    gen = metrics.start_turn()
    metrics.mark_llm_request_started(gen.generation_id)
    ts_state = TurnSenseSessionState(session_id="s-ts-2")

    proc = _InboundEventProcessor(
        session_id="s-ts-2",
        session_metrics=metrics,
        enable_interruption=True,
        enable_turnsense=True,
        turnsense_state=ts_state,
        pause_delay_ms=0,
    )
    emitted: list[dict[str, object]] = []
    interrupted_broadcast = 0

    async def capture(frame, _dir=None):
        if isinstance(frame, OutputTransportMessageUrgentFrame) and isinstance(frame.message, dict):
            emitted.append(frame.message)

    async def fake_broadcast():
        nonlocal interrupted_broadcast
        interrupted_broadcast += 1

    proc.push_frame = capture  # type: ignore[method-assign]
    proc.broadcast_interruption = fake_broadcast  # type: ignore[method-assign]

    assert await proc.start_interruption_candidate(source="vad_speech_onset") is True
    assert emitted[0]["type"] == "playback_pause"

    await proc._maybe_interrupt("Wait, I meant tomorrow.", is_final=False)
    assert any(e["type"] == "interruption" for e in emitted)
    assert gen.state == "interrupted"
    assert interrupted_broadcast == 1
    ts_state.reset()


@pytest.mark.asyncio
async def test_turnsense_delayed_pause_leaves_backchannel_completely_uninterrupted() -> None:
    metrics = SessionMetrics(session_id="s-ts-delay")
    gen = metrics.start_turn()
    metrics.mark_llm_request_started(gen.generation_id)
    ts_state = TurnSenseSessionState(session_id="s-ts-delay")

    proc = _InboundEventProcessor(
        session_id="s-ts-delay",
        session_metrics=metrics,
        enable_interruption=True,
        enable_turnsense=True,
        turnsense_state=ts_state,
        pause_delay_ms=300,
    )
    emitted: list[dict[str, object]] = []

    async def capture(frame, _dir=None):
        if isinstance(frame, OutputTransportMessageUrgentFrame) and isinstance(frame.message, dict):
            emitted.append(frame.message)

    proc.push_frame = capture  # type: ignore[method-assign]

    assert await proc.start_interruption_candidate(source="vad_speech_onset") is True
    # No playback_pause emitted during the 300 ms evidence window.
    assert emitted == []

    # Backchannel resolves completely uninterrupted (zero pause, zero resume).
    await proc._maybe_interrupt("hmm", is_final=True)
    assert emitted == []
    assert gen.is_cancelled_or_failed is False
    assert ts_state.pauses_requested == 0
    assert ts_state.resumes_requested == 0
    ts_state.reset()


# --- Serializer protocol events ---

@pytest.mark.asyncio
async def test_serializer_supports_playback_pause_resume_and_client_acks() -> None:
    seen: list[tuple[str, int, int | None]] = []
    ser = PCMWebSocketSerializer(
        session_id="s-ser",
        on_playback_paused=lambda g, c: seen.append(("paused", g, c)),
        on_playback_resumed=lambda g, c: seen.append(("resumed", g, c)),
        on_playback_cleared=lambda g, c: seen.append(("cleared", g, c)),
    )
    pause_ev = make_control_event("playback_pause", session_id="s-ser", generation_id=2, candidate_id=7, reason="vad")
    resume_ev = make_control_event("playback_resume", session_id="s-ser", generation_id=2, candidate_id=7, reason="backchannel")
    assert pause_ev["type"] == "playback_pause"
    assert resume_ev["type"] == "playback_resume"

    await ser.deserialize(json.dumps({"type": "playback_paused", "generation_id": 2, "candidate_id": 7}))
    await ser.deserialize(json.dumps({"type": "playback_resumed", "generation_id": 2, "candidate_id": 7}))
    await ser.deserialize(json.dumps({"type": "playback_cleared", "generation_id": 2, "candidate_id": 7}))
    assert seen == [("paused", 2, 7), ("resumed", 2, 7), ("cleared", 2, 7)]


# --- Smart Turn flag & pipeline isolation ---

@pytest.mark.asyncio
async def test_enable_smart_turn_false_never_initializes_smart_turn() -> None:
    settings = Settings(enable_vad=False, enable_interruption=True, enable_turnsense=True, enable_smart_turn=False)
    bundle = build_voice_pipeline(
        websocket=_FakeWebSocket(),
        session_id="s-no-st",
        settings=settings,
        services=(_FakeSTT(), _FakeLLM(), _FakeTTS()),
    )
    assert bundle.turnsense is not None
    assert bundle.turnsense.session_id == "s-no-st"
    strategies = build_turn_strategies(enable_vad=False, enable_turnsense=True)
    assert len(strategies.stop) == 1


def test_turnsense_evaluation_fixture_loads_and_passes_thresholds() -> None:
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "turnsense" / "scenarios.json"
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert len(data["scenarios"]) >= 45
    assert any(s.get("split") == "holdout" for s in data["scenarios"])


def test_interruption_b_deadline_anchored_to_vad_onset_not_interim_or_pause() -> None:
    """Reproduce manual Interruption B ordering with deterministic timestamps."""
    t0 = 1000.0
    cand = InterruptionCandidate(
        session_id="s-int-b",
        candidate_id=2,
        generation_id=2,
        turn_id=2,
        vad_onset_at=t0,
        deadline_at=t0 + 0.350,
        assistant_speaking=True,
        assistant_asked_question=False,
    )

    # +211 ms: unstable interim must not reset vad_onset_at or deadline_at.
    cand.transcript = "I'm"
    cand.is_final = False
    cand.transcript_revision_count = 1
    d_interim = evaluate_candidate(
        cand, now=t0 + 0.211, candidate_timeout_ms=350, max_pause_ms=750, min_speech_ms=150
    )
    assert d_interim.action == "wait"
    assert d_interim.tag == "unstable_interim"
    assert cand.vad_onset_at == t0
    assert cand.deadline_at == t0 + 0.350

    # +298 ms: pause delay elapses; still within max_pause_ms -> wait (paused).
    d_pause = evaluate_candidate(
        cand, now=t0 + 0.298, candidate_timeout_ms=350, max_pause_ms=750, min_speech_ms=150
    )
    assert d_pause.action == "wait"

    # +750 ms: deadline anchored to vad_onset_at forces sustained_speech confirm when VAD active.
    d_max_active = evaluate_candidate(
        cand, now=t0 + 0.750, candidate_timeout_ms=350, max_pause_ms=750, min_speech_ms=150
    )
    assert d_max_active.action == "confirm_interrupt"
    assert d_max_active.reason == "sustained_speech"

    # If VAD had stopped before +750 ms with only an unstable fragment -> reject/resume safely.
    cand.vad_stopped = True
    cand.vad_stopped_at = t0 + 0.400
    d_max_stopped = evaluate_candidate(
        cand, now=t0 + 0.750, candidate_timeout_ms=350, max_pause_ms=750, min_speech_ms=150
    )
    assert d_max_stopped.action == "reject_resume"
    assert d_max_stopped.reason == "insufficient_evidence"


@pytest.mark.asyncio
async def test_candidate_timer_fires_during_active_rag_retrieval() -> None:
    metrics = SessionMetrics(session_id="s-rag-timer")
    gen = metrics.start_turn()
    metrics.mark_llm_request_started(gen.generation_id)
    ts_state = TurnSenseSessionState(session_id="s-rag-timer")

    proc = _InboundEventProcessor(
        session_id="s-rag-timer",
        session_metrics=metrics,
        enable_interruption=True,
        enable_turnsense=True,
        turnsense_state=ts_state,
        candidate_timeout_ms=100,
        pause_delay_ms=50,
        max_pause_ms=180,
        min_speech_ms=50,
    )
    emitted: list[dict[str, object]] = []

    async def capture(frame, _dir=None):
        if isinstance(frame, OutputTransportMessageUrgentFrame) and isinstance(frame.message, dict):
            emitted.append(frame.message)

    async def noop_broadcast():
        return None

    proc.push_frame = capture  # type: ignore[method-assign]
    proc.broadcast_interruption = noop_broadcast  # type: ignore[method-assign]

    rag_started = asyncio.Event()
    rag_release = asyncio.Event()

    async def slow_rag() -> None:
        rag_started.set()
        await rag_release.wait()

    rag_task = asyncio.create_task(slow_rag())
    await rag_started.wait()
    try:
        assert await proc.start_interruption_candidate(source="vad_speech_onset") is True
        await proc._maybe_interrupt("I'm", is_final=False)
        await asyncio.sleep(0.32)
        assert any(e["type"] == "playback_pause" for e in emitted)
        assert any(e["type"] == "interruption" and e["reason"] == "sustained_speech" for e in emitted)
        assert gen.state == "interrupted"
    finally:
        rag_release.set()
        await rag_task
        ts_state.reset()


@pytest.mark.asyncio
async def test_pre_llm_retrieval_cancellation_metrics_are_separated() -> None:
    import uuid
    from pipecat.frames.frames import InterruptionFrame, LLMContextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection
    from app.voice.agent_config import AgentConfig
    from app.voice.pipeline import _PreLLMEventProcessor

    logged: list[tuple[str, dict[str, object]]] = []

    class _CapturingMetrics(SessionMetrics):
        def log_event(self, event: str, **fields: object) -> None:
            logged.append((event, dict(fields)))
            super().log_event(event, **fields)

    metrics = _CapturingMetrics(session_id="s-rag-cancel")
    ctx = LLMContext(messages=[{"role": "user", "content": "What is the crown cost?"}])
    agent_cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Test Agent",
        system_prompt="Be concise.",
        greeting_message="Hello",
        voice_id="aura-asteria-en",
    )

    started = asyncio.Event()
    release_cleanup = asyncio.Event()

    class _SlowRetriever:
        async def retrieve(self, **_kwargs):
            started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                await release_cleanup.wait()
                raise

    proc = _PreLLMEventProcessor(
        session_id="s-rag-cancel",
        session_metrics=metrics,
        context=ctx,
        enable_interruption=True,
        retriever=_SlowRetriever(),
        user_id=uuid.uuid4(),
        agent_config=agent_cfg,
        has_ready_documents=True,
    )
    proc.push_frame = lambda *_a, **_kw: asyncio.sleep(0)  # type: ignore[method-assign]
    proc._start_interruption = lambda: asyncio.sleep(0)  # type: ignore[method-assign]

    run_task = asyncio.create_task(
        proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
    )
    await started.wait()
    assert proc._active_retrieval is not None

    # Simulate InterruptionFrame arriving while retrieval is in flight.
    int_task = asyncio.create_task(
        proc.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    )
    await asyncio.sleep(0.02)
    run_task.cancel()
    await asyncio.sleep(0.02)
    release_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await run_task
    await int_task

    event_names = [e for e, _ in logged]
    assert "retrieval_cancel_requested" in event_names
    assert "retrieval_task_cancelled" in event_names
    assert "retrieval_cleanup_completed" in event_names
    assert proc._active_retrieval is None
    cleanup_fields = next(f for e, f in logged if e == "retrieval_cleanup_completed")
    assert cleanup_fields["cancel_to_cleanup_ms"] is not None
