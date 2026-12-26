"""Regression & integration tests for Milestone 1.3.3B: Silero VAD, turn ownership & TTS fence."""

import asyncio
import json
import wave
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.config import Settings
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    SYSTEM_PROMPT,
    _InboundEventProcessor,
    _PostTTSEventProcessor,
    _PreLLMEventProcessor,
    build_turn_strategies,
    build_voice_pipeline,
    classify_interruption_detailed,
)
from tests.test_pipeline import _FakeSTT, _FakeTTS, _FakeWebSocket

FIXTURE_WAV = Path(__file__).resolve().parent / "fixtures" / "audio" / "turn1_en.wav"


# 1. Exact Turn 7 orphan followed by Turn 8 -> Turn 8 never claims Turn 7.
def test_turn_7_orphan_followed_by_turn_8_resolves_explicitly() -> None:
    m = SessionMetrics(session_id="sess-orphan")

    # Turns 1..6 complete normally.
    for _ in range(6):
        tid = m.mark_final_transcript()
        msg = {"role": "user", "content": "q"}
        m.mark_turn_committed(tid, user_message_ref=msg)
        g = m.start_generation(user_message_ref=msg)
        m.acknowledge_browser_playback_completed(g.generation_id)

    # Turn 7 commits with NO LLMContextFrame (orphaned).
    t7 = m.mark_turn_committed()
    assert t7 == 7

    # Turn 8 arrives with its own user message dict.
    t8 = m.mark_final_transcript()
    assert t8 == 8
    msg8 = {"role": "user", "content": "What is AI?"}
    m.mark_turn_committed(t8, user_message_ref=msg8)
    g6 = m.start_generation(user_message_ref=msg8)

    assert g6.turn_id == 8
    ct7 = m.get_committed_turn(7)
    ct8 = m.get_committed_turn(8)
    assert ct7 is not None and ct7.status == "abandoned"
    assert ct8 is not None and ct8.status == "generated"


# 2. Consecutive identical user messages keep distinct turn IDs via object identity.
def test_consecutive_identical_user_messages_distinct_turn_ids() -> None:
    m = SessionMetrics(session_id="sess-identical")

    t1 = m.mark_final_transcript()
    msg1 = {"role": "user", "content": "Tell me more."}
    m.mark_turn_committed(t1, user_message_ref=msg1)

    t2 = m.mark_final_transcript()
    msg2 = {"role": "user", "content": "Tell me more."}  # identical text, distinct object!
    m.mark_turn_committed(t2, user_message_ref=msg2)

    assert m.resolve_turn_for_message(msg1) == t1
    g1 = m.start_generation(user_message_ref=msg1)
    assert g1.turn_id == t1

    assert m.resolve_turn_for_message(msg2) == t2
    g2 = m.start_generation(user_message_ref=msg2)
    assert g2.turn_id == t2
    assert g1.turn_id != g2.turn_id


# 3. Cancelled TTS tombstone NEVER arrives -> InterruptionFrame fence clears it before Gen 8.
@pytest.mark.asyncio
async def test_tombstone_never_arrives_cleared_at_interruption_fence() -> None:
    from pipecat.clocks.system_clock import SystemClock
    from pipecat.processors.frame_processor import FrameProcessorSetup
    from pipecat.utils.asyncio.task_manager import TaskManager

    metrics = SessionMetrics(session_id="sess-fence")

    # Gen 7 queues TTS, gets cancelled, and Deepgram NEVER sends TTSStartedFrame for Gen 7.
    g7 = metrics.start_turn()
    metrics.enqueue_tts_generation(g7.generation_id)
    metrics.invalidate_active_generation(reason="vad_speech_onset", generation_id=g7.generation_id)

    task_manager = TaskManager()
    proc = _PostTTSEventProcessor(session_id="sess-fence", session_metrics=metrics)
    await proc.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=task_manager,
            pipeline_worker=None,  # type: ignore[arg-type]
        )
    )
    try:
        pushed: list[Frame] = []
        proc.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed.append(f))  # type: ignore[method-assign]

        # Native InterruptionFrame passes through _PostTTSEventProcessor (clear fence).
        await proc.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

        # Gen 8 starts and queues TTS cleanly.
        g8 = metrics.start_turn()
        metrics.enqueue_tts_generation(g8.generation_id)

        await proc.process_frame(TTSStartedFrame(context_id="dg-ctx-8"), FrameDirection.DOWNSTREAM)
        await proc.process_frame(
            TTSAudioRawFrame(audio=b"\x08\x08" * 120, sample_rate=24000, num_channels=1, context_id="dg-ctx-8"),
            FrameDirection.DOWNSTREAM,
        )

        assert metrics._tts_context_to_gen.get("dg-ctx-8") == g8.generation_id
        assert g8.tts_first_audio_at is not None
        assert metrics.stale_frames_rejected == 0
    finally:
        await proc.cleanup()


# 4. Privacy-safe diagnostic tags on transcript classifier.
@pytest.mark.parametrize(
    "text,is_final,expected_intent,expected_tag",
    [
        ("   ", False, "ignore", "empty_interim"),
        ("   ", True, "ignore", "insufficient_evidence"),
        ("the", False, "ignore", "unstable_interim"),
        ("hmm", False, "ignore", "backchannel"),
        ("wait", False, "stop_only", "explicit_pause"),
        ("Wait, I meant tomorrow.", False, "interrupt_and_continue", "meaningful_speech"),
        ("pricing", True, "interrupt_and_continue", "meaningful_speech"),
    ],
)
def test_classify_interruption_detailed_tags(
    text: str, is_final: bool, expected_intent: str, expected_tag: str
) -> None:
    intent, tag = classify_interruption_detailed(text, is_final=is_final)
    assert intent == expected_intent
    assert tag == expected_tag


# 5. Feature flag combinations.
def test_vad_disabled_and_enabled_strategies_never_double_interrupt() -> None:
    off = build_turn_strategies(enable_vad=False)
    assert off.requires_vad is False
    assert all(not s._enable_interruptions for s in (off.start or []))

    on = build_turn_strategies(enable_vad=True)
    assert on.requires_vad is True
    assert len(on.start or []) == 2
    assert all(not s._enable_interruptions for s in (on.start or []))


# 6. Transcript-first followed by VAD detection suppresses duplicate interruption.
@pytest.mark.asyncio
async def test_transcript_first_then_vad_suppresses_duplicate() -> None:
    metrics = SessionMetrics(session_id="sess-dedup")
    g1 = metrics.start_turn()
    metrics.mark_llm_request_started(g1.generation_id)

    inbound = _InboundEventProcessor(
        session_id="sess-dedup", session_metrics=metrics, enable_interruption=True
    )
    try:
        inbound.push_frame = AsyncMock()  # type: ignore[method-assign]
        inbound.broadcast_interruption = AsyncMock()  # type: ignore[method-assign]

        # Transcript interrupts first.
        await inbound.trigger_interruption(source="interim_transcript", reason="stop_command", is_final=False)
        # VAD arrives milliseconds later -> no active interruptible generation left (no duplicate!).
        fired = await inbound.trigger_interruption(source="vad_speech_onset", reason="vad_speech_onset")

        assert fired is False
        assert g1.state == "interrupted"
        assert inbound.broadcast_interruption.await_count == 1
        assert metrics.interrupted_count == 1
    finally:
        await inbound.cleanup()


# 7. Real Silero VAD integration test: fires BEFORE delayed STT transcript!
@pytest.mark.asyncio
async def test_real_silero_vad_interrupts_before_stt_transcript() -> None:
    if not FIXTURE_WAV.exists():
        pytest.skip("turn1_en.wav fixture not found")

    settings = Settings(
        _env_file=None,
        enable_interruption=True,
        enable_vad=True,
        vad_confidence=0.65,
        vad_start_secs=0.20,
        vad_stop_secs=0.60,
        vad_min_volume=0.60,
    )
    ws = _FakeWebSocket()
    bundle = build_voice_pipeline(
        websocket=ws,
        session_id="sess-silero-real",
        settings=settings,
        services=(_FakeSTT(), _FakeTTS(), _FakeTTS()),
    )

    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.1)

    # Start an active interruptible assistant generation (no STT sent yet!).
    g1 = bundle.metrics.start_turn()
    bundle.metrics.mark_llm_request_started(g1.generation_id)

    # Stream real 16 kHz mono PCM16 speech frames (20 ms = 640 bytes) directly into pipeline.
    with wave.open(str(FIXTURE_WAV), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
    for offset in range(0, min(len(pcm), 16000 * 2 * 2), 640):
        chunk = pcm[offset : offset + 640]
        if len(chunk) == 640:
            await bundle.task.queue_frame(
                InputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1)
            )
        await asyncio.sleep(0.01)

    # Give Silero + aggregator event loop a moment to process speech onset.
    await asyncio.sleep(0.3)

    # Verify interruption fired BEFORE ANY STT transcript was delivered!
    assert g1.state == "interrupted"
    assert g1.interruption_reason == "vad_speech_onset"
    events = [json.loads(t) for t in ws.sent_text]
    assert sum(1 for e in events if e.get("type") == "interruption") == 1

    # Now deliver delayed transcript -> must NOT trigger a duplicate interruption!
    await bundle.task.queue_frame(
        InterimTranscriptionFrame(text="My name is Maya", user_id="u1", timestamp="1")
    )
    await bundle.task.queue_frame(
        TranscriptionFrame(text="My name is Maya.", user_id="u1", timestamp="2", finalized=True)
    )
    await asyncio.sleep(0.2)
    await bundle.task.queue_frame(EndFrame())
    await asyncio.wait_for(run_task, timeout=5.0)

    events_after = [json.loads(t) for t in ws.sent_text]
    assert sum(1 for e in events_after if e.get("type") == "interruption") == 1


# 8. VAD enabled with interruption disabled never cancels assistant generation.
@pytest.mark.asyncio
async def test_vad_enabled_with_interruption_disabled_never_cancels() -> None:
    if not FIXTURE_WAV.exists():
        pytest.skip("turn1_en.wav fixture not found")

    settings = Settings(
        _env_file=None,
        enable_interruption=False,
        enable_vad=True,
    )
    ws = _FakeWebSocket()
    bundle = build_voice_pipeline(
        websocket=ws,
        session_id="sess-vad-no-int",
        settings=settings,
        services=(_FakeSTT(), _FakeTTS(), _FakeTTS()),
    )

    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.1)

    g1 = bundle.metrics.start_turn()
    bundle.metrics.mark_llm_request_started(g1.generation_id)

    with wave.open(str(FIXTURE_WAV), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
    for offset in range(0, min(len(pcm), 16000 * 2 * 1), 640):
        chunk = pcm[offset : offset + 640]
        if len(chunk) == 640:
            await bundle.task.queue_frame(
                InputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1)
            )
        await asyncio.sleep(0.01)

    await asyncio.sleep(0.3)
    await bundle.task.queue_frame(EndFrame())
    await asyncio.wait_for(run_task, timeout=5.0)

    assert g1.state == "generating"
    events = [json.loads(t) for t in ws.sent_text]
    assert not any(e.get("type") == "interruption" for e in events)


# 9. Shared stateless ONNX session keeps per-session Silero VAD state strictly isolated.
@pytest.mark.asyncio
async def test_shared_silero_onnx_session_isolates_per_session_state() -> None:
    from pipecat.audio.vad.vad_analyzer import VADParams, VADState

    from app.voice.pipeline import create_session_silero_vad_analyzer

    params = VADParams(confidence=0.65, start_secs=0.15, stop_secs=0.60, min_volume=0.60)
    a1 = create_session_silero_vad_analyzer(sample_rate=16000, params=params)
    a2 = create_session_silero_vad_analyzer(sample_rate=16000, params=params)
    try:
        a1.set_sample_rate(16000)
        a2.set_sample_rate(16000)

        # Share only the stateless ONNX InferenceSession.
        assert a1._model.session is a2._model.session
        assert a1 is not a2
        assert a1._model is not a2._model
        assert a1._model._state is not a2._model._state
        assert a1._model._context is not a2._model._context
        assert a1._volume_tracker is not a2._volume_tracker

        # Feed real speech into session 1 until its recurrent & VAD state mutate.
        if FIXTURE_WAV.exists():
            with wave.open(str(FIXTURE_WAV), "rb") as wf:
                pcm = wf.readframes(wf.getnframes())
            state1 = a1._run_analyzer(pcm[: 16000 * 2])
            assert state1 in (VADState.STARTING, VADState.SPEAKING, VADState.STOPPING, VADState.QUIET)
            assert a1._windows_since_reset > 0
            assert a1._prev_volume > 0.0

        # Session 2 must remain completely clean/uncontaminated.
        assert a2._windows_since_reset == 0
        assert a2._low_confidence_windows == 0
        assert a2._vad_buffer == b""
        assert a2._prev_volume == 0.0
        assert a2._vad_state == VADState.QUIET
        assert a2._model._last_sr == 0
        assert a2._model._last_batch_size == 0
    finally:
        await a1.cleanup()
        await a2.cleanup()
