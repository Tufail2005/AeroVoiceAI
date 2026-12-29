"""Regression tests for Milestone 1.3.3A: audio delivery, lifecycle & turn attribution."""

import asyncio
import json
import time
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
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
    build_voice_pipeline,
)
from app.voice.serializer import (
    AUDIO_OUT_SAMPLE_RATE,
    PCMWebSocketSerializer,
    unpack_audio_envelope,
)
from tests.test_pipeline import _FakeSTT, _FakeTTS, _FakeWebSocket


# 1. No stale turn IDs after standalone pause suppression or consecutive pauses.
@pytest.mark.asyncio
async def test_pause_suppression_prevents_stale_turn_id_attribution() -> None:
    metrics = SessionMetrics(session_id="sess-turn-attr")

    # Turn 1 (normal)
    t1 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t1)
    ctx1 = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Hi"}])
    pre = _PreLLMEventProcessor(session_metrics=metrics, context=ctx1, enable_interruption=True)
    pre.push_frame = AsyncMock()  # type: ignore[method-assign]
    await pre.process_frame(LLMContextFrame(context=ctx1), FrameDirection.DOWNSTREAM)
    g1 = metrics.current_turn
    assert g1 is not None and g1.turn_id == t1

    # Turn 2 & Turn 3: consecutive standalone pause commands.
    t2 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t2)
    ctx2 = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Stop."}])
    pre._context = ctx2
    await pre.process_frame(LLMContextFrame(context=ctx2), FrameDirection.DOWNSTREAM)

    t3 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t3)
    ctx3 = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Wait."}])
    pre._context = ctx3
    await pre.process_frame(LLMContextFrame(context=ctx3), FrameDirection.DOWNSTREAM)

    # Turn 4 (real question) must claim turn_id == t4, NOT t2!
    t4 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t4)
    ctx4 = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "What is AI?"}])
    pre._context = ctx4
    await pre.process_frame(LLMContextFrame(context=ctx4), FrameDirection.DOWNSTREAM)

    g_latest = metrics.interruptible_generation
    assert g_latest is not None
    assert g_latest.turn_id == t4
    assert g_latest.turn_id != t2
    assert g_latest.turn_id != t3


# 2. Session cleanup abandons pending turns cleanly.
def test_session_cleanup_abandons_pending_turns() -> None:
    metrics = SessionMetrics(session_id="sess-abandon")
    t1 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t1)
    metrics.mark_cleanup_started()
    metrics.mark_cleanup_completed()
    ct = metrics.get_committed_turn(t1)
    assert ct is not None and ct.status == "abandoned"


# 3. Pending TTS context tombstone: cancelled Gen 7 cannot steal Gen 8.
@pytest.mark.asyncio
async def test_cancelled_pending_tts_tombstone_cannot_claim_next_generation() -> None:
    metrics = SessionMetrics(session_id="sess-tombstone")

    # Gen 7 queues TTS, then gets cancelled BEFORE Deepgram sends TTSStartedFrame.
    g7 = metrics.start_turn()
    metrics.mark_llm_request_started(g7.generation_id)
    metrics.enqueue_tts_generation(g7.generation_id)
    metrics.invalidate_active_generation(reason="user_speech", generation_id=g7.generation_id)

    # Gen 8 starts and queues TTS immediately.
    g8 = metrics.start_turn()
    metrics.mark_llm_request_started(g8.generation_id)
    metrics.enqueue_tts_generation(g8.generation_id)

    proc = _PostTTSEventProcessor(session_id="sess-tombstone", session_metrics=metrics)
    pushed: list[Frame] = []
    proc.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed.append(f))  # type: ignore[method-assign]

    # Delayed TTSStartedFrame + late audio from cancelled Gen 7 arrives!
    await proc.process_frame(TTSStartedFrame(context_id="dg-ctx-7"), FrameDirection.DOWNSTREAM)
    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x07\x07" * 120, sample_rate=24000, num_channels=1, context_id="dg-ctx-7"),
        FrameDirection.DOWNSTREAM,
    )
    # Gen 7 audio MUST be discarded, and dg-ctx-7 must NOT bind to g8.
    assert g8.tts_first_audio_at is None
    assert metrics.stale_frames_rejected == 1

    # Now Gen 8's real TTSStartedFrame + audio arrives -> claims g8 cleanly!
    await proc.process_frame(TTSStartedFrame(context_id="dg-ctx-8"), FrameDirection.DOWNSTREAM)
    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x08\x08" * 120, sample_rate=24000, num_channels=1, context_id="dg-ctx-8"),
        FrameDirection.DOWNSTREAM,
    )
    assert metrics._tts_context_to_gen.get("dg-ctx-8") == g8.generation_id
    assert g8.tts_first_audio_at is not None


# 4. Interruption allowed while awaiting browser playback acknowledgement.
@pytest.mark.asyncio
async def test_interruption_works_while_awaiting_browser_playback_ack() -> None:
    metrics = SessionMetrics(session_id="sess-ack-int")
    g1 = metrics.start_turn()
    metrics.mark_llm_request_started(g1.generation_id)
    metrics.mark_llm_completed(g1.generation_id, assistant_text="Here is a long reply.")
    metrics.mark_tts_first_audio(g1.generation_id, num_bytes=960)
    metrics.mark_tts_synthesis_completed(g1.generation_id)
    metrics.mark_server_tx_completed(g1.generation_id)
    assert g1.state == "awaiting_playback_ack"
    assert metrics.interruptible_generation is g1

    inbound = _InboundEventProcessor(
        session_id="sess-ack-int", session_metrics=metrics, enable_interruption=True
    )
    pushed: list[Frame] = []
    inbound.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed.append(f))  # type: ignore[method-assign]
    inbound.broadcast_interruption = AsyncMock()  # type: ignore[method-assign]

    await inbound.process_frame(
        InterimTranscriptionFrame(text="wait", user_id="u1", timestamp="1"),
        FrameDirection.DOWNSTREAM,
    )
    assert g1.state == "interrupted"
    inbound.broadcast_interruption.assert_awaited_once()
    # Late playback_completed ack after interruption is ignored cleanly.
    assert metrics.acknowledge_browser_playback_completed(g1.generation_id) is False
    assert g1.state == "interrupted"


# 5. Delayed and duplicate browser playback_completed acknowledgements are safe.
@pytest.mark.asyncio
async def test_playback_completed_ack_deserialization_and_idempotency() -> None:
    acked: list[int] = []
    serializer = PCMWebSocketSerializer(
        session_id="sess-ack",
        on_playback_completed=acked.append,
    )
    assert await serializer.deserialize('{"type":"playback_completed","generation_id":3}') == []
    assert acked == [3]
    # Invalid generation_id ignored cleanly without error.
    assert await serializer.deserialize('{"type":"playback_completed","generation_id":0}') == []
    assert acked == [3]

    metrics = SessionMetrics(session_id="sess-ack")
    g1 = metrics.start_turn()
    metrics.mark_tts_first_audio(g1.generation_id, num_bytes=960)
    metrics.record_audio_send_succeeded(g1.generation_id, 960)
    metrics.mark_server_tx_completed(g1.generation_id)
    assert metrics.acknowledge_browser_playback_completed(g1.generation_id) is True
    assert g1.state == "completed"
    # Duplicate ack is harmless.
    assert metrics.acknowledge_browser_playback_completed(g1.generation_id) is False


# 6. Aggregated stale audio summary collapses 102 discards into 1 summary entry.
def test_stale_audio_discards_are_aggregated_per_generation() -> None:
    metrics = SessionMetrics(session_id="sess-agg")
    for _ in range(102):
        metrics.record_stale_audio_discarded(3, num_bytes=1920, reason="cancelled_generation")
    assert metrics.stale_frames_rejected == 102
    summaries = metrics.flush_stale_audio_summaries()
    assert len(summaries) == 1
    assert summaries[0]["generation_id"] == 3
    assert summaries[0]["discarded_frames"] == 102
    assert summaries[0]["discarded_bytes"] == 102 * 1920
    # Second flush is empty.
    assert metrics.flush_stale_audio_summaries() == []


# 7. Stale pacing clock from prior generation never delays isolated new generation.
@pytest.mark.asyncio
async def test_new_generation_resets_stale_pacing_clock_and_flushes_partial_chunk() -> None:
    settings = Settings(_env_file=None, enable_interruption=True)
    ws = _FakeWebSocket()
    metrics = SessionMetrics(session_id="sess-fast-tx")
    g1 = metrics.start_turn()
    metrics.mark_tts_first_audio(g1.generation_id, num_bytes=200)

    bundle = build_voice_pipeline(
        websocket=ws,
        session_id="sess-fast-tx",
        settings=settings,
        metrics=metrics,
        services=(_FakeSTT(), _FakeTTS(), _FakeTTS()),
    )

    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.05)

    # Simulate stale pacing clock 9 seconds in the future left behind by prior turn.
    bundle.transport.output()._next_send_time = time.monotonic() + 9.0
    start = time.perf_counter()

    # Short partial chunk (< 1920 bytes) followed by TTSStoppedFrame.
    frame = OutputAudioRawFrame(
        audio=b"\x01\x02" * 100,
        sample_rate=AUDIO_OUT_SAMPLE_RATE,
        num_channels=1,
    )
    frame.metadata = {"generation_id": g1.generation_id}
    await bundle.transport.output()._handle_frame(frame)
    await bundle.transport.output()._handle_frame(TTSStoppedFrame())
    await asyncio.sleep(0.15)
    elapsed = time.perf_counter() - start

    await bundle.task.queue_frame(EndFrame())
    await asyncio.wait_for(run_task, timeout=5.0)

    assert len(ws.sent_bytes) == 1
    gen_id, pcm = unpack_audio_envelope(ws.sent_bytes[0])
    assert gen_id == g1.generation_id
    assert len(pcm) == 200
    assert elapsed < 1.0  # Did NOT wait 9 seconds!


# 8. Multi-token streaming after TTSStartedFrame never re-enqueues a stale slot.
def test_enqueue_tts_generation_skips_already_bound_generation() -> None:
    metrics = SessionMetrics(session_id="sess-no-reenqueue")
    g1 = metrics.start_turn()
    metrics.enqueue_tts_generation(g1.generation_id)
    assert metrics.claim_pending_tts_generation("dg-ctx-1") == g1.generation_id
    # Subsequent LLM tokens for g1 must NOT re-enqueue g1.
    metrics.enqueue_tts_generation(g1.generation_id)
    metrics.enqueue_tts_generation(g1.generation_id)
    assert len(metrics._pending_tts_slots) == 0

    metrics.mark_server_tx_completed(g1.generation_id)
    metrics.acknowledge_browser_playback_completed(g1.generation_id)

    g2 = metrics.start_turn()
    metrics.enqueue_tts_generation(g2.generation_id)
    assert metrics.claim_pending_tts_generation("dg-ctx-2") == g2.generation_id
    assert metrics._tts_context_to_gen["dg-ctx-2"] == g2.generation_id
