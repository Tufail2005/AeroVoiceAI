"""Regression & acceptance tests for Milestone 1.3.2: barge-in & generation cancellation."""

import asyncio
import json
import time
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.config import Settings
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    SYSTEM_PROMPT,
    TranscriptSpeechTimeoutStopStrategy,
    _InboundEventProcessor,
    _OutboundEventProcessor,
    _PostTTSEventProcessor,
    _PreLLMEventProcessor,
    build_voice_pipeline,
    classify_interruption,
)
from app.voice.serializer import (
    AUDIO_OUT_SAMPLE_RATE,
    ProtocolError,
    pack_audio_envelope,
    unpack_audio_envelope,
)
from tests.test_pipeline import _FakeSTT, _FakeTTS, _FakeWebSocket


# --- Interruption classification ---

@pytest.mark.parametrize(
    "text",
    ["Stop", "wait", "Wait please.", "Hold on", "one second", "Let me finish!", "stop talking"],
)
def test_standalone_pause_commands_classified_stop_only(text: str) -> None:
    assert classify_interruption(text, is_final=False) == "stop_only"
    assert classify_interruption(text, is_final=True) == "stop_only"


@pytest.mark.parametrize(
    "text",
    [
        "Wait, I meant tomorrow.",
        "Stop, explain it simply.",
        "Actually, tell me the price instead.",
        "No, tell me the price instead.",
        "How do I stop my subscription?",
    ],
)
def test_compound_requests_and_normal_stop_question_continue(text: str) -> None:
    assert classify_interruption(text, is_final=True) == "interrupt_and_continue"
    assert classify_interruption(text, is_final=False) == "interrupt_and_continue"


@pytest.mark.parametrize("text", ["hmm", "Hmm.", "mhm", "uh-huh", "mm-hmm", "okay"])
def test_backchannels_ignored(text: str) -> None:
    assert classify_interruption(text, is_final=False) == "ignore"
    assert classify_interruption(text, is_final=True) == "ignore"


def test_single_noisy_interim_word_ignored_but_final_continues() -> None:
    assert classify_interruption("the", is_final=False) == "ignore"
    assert classify_interruption("pricing", is_final=False) == "ignore"
    assert classify_interruption("pricing", is_final=True) == "interrupt_and_continue"


# --- Binary envelope encoding / decoding ---

def test_binary_envelope_round_trip_and_validation() -> None:
    pcm = b"\x01\x02\x03\x04" * 120
    packed = pack_audio_envelope(42, pcm)
    assert packed[:4] == b"\x00\x00\x00\x2a"
    gen_id, unpacked = unpack_audio_envelope(packed)
    assert gen_id == 42
    assert unpacked == pcm

    with pytest.raises(ValueError):
        pack_audio_envelope(0, pcm)
    with pytest.raises(ProtocolError):
        unpack_audio_envelope(b"\x00\x00")
    with pytest.raises(ProtocolError):
        unpack_audio_envelope(b"\x00\x00\x00\x00" + pcm)
    with pytest.raises(ProtocolError):
        unpack_audio_envelope(b"\x00\x00\x00\x01\x00\x01\x02")


# --- Generation invalidation, duplicate suppression & FIFO safety ---

def test_invalidation_is_idempotent_and_suppresses_duplicates() -> None:
    m = SessionMetrics(session_id="sess-dup")
    g1 = m.start_turn()
    m.mark_llm_request_started(g1.generation_id)

    first = m.invalidate_active_generation(reason="user_speech")
    assert first is g1
    assert g1.state == "interrupted"
    assert m.interrupted_count == 1

    dup = m.invalidate_active_generation(reason="user_speech", generation_id=g1.generation_id)
    assert dup is None
    assert m.duplicate_interruptions_suppressed == 1
    assert m.interrupted_count == 1


def test_cancelled_fifo_bytes_cannot_corrupt_next_generation() -> None:
    m = SessionMetrics(session_id="sess-fifo-cancel")
    t1 = m.mark_final_transcript()
    m.mark_turn_committed(t1)
    g1 = m.start_generation(turn_id=t1)
    m.mark_tts_first_audio(g1.generation_id, num_bytes=960)
    m.invalidate_active_generation(reason="stop_command")

    t2 = m.mark_final_transcript()
    m.mark_turn_committed(t2)
    g2 = m.start_generation(turn_id=t2)
    m.mark_llm_request_started(g2.generation_id)

    # Cancelled g1 bytes must never be attributed to g2.
    assert m.record_audio_sent(960) is None
    assert g2.first_audio_sent_at is None
    assert m.is_generation_valid(g1.generation_id) is False
    assert m.is_generation_valid(g2.generation_id) is True


# --- Continuous speech > 2.5s hard-cap fix ---

def test_continuous_speech_exceeding_2500ms_never_forces_zero_timeout() -> None:
    strategy = TranscriptSpeechTimeoutStopStrategy(
        user_speech_timeout=0.6,
        incomplete_extra_timeout=0.9,
        max_turn_wait=2.5,
    )
    # Simulate 4 seconds of ongoing speech across multiple fragments.
    strategy._incomplete_hold_started_at = time.perf_counter() - 4.0
    strategy._text = "I want to know about the pricing for"
    assert strategy._compute_effective_timeout() == pytest.approx(0.6, abs=0.05)

    # Once the phrase finishes, ordinary 600ms timeout applies and hold resets.
    strategy._text = "I want to know about the pricing for root canals."
    assert strategy._compute_effective_timeout() == pytest.approx(0.6, abs=0.05)
    assert strategy._incomplete_hold_started_at is None


# --- Late LLM tokens, finally LLMFullResponseEndFrame & interrupted history ---

@pytest.mark.asyncio
async def test_cancelled_llm_end_frame_and_late_tokens_omitted_from_history() -> None:
    metrics = SessionMetrics(session_id="sess-late-llm")
    u1 = {"role": "user", "content": "Tell me a story."}
    context = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}, u1])

    g1 = metrics.start_generation(user_message_ref=u1)
    metrics.mark_llm_request_started(g1.generation_id)

    out_tap = _OutboundEventProcessor(
        session_id="sess-late-llm",
        session_metrics=metrics,
        context=context,
    )
    pushed: list[Frame] = []
    out_tap.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed.append(f))  # type: ignore[method-assign]

    # Token arrives before interruption.
    tok1 = LLMTextFrame(text="Once upon ")
    tok1.metadata = {"generation_id": g1.generation_id}
    await out_tap.process_frame(tok1, FrameDirection.DOWNSTREAM)

    # Interruption invalidates g1.
    metrics.invalidate_active_generation(reason="user_speech", generation_id=g1.generation_id)

    # Late token arrives after invalidation -> dropped!
    late_tok = LLMTextFrame(text="a time...")
    late_tok.metadata = {"generation_id": g1.generation_id}
    await out_tap.process_frame(late_tok, FrameDirection.DOWNSTREAM)

    # BaseOpenAILLMService emits LLMFullResponseEndFrame in finally -> must NOT commit history!
    end_frame = LLMFullResponseEndFrame()
    end_frame.metadata = {"generation_id": g1.generation_id}
    await out_tap.process_frame(end_frame, FrameDirection.DOWNSTREAM)

    assert len(context.get_messages()) == 2  # system + u1 only, no interrupted assistant reply
    assert metrics.stale_text_rejected >= 1
    assert not any(
        getattr(f, "message", {}).get("is_final") is True
        for f in pushed
        if hasattr(f, "message")
    )


# --- Late cancelled TTS audio dropped at _PostTTSEventProcessor ---

@pytest.mark.asyncio
async def test_late_cancelled_tts_audio_and_unattributed_audio_discarded() -> None:
    metrics = SessionMetrics(session_id="sess-late-tts")
    g1 = metrics.start_turn()
    metrics.bind_tts_context("ctx-1", g1.generation_id)
    metrics.invalidate_active_generation(reason="user_speech", generation_id=g1.generation_id)

    proc = _PostTTSEventProcessor(session_id="sess-late-tts", session_metrics=metrics)
    pushed: list[Frame] = []
    proc.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed.append(f))  # type: ignore[method-assign]

    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x01\x02" * 100, sample_rate=24000, num_channels=1, context_id="ctx-1"),
        FrameDirection.DOWNSTREAM,
    )
    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x03\x04" * 100, sample_rate=24000, num_channels=1, context_id="unknown"),
        FrameDirection.DOWNSTREAM,
    )

    assert pushed == []
    assert metrics.stale_frames_rejected == 2


# --- Standalone pause command suppressed after final utterance ---

@pytest.mark.asyncio
async def test_standalone_pause_suppressed_from_llm_and_context() -> None:
    metrics = SessionMetrics(session_id="sess-stop")
    context = LLMContext(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Wait."},
        ]
    )
    pre = _PreLLMEventProcessor(
        session_metrics=metrics,
        context=context,
        enable_interruption=True,
    )
    pushed: list[Frame] = []
    pre.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed.append(f))  # type: ignore[method-assign]

    await pre.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)

    assert pushed == []
    assert [m["role"] for m in context.get_messages()] == ["system"]


# --- Interruption event emitted immediately & disabled baseline ---

@pytest.mark.asyncio
async def test_inbound_emits_interruption_event_and_respects_disabled_flag() -> None:
    # Disabled baseline: never interrupts.
    m_off = SessionMetrics(session_id="sess-off")
    g_off = m_off.start_turn()
    m_off.mark_llm_request_started(g_off.generation_id)
    in_off = _InboundEventProcessor(
        session_id="sess-off", session_metrics=m_off, enable_interruption=False
    )
    pushed_off: list[Frame] = []
    in_off.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed_off.append(f))  # type: ignore[method-assign]
    in_off.broadcast_interruption = AsyncMock()  # type: ignore[method-assign]

    await in_off.process_frame(
        InterimTranscriptionFrame(text="wait", user_id="u1", timestamp="1"),
        FrameDirection.DOWNSTREAM,
    )
    assert g_off.is_terminal is False
    in_off.broadcast_interruption.assert_not_awaited()

    # Enabled: cancels immediately, emits interruption JSON, then broadcasts native interruption.
    m_on = SessionMetrics(session_id="sess-on")
    g_on = m_on.start_turn()
    m_on.mark_llm_request_started(g_on.generation_id)
    in_on = _InboundEventProcessor(
        session_id="sess-on", session_metrics=m_on, enable_interruption=True
    )
    pushed_on: list[Frame] = []
    in_on.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed_on.append(f))  # type: ignore[method-assign]
    in_on.broadcast_interruption = AsyncMock()  # type: ignore[method-assign]

    await in_on.process_frame(
        InterimTranscriptionFrame(text="wait", user_id="u1", timestamp="1"),
        FrameDirection.DOWNSTREAM,
    )
    assert g_on.state == "interrupted"
    in_on.broadcast_interruption.assert_awaited_once()
    msgs = [f.message for f in pushed_on if hasattr(f, "message")]
    assert any(
        msg["type"] == "interruption"
        and msg["generation_id"] == g_on.generation_id
        and msg["reason"] == "stop_command"
        for msg in msgs
    )

    # Duplicate interim revision does not emit a second interruption.
    await in_on.process_frame(
        InterimTranscriptionFrame(text="wait please", user_id="u1", timestamp="2"),
        FrameDirection.DOWNSTREAM,
    )
    assert in_on.broadcast_interruption.await_count == 1


# --- End-to-end mocked pipeline: interruption + compound request + disconnect ---

class _InterruptibleMockLLM(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self.calls += 1
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text=f"Reply number {self.calls}."))
            await self.push_frame(LLMFullResponseEndFrame())
            return
        await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_pipeline_interruption_then_new_generation_never_mixes_audio() -> None:
    settings = Settings(_env_file=None, enable_interruption=True)
    ws = _FakeWebSocket()
    llm = _InterruptibleMockLLM()
    tts = _FakeTTS()
    bundle = build_voice_pipeline(
        websocket=ws,
        session_id="sess-e2e-int",
        settings=settings,
        services=(_FakeSTT(), llm, tts),
    )

    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.05)

    # Turn 1 completes normally.
    await bundle.task.queue_frame(
        TranscriptionFrame(text="Hello there.", user_id="u1", timestamp="1", finalized=True)
    )
    await asyncio.sleep(0.85)
    assert llm.calls == 1

    # Turn 2: standalone "stop" should NOT trigger an LLM call.
    await bundle.task.queue_frame(
        TranscriptionFrame(text="Stop.", user_id="u1", timestamp="2", finalized=True)
    )
    await asyncio.sleep(0.85)
    assert llm.calls == 1

    # Turn 3: compound request triggers generation 2.
    await bundle.task.queue_frame(
        TranscriptionFrame(
            text="Wait, what is the price?", user_id="u1", timestamp="3", finalized=True
        )
    )
    await asyncio.sleep(0.85)
    await bundle.task.queue_frame(EndFrame())
    await asyncio.wait_for(run_task, timeout=5.0)

    assert llm.calls == 2
    seen_gens = {unpack_audio_envelope(chunk)[0] for chunk in ws.sent_bytes}
    assert seen_gens == {1, 2}
    events = [json.loads(t) for t in ws.sent_text]
    assert sum(1 for e in events if e.get("type") == "turn_completed") == 2


@pytest.mark.asyncio
async def test_output_transport_never_mixes_two_generations_in_one_chunk() -> None:
    settings = Settings(_env_file=None, enable_interruption=True)
    ws = _FakeWebSocket()
    metrics = SessionMetrics(session_id="sess-no-mix")
    g1 = metrics.start_turn()
    g2 = metrics.start_turn()
    metrics.mark_tts_first_audio(g1.generation_id, num_bytes=100)
    metrics.mark_tts_first_audio(g2.generation_id, num_bytes=100)

    bundle = build_voice_pipeline(
        websocket=ws,
        session_id="sess-no-mix",
        settings=settings,
        metrics=metrics,
        services=(_FakeSTT(), _FakeTTS(), _FakeTTS()),
    )

    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.05)

    f1 = OutputAudioRawFrame(audio=b"\x01\x01" * 100, sample_rate=AUDIO_OUT_SAMPLE_RATE, num_channels=1)
    f1.metadata = {"generation_id": g1.generation_id}
    f2 = OutputAudioRawFrame(audio=b"\x02\x02" * 100, sample_rate=AUDIO_OUT_SAMPLE_RATE, num_channels=1)
    f2.metadata = {"generation_id": g2.generation_id}
    await bundle.transport.output()._handle_frame(f1)
    await bundle.transport.output()._handle_frame(f2)
    await bundle.transport.output()._handle_frame(TTSStoppedFrame())
    await asyncio.sleep(0.15)
    await bundle.task.queue_frame(EndFrame())
    await asyncio.wait_for(run_task, timeout=5.0)

    decoded = [unpack_audio_envelope(c) for c in ws.sent_bytes]
    assert any(gid == g1.generation_id and set(pcm) == {0x01} for gid, pcm in decoded)
    assert any(gid == g2.generation_id and set(pcm) == {0x02} for gid, pcm in decoded)


@pytest.mark.asyncio
async def test_tts_context_claims_pending_generation_after_llm_finishes() -> None:
    from pipecat.frames.frames import TTSStartedFrame

    metrics = SessionMetrics(session_id="sess-late-tts-start")
    g1 = metrics.start_turn()
    metrics.mark_llm_request_started(g1.generation_id)
    metrics.enqueue_tts_generation(g1.generation_id)
    # LLM completes BEFORE Deepgram sends TTSStartedFrame.
    metrics.mark_llm_completed(g1.generation_id, assistant_text="Nice to meet you, Maya.")

    proc = _PostTTSEventProcessor(session_id="sess-late-tts-start", session_metrics=metrics)
    pushed: list[Frame] = []
    proc.push_frame = AsyncMock(side_effect=lambda f, *a, **kw: pushed.append(f))  # type: ignore[method-assign]

    await proc.process_frame(TTSStartedFrame(context_id="dg-ctx-1"), FrameDirection.DOWNSTREAM)
    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x01\x02" * 120, sample_rate=24000, num_channels=1, context_id="dg-ctx-1"),
        FrameDirection.DOWNSTREAM,
    )
    await proc.process_frame(TTSStoppedFrame(context_id="dg-ctx-1"), FrameDirection.DOWNSTREAM)

    assert g1.tts_completed_at is not None
    assert metrics.stale_frames_rejected == 0
    assert any(
        getattr(f, "message", {}).get("type") == "turn_completed"
        and getattr(f, "message", {}).get("generation_id") == g1.generation_id
        for f in pushed
        if hasattr(f, "message")
    )
    metrics.record_audio_send_succeeded(g1.generation_id, 240)
    metrics.mark_server_tx_completed(g1.generation_id)
    assert metrics.acknowledge_browser_playback_completed(g1.generation_id) is True
    assert g1.state == "completed"
