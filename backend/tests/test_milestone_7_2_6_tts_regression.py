"""P0 Regression tests for StreamingDeepgramTTSService + PhraseStreamAggregator
exercising the REAL Pipecat TTSService frame-processing lifecycle.

Mocks ONLY the external Deepgram WebSocket transport; never mocks
PhraseStreamAggregator or bypasses TTSService.process_frame().
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.text.base_text_aggregator import TextType

from app.voice.metrics import SessionMetrics
from app.voice.streaming_tts import PhraseStreamAggregator, StreamingDeepgramTTSService


class _MockDeepgramWebSocket:
    """In-memory mock Deepgram TTS WebSocket that emits 24kHz PCM + Flushed/Cleared."""

    def __init__(self) -> None:
        self.state = None
        self.sent: list[dict[str, Any]] = []
        self._incoming: asyncio.Queue[bytes | str | None] = asyncio.Queue()
        self.response = None

    async def send(self, payload: str) -> None:
        msg = json.loads(payload)
        self.sent.append(msg)
        msg_type = msg.get("type")
        if msg_type == "Speak":
            # Emit 4800 bytes (100 ms of 24 kHz 16-bit mono PCM).
            await self._incoming.put(b"\x01\x00" * 2400)
        elif msg_type == "Flush":
            await self._incoming.put(json.dumps({"type": "Flushed", "sequence_id": len(self.sent)}))
        elif msg_type == "Clear":
            await self._incoming.put(json.dumps({"type": "Cleared", "sequence_id": len(self.sent)}))
        elif msg_type == "Close":
            await self._incoming.put(None)

    async def close(self) -> None:
        await self._incoming.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes | str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


async def _setup_real_tts(
    *,
    flush_per_phrase: bool = True,
    max_flushes: int = 20,
    on_tts_submit: Any | None = None,
) -> tuple[StreamingDeepgramTTSService, _MockDeepgramWebSocket, list[Frame]]:
    ws = _MockDeepgramWebSocket()
    pushed: list[Frame] = []

    tts = StreamingDeepgramTTSService(
        api_key="mock-key",
        sample_rate=24000,
        encoding="linear16",
        flush_per_phrase=flush_per_phrase,
        max_flushes_per_window=max_flushes,
        flush_window_seconds=60.0,
        reserve_for_final_flushes=4,
        on_tts_submit=on_tts_submit,
    )

    async def _fake_ws_connect(*_args: Any, **_kwargs: Any) -> _MockDeepgramWebSocket:
        return ws

    tts._websocket_connect = _fake_ws_connect  # type: ignore[method-assign]

    async def _capture_push(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    tts.push_frame = _capture_push  # type: ignore[method-assign]

    tm = TaskManager(loop=asyncio.get_running_loop())
    await tts.setup(FrameProcessorSetup(clock=SystemClock(), task_manager=tm, pipeline_worker=None))
    await tts.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    return tts, ws, pushed


@pytest.mark.asyncio
async def test_phrase_stream_aggregator_initializes_base_contract() -> None:
    agg = PhraseStreamAggregator()
    assert agg.aggregation_type == TextType.SENTENCE
    assert isinstance(agg.language, str) and len(agg.language) >= 2
    agg.set_language("en-IN")
    assert isinstance(agg.language, str)


@pytest.mark.asyncio
async def test_real_pipecat_greeting_and_streaming_llm_produce_pcm_no_attribute_error() -> None:
    tts, ws, pushed = await _setup_real_tts()
    try:
        # 1. Greeting via TTSSpeakFrame (exact path that crashed in session 704ec4b0...)
        await tts.process_frame(
            TTSSpeakFrame(text="Hello, welcome to SmileCare Dental.", append_to_context=False),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.15)

        errors = [f for f in pushed if isinstance(f, ErrorFrame)]
        audio_frames = [f for f in pushed if isinstance(f, TTSAudioRawFrame)]
        assert not errors, f"Unexpected ErrorFrame(s): {[e.error for e in errors]}"
        assert len(audio_frames) >= 1
        assert sum(len(f.audio) for f in audio_frames) > 0
        assert any(isinstance(f, TTSStartedFrame) for f in pushed)
        assert any(isinstance(f, TTSStoppedFrame) for f in pushed)

        # 2. Normal multi-sentence streaming LLM response
        pushed.clear()
        await tts.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        for chunk in (
            "I have two openings tomorrow, ",
            "2:00 PM with Dr. Priya Nair ",
            "and 3:30 PM with Dr. Arjun Rao. ",
            "Which one works for you?",
        ):
            await tts.process_frame(LLMTextFrame(chunk), FrameDirection.DOWNSTREAM)
        await tts.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.25)

        errors = [f for f in pushed if isinstance(f, ErrorFrame)]
        audio_frames = [f for f in pushed if isinstance(f, TTSAudioRawFrame)]
        assert not errors, f"Unexpected ErrorFrame(s): {[e.error for e in errors]}"
        assert sum(len(f.audio) for f in audio_frames) > 0
        assert any(isinstance(f, TTSStoppedFrame) for f in pushed)
        # Budget: strictly <= 20 flushes / 60s
        assert tts.flush_stats()["in_window"] <= 20

        # 3. Interruption followed by a fresh response
        pushed.clear()
        await tts.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await tts.process_frame(
            LLMTextFrame("Sure, let me tell you about our cleaning options, "),
            FrameDirection.DOWNSTREAM,
        )
        await tts.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.1)

        await tts.process_frame(
            TTSSpeakFrame(text="No problem, what else can I check?", append_to_context=False),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.15)
        errors = [f for f in pushed if isinstance(f, ErrorFrame)]
        audio_frames = [f for f in pushed if isinstance(f, TTSAudioRawFrame)]
        assert not errors
        assert sum(len(f.audio) for f in audio_frames) > 0
    finally:
        await tts.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        await tts.cleanup()


def test_stale_tts_ttfb_cannot_attach_to_generation_before_tts_start() -> None:
    metrics = SessionMetrics(session_id="704ec4b085cf4767acaf7907e66948f8")
    g1 = metrics.start_generation(turn_id=1)
    # Simulate greeting failing with no audio.
    metrics.mark_generation_failed(g1.generation_id, error_code="tts_no_audio")

    # Gen 2 starts (LLM has NOT yet submitted text to TTS).
    g2 = metrics.start_generation(turn_id=2)
    assert g2.tts_first_text_at is None
    assert g2.first_tts_submission_at is None
    assert g2.tts_first_audio_at is None

    # A stale TTFBMetricsData arrives without generation_id/context_id (from failed greeting!).
    metrics.record_tts_ttfb_ms(20536.15)
    assert g2.tts_ttfb_ms is None
