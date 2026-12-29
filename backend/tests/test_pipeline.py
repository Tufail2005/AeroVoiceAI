"""Offline tests exercising the real Pipecat pipeline frame flow and config."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.worker import ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.groq.llm import GroqLLMService

from app.config import Settings
from app.voice.pipeline import (
    SYSTEM_PROMPT,
    build_turn_strategies,
    build_voice_pipeline,
    create_default_services,
    trim_conversation_context,
)


class _FakeSTT(FrameProcessor):
    """Pass-through STT fake for offline pipeline tests."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _FakeLLM(FrameProcessor):
    """Counts LLM invocations and emits a single fixed assistant response."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self.calls += 1
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text="Hello there."))
            await self.push_frame(LLMFullResponseEndFrame())
            return
        await self.push_frame(frame, direction)


class _FakeTTS(FrameProcessor):
    """Records received text and emits raw 24 kHz PCM16 silence."""

    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self.texts.append(frame.text)
            audio = TTSAudioRawFrame(
                audio=b"\x00\x00" * 480,
                sample_rate=24000,
                num_channels=1,
            )
            audio.metadata = dict(frame.metadata) if isinstance(frame.metadata, dict) else {}
            stopped = TTSStoppedFrame()
            stopped.metadata = dict(frame.metadata) if isinstance(frame.metadata, dict) else {}
            await self.push_frame(audio)
            await self.push_frame(stopped)
            return
        await self.push_frame(frame, direction)


from starlette.websockets import WebSocketState


class _FakeWebSocket:
    """Minimal WebSocket fake matching Starlette's WebSocket API used by Pipecat."""

    def __init__(self) -> None:
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED
        self.headers = {"origin": "http://localhost:3000"}
        self.sent_bytes: list[bytes] = []
        self.sent_text: list[str] = []
        self._closed = asyncio.Event()
        self.close = AsyncMock(side_effect=self._do_close)

    async def _do_close(self, code: int = 1000, reason: str = "") -> None:
        self._closed.set()

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def send_text(self, data: str) -> None:
        self.sent_text.append(data)

    async def iter_text(self) -> Any:
        await self._closed.wait()
        if False:
            yield ""

    async def receive(self) -> dict[str, Any]:
        await self._closed.wait()
        return {"type": "websocket.disconnect", "code": 1000}


def test_turn_strategies_never_require_vad() -> None:
    strategies = build_turn_strategies()
    assert strategies.requires_vad is False


def test_default_services_configuration_and_groq_reasoning_effort() -> None:
    settings = Settings(
        _env_file=None,
        deepgram_api_key="dg-fake",
        groq_api_key="groq-fake",
    )
    stt, llm, tts = create_default_services(settings)
    assert isinstance(stt, DeepgramSTTService)
    assert stt._settings.model == "nova-3"
    assert stt._settings.language == "en"
    assert stt._settings.interim_results is True
    assert stt._encoding == "linear16"
    assert stt._channels == 1

    from app.voice.llm_provider import ResilientLLMService

    assert isinstance(llm, ResilientLLMService)
    assert llm.active_provider == "groq"
    assert llm.active_model == "openai/gpt-oss-20b"
    params = llm._build_params(
        llm._targets[0],
        {"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert params["reasoning_effort"] == "low"

    assert isinstance(tts, DeepgramTTSService)
    assert tts._settings.voice == "aura-asteria-en"
    assert tts._encoding == "linear16"


def test_groq_reasoning_content_never_reaches_tts() -> None:
    """Confirm GroqLLMService only forwards delta.content, not reasoning tokens."""
    import inspect

    from pipecat.services.openai.llm import OpenAILLMService

    src = inspect.getsource(OpenAILLMService._process_context)
    assert "delta.content" in src
    assert "reasoning_content" not in src


def test_conversation_context_trimming_preserves_system_prompt() -> None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i in range(12):
        messages.append({"role": "user", "content": f"u{i}"})
        messages.append({"role": "assistant", "content": f"a{i}"})
    context = LLMContext(messages=messages)
    trim_conversation_context(context, max_history_messages=10)
    trimmed = context.get_messages()
    assert len(trimmed) == 11
    assert trimmed[0]["role"] == "system"
    assert trimmed[1]["content"] == "u7"
    assert trimmed[-1]["content"] == "a11"


@pytest.mark.asyncio
async def test_independent_conversation_contexts_per_session() -> None:
    settings = Settings(_env_file=None)
    b1 = build_voice_pipeline(
        websocket=_FakeWebSocket(),
        session_id="s1",
        settings=settings,
        services=(_FakeSTT(), _FakeLLM(), _FakeTTS()),
    )
    b2 = build_voice_pipeline(
        websocket=_FakeWebSocket(),
        session_id="s2",
        settings=settings,
        services=(_FakeSTT(), _FakeLLM(), _FakeTTS()),
    )
    b1.context.add_message({"role": "user", "content": "Secret from session 1"})
    assert len(b1.context.get_messages()) == 2
    assert len(b2.context.get_messages()) == 1
    await b1.task.cancel()
    await b2.task.cancel()


@pytest.mark.asyncio
async def test_one_llm_call_per_utterance_and_interim_no_duplicates() -> None:
    settings = Settings(_env_file=None)
    ws = _FakeWebSocket()
    fake_llm = _FakeLLM()
    fake_tts = _FakeTTS()
    bundle = build_voice_pipeline(
        websocket=ws,
        session_id="sess-flow",
        settings=settings,
        services=(_FakeSTT(), fake_llm, fake_tts),
    )

    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.05)

    # Interim + final transcript for one utterance should trigger exactly ONE LLM call.
    await bundle.task.queue_frame(
        InterimTranscriptionFrame(text="hel", user_id="u1", timestamp="1")
    )
    await bundle.task.queue_frame(
        InterimTranscriptionFrame(text="hello", user_id="u1", timestamp="2")
    )
    await bundle.task.queue_frame(
        TranscriptionFrame(text="hello there", user_id="u1", timestamp="3", finalized=True)
    )
    # Wait past the 0.6s speech timeout fallback.
    await asyncio.sleep(0.9)
    await bundle.task.queue_frame(EndFrame())
    await asyncio.wait_for(run_task, timeout=5.0)

    assert fake_llm.calls == 1
    assert fake_tts.texts == ["Hello there."]
    assert len(ws.sent_bytes) >= 1
    from app.voice.serializer import unpack_audio_envelope

    for chunk in ws.sent_bytes:
        gen_id, pcm = unpack_audio_envelope(chunk)
        assert gen_id == 1
        assert not pcm.startswith(b"RIFF")
    assert bundle.transport._params.audio_out_auto_silence is False
    assert bundle.task._processor_unusable_policy == ProcessorUnusablePolicy.CANCEL
    # Verify deterministic turn_completed arrived after TTSStoppedFrame.
    import json

    sent_events = [json.loads(t) for t in ws.sent_text]
    assert any(e.get("type") == "turn_completed" and e.get("turn_id") == 1 for e in sent_events)


@pytest.mark.asyncio
async def test_post_tts_captures_pipecat_ttfb_metrics_frame() -> None:
    from pipecat.frames.frames import MetricsFrame
    from pipecat.metrics.metrics import TTFBMetricsData

    from app.voice.metrics import SessionMetrics
    from app.voice.pipeline import _PostTTSEventProcessor

    metrics = SessionMetrics(session_id="sess-ttfb-frame")
    rec = metrics.start_generation(turn_id=1)
    rec.tts_first_text_at = 1.0
    proc = _PostTTSEventProcessor(
        session_id="sess-ttfb-frame",
        session_metrics=metrics,
        tts_processor_name="DeepgramTTSService#0",
    )
    proc.push_frame = AsyncMock()  # type: ignore[method-assign]
    await proc.process_frame(
        MetricsFrame(
            data=[
                TTFBMetricsData(processor="DeepgramTTSService#0", value=0.0),
                TTFBMetricsData(processor="GroqLLMService#0", value=0.25),
                TTFBMetricsData(processor="DeepgramTTSService#0", value=0.123),
            ]
        ),
        FrameDirection.DOWNSTREAM,
    )
    summary = metrics.complete_turn()
    assert summary is not None
    assert summary["tts_ttfb_ms"] == 123.0
