"""Regression tests for Milestone 7.2.3 — Gemini Streaming STT, recovery, voice selection & confirmation."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.stt_service import STTService
from pipecat.utils.asyncio.task_manager import TaskManager, TaskManagerParams

from app.config import Settings
from app.tools.confirmation import classify_confirmation_intent
from app.voice.agent_config import AgentConfig
from app.voice.pipeline import (
    EmptyTranscriptRecoveryState,
    compose_system_prompt,
)
from app.voice.stt_provider import (
    GeminiLiveSTTService,
    MAX_OUTBOUND_AUDIO_QUEUE,
    ResilientSTTService,
    build_agent_vocabulary,
    classify_stt_error,
)
from app.voices import ALLOWED_VOICE_IDS, is_allowed_voice


class _FakeWS:
    def __init__(self, messages: list[str] | None = None) -> None:
        self.sent: list[str] = []
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        for m in messages or []:
            self._queue.put_nowait(m)
        self.closed = False

    async def send(self, data: str) -> None:
        self.sent.append(data)

    async def recv(self) -> str:
        return await self._queue.get()

    async def close(self) -> None:
        self.closed = True


class _StubSTT(STTService):
    def __init__(self, *, fail_connect: bool = False, on_fatal=None, sample_rate: int = 16000) -> None:
        super().__init__(sample_rate=sample_rate)
        self.fail_connect = fail_connect
        self.on_fatal = on_fatal
        self.is_connected = False
        self.has_active_utterance = False
        self.audio_chunks: list[bytes] = []
        self.disconnected = False
        self.setup_calls = 0
        self.start_calls = 0
        self.cleanup_calls = 0

    async def setup(self, setup: FrameProcessorSetup) -> None:
        self.setup_calls += 1
        await super().setup(setup)

    async def start(self, frame: StartFrame) -> None:
        self.start_calls += 1
        await super().start(frame)
        self.is_connected = not self.fail_connect

    async def run_stt(self, audio: bytes):
        self.audio_chunks.append(audio)
        return
        yield  # pragma: no cover

    async def _disconnect(self) -> None:
        self.disconnected = True
        self.is_connected = False

    async def cleanup(self) -> None:
        self.cleanup_calls += 1
        await super().cleanup()


def _make_setup(sample_rate: int = 16000) -> FrameProcessorSetup:
    tm = TaskManager()
    tm.setup(TaskManagerParams(loop=asyncio.get_running_loop()))
    return FrameProcessorSetup(
        clock=SystemClock(),
        task_manager=tm,
        pipeline_worker=None,  # type: ignore[arg-type]
        audio_in_sample_rate=sample_rate,
        audio_out_sample_rate=24000,
    )


class _FrameCollector(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.frames: list[object] = []

    async def process_frame(self, frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)


def _pcm16_20ms_frame(sample_rate: int = 16000, byte_val: int = 0) -> InputAudioRawFrame:
    # 20 ms mono PCM16 @ 16000 Hz = 320 samples = 640 bytes.
    return InputAudioRawFrame(
        audio=bytes([byte_val & 0xFF]) * 640,
        sample_rate=sample_rate,
        num_channels=1,
    )


def test_config_stt_defaults_and_backward_compatibility() -> None:
    s = Settings(_env_file=None, deepgram_api_key="dg-test", groq_api_key="g-test")
    assert s.stt_primary_provider == "deepgram"
    assert s.gemini_stt_model == "gemini-transcribe-live-1"
    assert s.gemini_stt_language == "en-IN"
    assert s.gemini_stt_mode == "VERBATIM"
    assert s.stt_fallback_enabled is False
    s.validate_provider_credentials()


def test_config_gemini_without_fallback_requires_gemini_key() -> None:
    s = Settings(
        _env_file=None,
        deepgram_api_key="dg-test",
        groq_api_key="g-test",
        stt_primary_provider="gemini",
        stt_fallback_enabled=False,
    )
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        s.validate_provider_credentials()


def test_allowed_voices_include_aura_2_recommendations() -> None:
    for voice in ("aura-2-vesta-en", "aura-2-andromeda-en", "aura-2-thalia-en"):
        assert voice in ALLOWED_VOICE_IDS
        assert is_allowed_voice(voice)


def test_build_agent_vocabulary_bounded_and_no_hardcoded_names() -> None:
    cfg = AgentConfig(
        agent_id="a1",
        organization_id="o1",
        name="SmileCraft Dental",
        system_prompt="You assist patients at SmileCraft in Bengaluru with Dr. Sharma.",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )
    vocab = build_agent_vocabulary(cfg, enabled_tools={"check_appointment_availability"}, max_terms=8)
    assert len(vocab) <= 8
    assert "SmileCraft Dental" in vocab
    assert all(v.lower() != "tufail" for v in vocab)


def test_classify_stt_error_codes() -> None:
    assert classify_stt_error(TimeoutError("timed out"))[0] == "provider_timeout"
    assert classify_stt_error(RuntimeError("HTTP 429 quota exceeded"))[0] == "provider_rate_limited"
    assert classify_stt_error(RuntimeError("401 unauthorized api key"))[0] == "provider_authentication_failed"
    assert classify_stt_error(ConnectionError("dropped"))[0] == "connection_failed"


async def test_gemini_stt_setup_header_interim_final_and_dedup() -> None:
    captured: dict[str, object] = {}
    ws = _FakeWS(messages=[json.dumps({"setupComplete": {}})])

    async def fake_connect(url, additional_headers=None, **kwargs):
        captured["url"] = url
        captured["headers"] = additional_headers
        return ws

    emitted: list[object] = []
    stt = GeminiLiveSTTService(
        api_key="secret-gem-key",
        model="gemini-transcribe-live-1",
        language="en-IN",
        mode="VERBATIM",
        custom_vocabulary=["SmileCraft"],
        ws_connect=fake_connect,
    )
    stt.push_frame = AsyncMock(side_effect=lambda f, *a: emitted.append(f))  # type: ignore[method-assign]

    await stt.start(StartFrame())
    assert "secret-gem-key" not in str(captured["url"])
    assert captured["headers"] == {"x-goog-api-key": "secret-gem-key"}

    setup_msg = json.loads(ws.sent[0])
    assert setup_msg["setup"]["model"] == "models/gemini-transcribe-live-1"
    assert setup_msg["setup"]["inputAudioTranscription"]["mode"] == "VERBATIM"
    assert setup_msg["setup"]["inputAudioTranscription"]["languageCodes"] == ["en-IN"]
    assert setup_msg["setup"]["inputAudioTranscription"]["customVocabulary"] == ["SmileCraft"]

    await stt._handle_server_message(
        json.dumps({"serverContent": {"interimInputTranscription": {"text": "My name"}}})
    )
    await stt._handle_server_message(
        json.dumps({"serverContent": {"inputTranscription": {"text": "My name is Tufail."}}})
    )
    # Duplicate final within dedup window must be suppressed.
    await stt._handle_server_message(
        json.dumps({"serverContent": {"inputTranscription": {"text": "My name is Tufail."}}})
    )
    await stt._disconnect()

    interims = [f for f in emitted if isinstance(f, InterimTranscriptionFrame)]
    finals = [f for f in emitted if isinstance(f, TranscriptionFrame)]
    assert len(interims) == 1 and interims[0].text == "My name"
    assert len(finals) == 1 and finals[0].text == "My name is Tufail."


async def test_gemini_stt_bounded_audio_queue_drops_oldest() -> None:
    ws = _FakeWS(messages=[json.dumps({"setupComplete": {}})])

    async def fake_connect(url, **kwargs):
        return ws

    stt = GeminiLiveSTTService(api_key="k", ws_connect=fake_connect)
    stt._connected = True
    # Push more frames than queue capacity without starting sender loop.
    for i in range(MAX_OUTBOUND_AUDIO_QUEUE + 5):
        async for _ in stt.run_stt(bytes([i % 256]) * 4):
            pass
    assert stt._audio_queue.qsize() == MAX_OUTBOUND_AUDIO_QUEUE
    assert stt.dropped_audio_frames == 5


async def test_resilient_stt_falls_back_to_deepgram_without_dual_streaming() -> None:
    dg_stub = _StubSTT()
    gem_holder: list[_StubSTT] = []

    def make_gem(on_fatal):
        g = _StubSTT(fail_connect=False, on_fatal=on_fatal)
        gem_holder.append(g)
        return g

    emitted: list[object] = []
    svc = ResilientSTTService(
        session_id="sess-1",
        primary_provider="gemini",
        primary_model="gemini-transcribe-live-1",
        fallback_enabled=True,
        gemini_factory=make_gem,
        deepgram_factory=lambda: dg_stub,
        fallback_model="nova-3",
    )
    svc.push_frame = AsyncMock(side_effect=lambda f, *a: emitted.append(f))  # type: ignore[method-assign]

    await svc.setup(_make_setup(16000))
    await svc.start(StartFrame())
    assert svc.effective_provider == "gemini"
    assert svc.fallback_active is False
    assert gem_holder[0].setup_calls == 1
    assert gem_holder[0].start_calls == 1
    assert gem_holder[0].sample_rate == 16000
    assert dg_stub.is_connected is False
    assert dg_stub.setup_calls == 0

    # Audio goes ONLY to Gemini.
    async for _ in svc.run_stt(b"\x01\x02"):
        pass
    assert len(gem_holder[0].audio_chunks) == 1
    assert len(dg_stub.audio_chunks) == 0

    # Simulate Gemini 429 rate limit mid-session.
    await svc._on_gemini_fatal("provider_rate_limited", None)
    assert svc.effective_provider == "deepgram"
    assert svc.fallback_active is True
    assert svc.fallback_reason == "provider_rate_limited"
    assert gem_holder[0].disconnected is True
    assert gem_holder[0].cleanup_calls == 1
    assert dg_stub.setup_calls == 1
    assert dg_stub.start_calls == 1
    assert dg_stub.sample_rate == 16000

    # Subsequent audio goes ONLY to Deepgram.
    async for _ in svc.run_stt(b"\x03\x04"):
        pass
    assert len(gem_holder[0].audio_chunks) == 1
    assert len(dg_stub.audio_chunks) == 1

    status_msgs = [
        f.message for f in emitted if isinstance(f, OutputTransportMessageUrgentFrame)
    ]
    assert status_msgs[-1]["component"] == "stt"
    assert status_msgs[-1]["status"] == "fallback"
    assert status_msgs[-1]["provider"] == "deepgram"


def test_empty_transcript_recovery_state_guards() -> None:
    st = EmptyTranscriptRecoveryState(max_consecutive=1)

    # Sustained speech no transcript -> empty_transcript triggers exactly once.
    st.record_interruption_confirmed(generation_id=1, reason="sustained_speech_no_transcript")
    assert st.should_prompt_recovery(abandon_reason="empty_transcript") is True
    st.mark_prompt_sent()

    # Noise loop guard: second empty interruption does NOT prompt again.
    st.record_interruption_confirmed(generation_id=2, reason="sustained_speech_no_transcript")
    assert st.should_prompt_recovery(abandon_reason="empty_transcript") is False

    # Valid transcript resets the loop guard.
    st.record_valid_transcript()
    st.record_interruption_confirmed(generation_id=3, reason="sustained_speech_no_transcript")
    assert st.should_prompt_recovery(abandon_reason="empty_transcript") is True

    # Explicit stop command never triggers a "repeat it" prompt.
    st.record_interruption_confirmed(generation_id=4, reason="stop_command")
    assert st.should_prompt_recovery(abandon_reason="empty_transcript") is False


def test_confirmation_intent_preserves_yes_variants_and_catches_name_corrections() -> None:
    assert classify_confirmation_intent("yes", is_final=True) == "confirm"
    assert classify_confirmation_intent("yeah", is_final=True) == "confirm"
    assert classify_confirmation_intent("yep", is_final=True) == "confirm"
    assert classify_confirmation_intent("yes", is_final=False) == "none"
    assert classify_confirmation_intent("No, that's incorrect.", is_final=True) == "decline"
    assert classify_confirmation_intent("Please change my name to Ahmed.", is_final=True) == "change_details"
    assert classify_confirmation_intent("Let me spell it.", is_final=True) == "change_details"


def test_natural_voice_prompt_rules_present() -> None:
    prompt = compose_system_prompt(None)
    assert "8–20 spoken words" in prompt
    assert "30 words" in prompt
    assert "one question at a time" in prompt.lower()
    assert "spells out a name" in prompt.lower()


# ---------------------------------------------------------------------------
# Real Pipecat Pipeline lifecycle regression tests (A–I)
# ---------------------------------------------------------------------------


async def _run_pipeline_with_stt(
    stt: ResilientSTTService,
    frames: list[object],
    *,
    before_audio: object = None,
) -> tuple[_FrameCollector, _FrameCollector]:
    upstream_errors = _FrameCollector()
    downstream = _FrameCollector()
    pipeline = Pipeline([upstream_errors, stt, downstream])
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            enable_metrics=False,
            enable_usage_metrics=False,
        ),
        idle_timeout_secs=None,
        check_dangling_tasks=True,
    )
    runner = PipelineRunner(handle_sigint=False, handle_sigterm=False, check_dangling_tasks=True)

    async def _feed() -> None:
        await asyncio.sleep(0.02)
        if before_audio is not None:
            res = before_audio()
            if asyncio.iscoroutine(res):
                await res
        for frame in frames:
            await task.queue_frame(frame)  # type: ignore[arg-type]
        await task.queue_frame(EndFrame())

    feeder = asyncio.create_task(_feed())
    await runner.run(task)
    await feeder
    return upstream_errors, downstream


async def test_lifecycle_a_gemini_primary_1000_frames_no_sample_rate_errors() -> None:
    ws = _FakeWS(messages=[json.dumps({"setupComplete": {}})])
    gem_holder: list[GeminiLiveSTTService] = []

    async def fake_connect(url, **kwargs):
        return ws

    def make_gem(on_fatal):
        g = GeminiLiveSTTService(
            api_key="k-test",
            sample_rate=16000,
            on_fatal_error=on_fatal,
            ws_connect=fake_connect,
        )
        gem_holder.append(g)
        return g

    svc = ResilientSTTService(
        session_id="life-a",
        primary_provider="gemini",
        primary_model="gemini-transcribe-live-1",
        fallback_enabled=True,
        gemini_factory=make_gem,
        deepgram_factory=_StubSTT,
        sample_rate=16000,
    )
    frames = [_pcm16_20ms_frame(16000, i) for i in range(1000)]
    upstream, downstream = await _run_pipeline_with_stt(svc, frames)

    errors = [f for f in upstream.frames if isinstance(f, ErrorFrame)]
    start_frames = [f for f in downstream.frames if isinstance(f, StartFrame)]
    assert errors == []
    assert len(start_frames) == 1
    assert len(gem_holder) == 1
    assert gem_holder[0].sample_rate == 16000
    assert svc.sample_rate == 16000
    assert ws.closed is True
    assert gem_holder[0]._send_task is None
    assert gem_holder[0]._recv_task is None


async def test_lifecycle_b_deepgram_primary_initialization() -> None:
    dg_holder: list[_StubSTT] = []

    def make_dg():
        d = _StubSTT(sample_rate=16000)
        dg_holder.append(d)
        return d

    svc = ResilientSTTService(
        session_id="life-b",
        primary_provider="deepgram",
        primary_model="nova-3",
        fallback_enabled=False,
        gemini_factory=None,
        deepgram_factory=make_dg,
        sample_rate=16000,
    )
    upstream, downstream = await _run_pipeline_with_stt(
        svc, [_pcm16_20ms_frame(16000, i) for i in range(10)]
    )
    assert [f for f in upstream.frames if isinstance(f, ErrorFrame)] == []
    assert len([f for f in downstream.frames if isinstance(f, StartFrame)]) == 1
    assert len(dg_holder) == 1
    assert dg_holder[0].setup_calls == 1
    assert dg_holder[0].start_calls == 1
    assert dg_holder[0].sample_rate == 16000
    assert len(dg_holder[0].audio_chunks) == 10
    assert dg_holder[0].cleanup_calls == 1


async def test_lifecycle_c_gemini_connect_failure_falls_back_to_deepgram() -> None:
    gem_holder: list[_StubSTT] = []
    dg_holder: list[_StubSTT] = []

    def make_gem(on_fatal):
        g = _StubSTT(fail_connect=True, on_fatal=on_fatal, sample_rate=16000)
        gem_holder.append(g)
        return g

    def make_dg():
        d = _StubSTT(sample_rate=16000)
        dg_holder.append(d)
        return d

    svc = ResilientSTTService(
        session_id="life-c",
        primary_provider="gemini",
        primary_model="gemini-transcribe-live-1",
        fallback_enabled=True,
        gemini_factory=make_gem,
        deepgram_factory=make_dg,
        sample_rate=16000,
    )
    upstream, downstream = await _run_pipeline_with_stt(
        svc, [_pcm16_20ms_frame(16000, i) for i in range(15)]
    )
    assert [f for f in upstream.frames if isinstance(f, ErrorFrame)] == []
    assert len([f for f in downstream.frames if isinstance(f, StartFrame)]) == 1
    assert svc.effective_provider == "deepgram"
    assert svc.fallback_active is True
    assert len(dg_holder) == 1
    assert dg_holder[0].setup_calls == 1
    assert dg_holder[0].start_calls == 1
    assert dg_holder[0].sample_rate == 16000
    assert len(dg_holder[0].audio_chunks) == 15
    assert gem_holder[0].cleanup_calls == 1
    assert dg_holder[0].cleanup_calls == 1


async def test_lifecycle_d_gemini_mid_session_failure_falls_back_to_deepgram() -> None:
    gem_holder: list[_StubSTT] = []
    dg_holder: list[_StubSTT] = []

    def make_gem(on_fatal):
        g = _StubSTT(fail_connect=False, on_fatal=on_fatal, sample_rate=16000)
        gem_holder.append(g)
        return g

    def make_dg():
        d = _StubSTT(sample_rate=16000)
        dg_holder.append(d)
        return d

    svc = ResilientSTTService(
        session_id="life-d",
        primary_provider="gemini",
        primary_model="gemini-transcribe-live-1",
        fallback_enabled=True,
        gemini_factory=make_gem,
        deepgram_factory=make_dg,
        sample_rate=16000,
    )
    upstream_errors = _FrameCollector()
    downstream = _FrameCollector()
    pipeline = Pipeline([upstream_errors, svc, downstream])
    task = PipelineTask(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        idle_timeout_secs=None,
        check_dangling_tasks=True,
    )
    runner = PipelineRunner(handle_sigint=False, handle_sigterm=False, check_dangling_tasks=True)

    async def _feed() -> None:
        await asyncio.sleep(0.02)
        for i in range(5):
            await task.queue_frame(_pcm16_20ms_frame(16000, i))
        await asyncio.sleep(0.02)
        await svc._on_gemini_fatal("provider_rate_limited", None)
        for i in range(5, 10):
            await task.queue_frame(_pcm16_20ms_frame(16000, i))
        await task.queue_frame(EndFrame())

    feeder = asyncio.create_task(_feed())
    await runner.run(task)
    await feeder

    assert [f for f in upstream_errors.frames if isinstance(f, ErrorFrame)] == []
    assert len(gem_holder[0].audio_chunks) == 5
    assert len(dg_holder[0].audio_chunks) == 5
    assert dg_holder[0].setup_calls == 1
    assert dg_holder[0].start_calls == 1
    assert dg_holder[0].sample_rate == 16000
    assert gem_holder[0].disconnected is True
    assert gem_holder[0].cleanup_calls == 1
    assert dg_holder[0].cleanup_calls == 1


async def test_lifecycle_e_five_sequential_reconnects() -> None:
    for idx in range(5):
        dg_holder: list[_StubSTT] = []
        ws = _FakeWS(messages=[json.dumps({"setupComplete": {}})])

        async def fake_connect(url, _ws=ws, **kwargs):
            return _ws

        def make_gem(on_fatal, _fc=fake_connect):
            return GeminiLiveSTTService(api_key="k", sample_rate=16000, on_fatal_error=on_fatal, ws_connect=_fc)

        def make_dg(_h=dg_holder):
            d = _StubSTT(sample_rate=16000)
            _h.append(d)
            return d

        svc = ResilientSTTService(
            session_id=f"life-e-{idx}",
            primary_provider="gemini",
            primary_model="gemini-transcribe-live-1",
            fallback_enabled=True,
            gemini_factory=make_gem,
            deepgram_factory=make_dg,
            sample_rate=16000,
        )
        upstream, _ = await _run_pipeline_with_stt(svc, [_pcm16_20ms_frame(16000, idx)])
        assert [f for f in upstream.frames if isinstance(f, ErrorFrame)] == []
        assert ws.closed is True


async def test_lifecycle_f_audio_arriving_during_initialization_is_safe() -> None:
    dg_holder: list[_StubSTT] = []
    svc = ResilientSTTService(
        session_id="life-f",
        primary_provider="deepgram",
        primary_model="nova-3",
        fallback_enabled=False,
        gemini_factory=None,
        deepgram_factory=lambda: dg_holder.append(_StubSTT(sample_rate=16000)) or dg_holder[-1],
        sample_rate=16000,
    )
    svc.push_frame = AsyncMock()  # type: ignore[method-assign]
    await svc.setup(_make_setup(16000))
    # Audio arrives before start() finishes: must NOT raise or emit ErrorFrame.
    svc._starting_child = True
    await svc.process_audio_frame(_pcm16_20ms_frame(16000, 1), FrameDirection.DOWNSTREAM)
    svc._starting_child = False
    assert svc._init_error_emitted is False
    assert dg_holder == []


async def test_lifecycle_h_invalid_sample_rate_emits_single_error() -> None:
    emitted: list[object] = []
    svc = ResilientSTTService(
        session_id="life-h",
        primary_provider="deepgram",
        primary_model="nova-3",
        fallback_enabled=False,
        gemini_factory=None,
        deepgram_factory=lambda: _StubSTT(sample_rate=16000),
        sample_rate=16000,
    )
    svc.push_frame = AsyncMock(side_effect=lambda f, *a: emitted.append(f))  # type: ignore[method-assign]
    await svc.setup(_make_setup(16000))
    await svc.start(StartFrame())

    # Send 100 invalid frames with sample_rate=0: only ONE ErrorFrame emitted!
    for _ in range(100):
        await svc.process_audio_frame(_pcm16_20ms_frame(0, 1), FrameDirection.DOWNSTREAM)
    errors = [f for f in emitted if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "sample rate" in errors[0].error.lower()
    assert svc._init_error_emitted is True

    # Also verify starting without setup() emits a single actionable error.
    emitted2: list[object] = []
    svc2 = ResilientSTTService(
        session_id="life-h2",
        primary_provider="deepgram",
        primary_model="nova-3",
        fallback_enabled=False,
        gemini_factory=None,
        deepgram_factory=lambda: _StubSTT(sample_rate=16000),
        sample_rate=16000,
    )
    svc2.push_frame = AsyncMock(side_effect=lambda f, *a: emitted2.append(f))  # type: ignore[method-assign]
    await svc2.start(StartFrame())
    errors2 = [f for f in emitted2 if isinstance(f, ErrorFrame)]
    assert len(errors2) == 1
    assert "setup()" in errors2[0].error

    # GeminiLiveSTTService rejects non-positive sample rate at construction.
    with pytest.raises(ValueError, match="positive"):
        GeminiLiveSTTService(api_key="k", sample_rate=0)


def test_create_default_services_bypasses_wrapper_for_native_deepgram() -> None:
    import sys

    from pipecat.services.deepgram.stt import DEEPGRAM_TTFS_P99, DeepgramSTTService

    from app.voice.pipeline import create_default_services

    saved = sys.modules.pop("app.voice.stt_provider", None)
    try:
        s = Settings(
            _env_file=None,
            deepgram_api_key="dg-test",
            gemini_api_key="gem-test",
            groq_api_key="groq-test",
            stt_primary_provider="deepgram",
            stt_fallback_enabled=False,
            deepgram_stt_model="nova-3",
            deepgram_language="en-IN",
            deepgram_tts_en_model="aura-2-vesta-en",
            deepgram_tts_speed=1.0,
        )
        stt, _llm, tts = create_default_services(
            s, voice_id="aura-2-vesta-en", session_id="native-dg-check"
        )
        assert type(stt) is DeepgramSTTService
        assert "app.voice.stt_provider" not in sys.modules
        assert stt._encoding == "linear16"
        assert stt._channels == 1
        assert stt._init_sample_rate == 16000
        assert stt._settings.model == "nova-3"
        assert stt._settings.language == "en-IN"
        assert stt._settings.interim_results is True
        assert stt._settings.punctuate is True
        assert stt._settings.smart_format is True
        assert stt._settings.endpointing == 300
        assert stt._settings.utterance_end_ms == 1000
        assert stt._ttfs_p99_latency == DEEPGRAM_TTFS_P99
        assert tts._settings.voice == "aura-2-vesta-en"
        assert getattr(tts._settings, "speed", None) == 1.0
    finally:
        if saved is not None:
            sys.modules["app.voice.stt_provider"] = saved
