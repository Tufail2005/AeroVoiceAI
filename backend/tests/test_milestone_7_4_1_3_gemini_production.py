"""Milestone 7.4.1.3 — Production Gemini Transcribe Live integration & reliability tests.

All tests are deterministic and offline (mocked WebSocket/LLM/TTS/tools). They require
zero live provider credentials and zero local microphone artifacts, so they run on CI.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import pytest
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.clocks.system_clock import SystemClock
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.utils.asyncio.task_manager import TaskManager

from app.config import Settings
from app.tools.confirmation import (
    assemble_spelled_name,
    classify_confirmation_intent,
    is_unambiguous_booking_decline,
)
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    EmptyTranscriptRecoveryState,
    TranscriptSpeechTimeoutStopStrategy,
    build_voice_pipeline,
    create_default_services,
)
from app.voice.protocol import AUDIO_IN_SAMPLE_RATE
from app.voice.stt_provider import (
    GeminiLiveSTTService,
    ResilientSTTService,
    build_business_vocabulary,
    classify_stt_error,
)
from app.voice.turnsense.endpointing import classify_endpoint, compute_adaptive_endpoint_timeout


# ---------------------------------------------------------------------------
# Helpers: mocked WebSocket & fake STT child
# ---------------------------------------------------------------------------


class _FakeGeminiWS:
    """In-memory mock for Gemini Live Transcribe WebSocket."""

    def __init__(
        self,
        *,
        setup_reply: dict[str, Any] | None = None,
        server_events: list[dict[str, Any]] | None = None,
        fail_send_after: int | None = None,
        close_after_setup: bool = False,
    ) -> None:
        self.setup_reply = setup_reply if setup_reply is not None else {"setupComplete": {}}
        self.sent_payloads: list[dict[str, Any]] = []
        self.audio_frames_sent = 0
        self.audio_stream_end_sent = 0
        self.closed = False
        self._recv_queue: asyncio.Queue[str | Exception] = asyncio.Queue()
        self._fail_send_after = fail_send_after
        self._close_after_setup = close_after_setup
        self._setup_events = list(server_events or [])

    async def send(self, raw: str) -> None:
        if self.closed:
            raise ConnectionError("WebSocket closed")
        msg = json.loads(raw)
        self.sent_payloads.append(msg)
        if "setup" in msg:
            await self._recv_queue.put(json.dumps(self.setup_reply))
            if self._close_after_setup:
                await self._recv_queue.put(ConnectionError("simulated drop"))
            else:
                for ev in self._setup_events:
                    await self._recv_queue.put(json.dumps(ev))
            return
        ri = msg.get("realtimeInput") or {}
        if "audio" in ri:
            self.audio_frames_sent += 1
            if self._fail_send_after is not None and self.audio_frames_sent >= self._fail_send_after:
                raise ConnectionError("simulated send stall")
        if ri.get("audioStreamEnd"):
            self.audio_stream_end_sent += 1

    async def recv(self) -> str:
        item = await self._recv_queue.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def push_server_event(self, payload: dict[str, Any]) -> None:
        await self._recv_queue.put(json.dumps(payload))

    async def close(self) -> None:
        self.closed = True


class _FakeChildSTT(STTService):
    """Minimal mock STTService for ResilientSTTService fallback testing."""

    def __init__(self, *, sample_rate: int = AUDIO_IN_SAMPLE_RATE, fail_start: bool = False) -> None:
        super().__init__(sample_rate=sample_rate, settings=STTSettings(model="nova-3", language="en-IN"))
        self.fail_start = fail_start
        self.received_audio_frames = 0
        self.cleaned_up = False
        self.started = False

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        if self.fail_start:
            raise ConnectionError("mock child start failure")
        self.started = True

    async def run_stt(self, audio: bytes):
        self.received_audio_frames += 1
        return
        yield

    async def cleanup(self) -> None:
        self.cleaned_up = True
        await super().cleanup()


def _make_setup(sample_rate: int = AUDIO_IN_SAMPLE_RATE) -> FrameProcessorSetup:
    tm = TaskManager(loop=asyncio.get_running_loop())
    return FrameProcessorSetup(
        clock=SystemClock(),
        task_manager=tm,
        pipeline_worker=None,  # type: ignore[arg-type]
        audio_in_sample_rate=sample_rate,
        audio_out_sample_rate=24000,
    )


def _pcm_frame(num_bytes: int = 640, sample_rate: int = AUDIO_IN_SAMPLE_RATE) -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=b"\x01\x00" * (num_bytes // 2), sample_rate=sample_rate, num_channels=1)


# ---------------------------------------------------------------------------
# 1. Dynamic business vocabulary (isolation, hygiene, no prompt/secret leak)
# ---------------------------------------------------------------------------


def test_business_vocabulary_isolation_and_no_prompt_extraction() -> None:
    dental_agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="BrightSmile Dental",
        voice_id="aura-2-vesta-en",
        greeting_message="Hello!",
        system_prompt="SecretTokenXYZ123 NEVER LEAK PatientName: Tufail Ahmed Ashford Clinic",
    )
    dental_vocab = build_business_vocabulary(
        dental_agent,
        enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
        extra_terms=["Invisalign", "invisalign", "a"],
        max_terms=20,
    )
    assert "BrightSmile Dental" in dental_vocab
    assert "root canal" in dental_vocab
    assert "Invisalign" in dental_vocab
    # No prompt extraction or cross-domain leakage
    joined = " ".join(dental_vocab).lower()
    assert "secrettokenxyz123" not in joined
    assert "tufail" not in joined
    assert "ahmed" not in joined
    assert "bhk" not in joined
    assert "carpet area" not in joined
    # Deduplicated
    assert sum(1 for t in dental_vocab if t.lower() == "invisalign") == 1

    re_agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Apex Realty",
        voice_id="aura-2-vesta-en",
        greeting_message="Hello!",
        system_prompt="DentalRootCanal leaked prompt phrase",
    )
    re_vocab = build_business_vocabulary(
        re_agent,
        enabled_tools={"search_properties", "get_property_details"},
        max_terms=20,
    )
    re_joined = " ".join(re_vocab).lower()
    assert "bhk" in re_joined
    assert "root canal" not in re_joined
    assert "cavity" not in re_joined
    assert "dentalrootcanal" not in re_joined


# ---------------------------------------------------------------------------
# 2. GeminiLiveSTTService protocol, auth header, queue telemetry & lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_stt_protocol_headers_audio_integrity_and_dedup() -> None:
    captured_urls: list[str] = []
    captured_headers: list[dict[str, str]] = []
    ws = _FakeGeminiWS(
        server_events=[
            {"serverContent": {"interimInputTranscription": {"text": "Hello"}}},
            {"serverContent": {"inputTranscription": {"text": "Hello Sarah."}}},
            # Duplicate final within dedup window -> suppressed & counted
            {"serverContent": {"inputTranscription": {"text": "Hello Sarah."}}},
            # Empty final -> ignored & counted
            {"serverContent": {"inputTranscription": {"text": "   "}}},
        ]
    )

    async def _connect(url: str, **kwargs: Any) -> _FakeGeminiWS:
        captured_urls.append(url)
        captured_headers.append(dict(kwargs.get("additional_headers") or {}))
        return ws

    pushed: list[Frame] = []
    svc = GeminiLiveSTTService(
        api_key="test-secret-key",
        model="gemini-transcribe-live-1",
        language="en-IN",
        mode="VERBATIM",
        custom_vocabulary=["BrightSmile Dental", "root canal"],
        sample_rate=AUDIO_IN_SAMPLE_RATE,
        audio_queue_max_frames=50,
        ws_connect=_connect,
    )

    async def _capture_push(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    svc.push_frame = _capture_push  # type: ignore[method-assign]
    setup = _make_setup()
    await svc.setup(setup)
    await svc.start(StartFrame(audio_in_sample_rate=16000, audio_out_sample_rate=24000))

    # Auth strictly in header, never in URL
    assert captured_urls and "test-secret-key" not in captured_urls[0]
    assert captured_headers[0].get("x-goog-api-key") == "test-secret-key"
    assert svc.is_connected

    # Verify setup payload matches validated P2 protocol
    setup_msg = ws.sent_payloads[0]["setup"]
    assert setup_msg["model"] == "models/gemini-transcribe-live-1"
    iat = setup_msg["inputAudioTranscription"]
    assert iat["mode"] == "VERBATIM"
    assert iat["languageCodes"] == ["en-IN"]
    assert iat["customVocabulary"] == ["BrightSmile Dental", "root canal"]

    # Stream 1000 consecutive 640-byte PCM16 frames (zero sample-rate errors)
    for _ in range(1000):
        await svc.process_audio_frame(_pcm_frame(640), FrameDirection.DOWNSTREAM)
    # Give sender loop a brief window to drain all 1000 frames
    for _ in range(100):
        if ws.audio_frames_sent >= 1000:
            break
        await asyncio.sleep(0.01)

    await svc.stop(EndFrame())
    assert ws.closed
    assert ws.audio_stream_end_sent == 1  # sent only once at session shutdown

    interims = [f for f in pushed if isinstance(f, InterimTranscriptionFrame)]
    finals = [f for f in pushed if isinstance(f, TranscriptionFrame)]
    assert len(interims) == 1 and interims[0].text == "Hello"
    assert len(finals) == 1 and finals[0].text == "Hello Sarah."

    snap = svc.stt_snapshot()
    assert snap["stt_provider_ready_ms"] is not None
    assert snap["stt_provider_connection_ms"] is not None
    assert snap["stt_final_segment_count"] == 1
    assert snap["stt_duplicate_final_count"] == 1
    assert snap["stt_empty_event_count"] == 1
    assert snap["stt_audio_frames_received"] == 1000
    assert snap["stt_provider_disconnect_reason"] == "session_end"


@pytest.mark.asyncio
async def test_gemini_stt_reset_dedup_allows_repeated_legitimate_yes() -> None:
    ws = _FakeGeminiWS()

    async def _connect(_url: str, **_kwargs: Any) -> _FakeGeminiWS:
        return ws

    pushed: list[Frame] = []
    svc = GeminiLiveSTTService(api_key="k", ws_connect=_connect)

    async def _capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    svc.push_frame = _capture  # type: ignore[method-assign]
    await svc.setup(_make_setup())
    await svc.start(StartFrame(audio_in_sample_rate=16000, audio_out_sample_rate=24000))

    await ws.push_server_event({"serverContent": {"inputTranscription": {"text": "Yes."}}})
    await asyncio.sleep(0.03)
    # New turn begins -> reset dedup
    svc.reset_utterance_dedup()
    await ws.push_server_event({"serverContent": {"inputTranscription": {"text": "Yes."}}})
    await asyncio.sleep(0.03)
    await svc.cancel(CancelFrame())

    finals = [f.text for f in pushed if isinstance(f, TranscriptionFrame)]
    assert finals == ["Yes.", "Yes."]


# ---------------------------------------------------------------------------
# 3. ResilientSTTService single-flight fallback & stale-frame rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resilient_stt_fallback_and_stale_gemini_frame_rejection() -> None:
    gemini_holder: list[GeminiLiveSTTService] = []
    dg_child = _FakeChildSTT()
    ws = _FakeGeminiWS()

    async def _connect(_url: str, **_kwargs: Any) -> _FakeGeminiWS:
        return ws

    metrics = SessionMetrics(session_id="s-fallback")
    wrapper = ResilientSTTService(
        session_id="s-fallback",
        primary_provider="gemini",
        primary_model="gemini-transcribe-live-1",
        primary_language="en-IN",
        fallback_enabled=True,
        fallback_model="nova-3",
        fallback_language="en-IN",
        gemini_factory=lambda on_fatal: (
            gemini_holder.append(
                GeminiLiveSTTService(
                    api_key="k",
                    sample_rate=AUDIO_IN_SAMPLE_RATE,
                    on_fatal_error=on_fatal,
                    ws_connect=_connect,
                )
            )
            or gemini_holder[-1]
        ),
        deepgram_factory=lambda: dg_child,
        session_metrics=metrics,
    )

    pushed: list[Frame] = []

    async def _capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    wrapper.push_frame = _capture  # type: ignore[method-assign]
    await wrapper.setup(_make_setup())
    await wrapper.start(StartFrame(audio_in_sample_rate=16000, audio_out_sample_rate=24000))

    assert wrapper.effective_provider == "gemini"
    assert not wrapper.fallback_active

    # Trigger provider rate-limit error -> single-flight switch to Deepgram
    await ws.push_server_event({"error": {"code": 429, "message": "quota exceeded"}})
    for _ in range(50):
        if wrapper.fallback_active:
            break
        await asyncio.sleep(0.01)

    assert wrapper.fallback_active
    assert wrapper.effective_provider == "deepgram"
    assert wrapper.fallback_reason == "provider_rate_limited"
    assert wrapper.fallback_duration_ms is not None
    assert dg_child.started

    # Late stale frame from retired Gemini child must be dropped
    stale_child = gemini_holder[0]
    await stale_child.push_frame(
        TranscriptionFrame(text="stale ghost", user_id="", timestamp="2026-01-01T00:00:00Z")
    )
    stale_texts = [f.text for f in pushed if isinstance(f, TranscriptionFrame)]
    assert "stale ghost" not in stale_texts

    # Live audio goes exclusively to Deepgram after fallback
    await wrapper.process_audio_frame(_pcm_frame(640), FrameDirection.DOWNSTREAM)
    assert dg_child.received_audio_frames == 1

    await wrapper.stop(EndFrame())
    assert dg_child.cleaned_up


@pytest.mark.asyncio
async def test_resilient_stt_five_sequential_reconnects_clean() -> None:
    for i in range(5):
        ws = _FakeGeminiWS()

        async def _connect(_url: str, _ws: _FakeGeminiWS = ws, **_kwargs: Any) -> _FakeGeminiWS:
            return _ws

        wrapper = ResilientSTTService(
            session_id=f"s-reconn-{i}",
            primary_provider="gemini",
            primary_model="gemini-transcribe-live-1",
            primary_language="en-IN",
            fallback_enabled=True,
            gemini_factory=lambda on_fatal, _c=_connect: GeminiLiveSTTService(
                api_key="k",
                on_fatal_error=on_fatal,
                ws_connect=_c,
            ),
            deepgram_factory=lambda: _FakeChildSTT(),
        )
        await wrapper.setup(_make_setup())
        await wrapper.start(StartFrame(audio_in_sample_rate=16000, audio_out_sample_rate=24000))
        await wrapper.process_audio_frame(_pcm_frame(640), FrameDirection.DOWNSTREAM)
        await wrapper.stop(EndFrame())
        assert ws.closed


# ---------------------------------------------------------------------------
# 4. Endpointing for partial spelled names & short answers
# ---------------------------------------------------------------------------


def test_endpointing_spelled_name_continuation_and_short_answers() -> None:
    # Partial spelled name must be held as incomplete
    cat, reason = classify_endpoint("My name is spelled")
    assert cat == "incomplete_phrase"
    cat2, reason2 = classify_endpoint("My name is spelled T U F")
    assert cat2 == "incomplete_phrase" and reason2 == "partial_spelled_name"
    cat3, _ = classify_endpoint("T U F")
    assert cat3 == "incomplete_phrase"

    # Complete short answer commits quickly after VAD stop
    t_short, cat_short = compute_adaptive_endpoint_timeout(
        "Yes", assistant_asked_question=True, after_vad_stop=True
    )
    assert cat_short == "short_answer"
    assert t_short <= 0.15

    # Complete spelled name with punctuation finishes cleanly
    cat_done, _ = classify_endpoint("My name is spelled T U F A I L.")
    assert cat_done == "complete_statement"


# ---------------------------------------------------------------------------
# 5. Booking safety & name preservation (no hardcoded substitutions)
# ---------------------------------------------------------------------------


def test_booking_safety_and_spelled_name_preservation() -> None:
    assert classify_confirmation_intent("Yes.") == "confirm"
    assert classify_confirmation_intent("Yes, but change the patient's name.") == "change_details"
    assert classify_confirmation_intent("Book the appointment for Ashis, not for me.") == "change_details"
    assert is_unambiguous_booking_decline(
        "Actually, I don't want to book it.",
        has_active_proposal=True,
    )
    assert is_unambiguous_booking_decline("Cancel it.", has_active_proposal=True)
    assert assemble_spelled_name(["T U F", "A I L"]) == "Tufail"
    assert assemble_spelled_name(["A S H I S"]) == "Ashis"
    assert assemble_spelled_name(["A S H I S H"]) == "Ashish"


# ---------------------------------------------------------------------------
# 6. EmptyTranscriptRecoveryState bounded recovery
# ---------------------------------------------------------------------------


def test_empty_transcript_recovery_at_most_once() -> None:
    rec = EmptyTranscriptRecoveryState(max_consecutive=1)
    assert not rec.should_prompt_recovery(abandon_reason="empty_transcript")
    rec.record_interruption_confirmed(generation_id=1, reason="sustained_speech_no_transcript")
    assert rec.should_prompt_recovery(abandon_reason="empty_transcript")
    rec.mark_prompt_sent()
    assert not rec.should_prompt_recovery(abandon_reason="empty_transcript")
    # Valid transcript cancels pending recovery
    rec.record_interruption_confirmed(generation_id=2, reason="sustained_speech_no_transcript")
    rec.record_valid_transcript()
    assert not rec.should_prompt_recovery(abandon_reason="empty_transcript")
    # Stop command never prompts recovery
    rec.record_interruption_confirmed(generation_id=3, reason="stop_command")
    assert not rec.should_prompt_recovery(abandon_reason="empty_transcript")


# ---------------------------------------------------------------------------
# 7. Native Deepgram compatibility & full pipeline construction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_direct_deepgram_path_preserved_and_gemini_pipeline_builds() -> None:
    dg_settings = Settings(
        deepgram_api_key="dg-test",  # type: ignore[arg-type]
        groq_api_key="groq-test",  # type: ignore[arg-type]
        stt_primary_provider="deepgram",
        stt_fallback_enabled=False,
    )
    stt_dg, _llm_dg, _tts_dg = create_default_services(dg_settings, session_id="s-dg")
    assert type(stt_dg).__name__ == "DeepgramSTTService"

    gem_settings = Settings(
        deepgram_api_key="dg-test",  # type: ignore[arg-type]
        gemini_api_key="gem-test",  # type: ignore[arg-type]
        groq_api_key="groq-test",  # type: ignore[arg-type]
        stt_primary_provider="gemini",
        stt_fallback_enabled=True,
        stt_fallback_provider="deepgram",
        stt_audio_queue_max_frames=50,
    )
    stt_gem, llm_gem, tts_gem = create_default_services(gem_settings, session_id="s-gem")
    assert isinstance(stt_gem, ResilientSTTService)

    class _DummyWS:
        headers = {"origin": "http://localhost:3000"}

        async def send_bytes(self, _data: bytes) -> None:
            pass

        async def send_text(self, _data: str) -> None:
            pass

    bundle = build_voice_pipeline(
        websocket=_DummyWS(),  # type: ignore[arg-type]
        settings=gem_settings,
        session_id="s-gem-pipe",
        services=(stt_gem, llm_gem, tts_gem),
    )
    assert bundle.stt is stt_gem
    assert bundle.task is not None


def test_classify_stt_error_codes() -> None:
    assert classify_stt_error(TimeoutError("t"))[0] == "provider_timeout"
    assert classify_stt_error(RuntimeError("429 quota exceeded"))[0] == "provider_rate_limited"
    assert classify_stt_error(RuntimeError("401 unauthorized api key"))[0] == "provider_authentication_failed"
