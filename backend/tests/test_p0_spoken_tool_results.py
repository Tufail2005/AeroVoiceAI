"""P0 reproduction tests for spoken tool-result delivery, slot memory, time windows, and RAG routing."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMContextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.tts_service import TTSService

from app.config import Settings
from app.tools.confirmation import OfferedSlot, SessionToolMemory
from app.tools.dental import _slot_matches_period, check_appointment_availability, prepare_appointment_booking
from app.tools.schemas import CheckAppointmentAvailabilityInput, PrepareAppointmentBookingInput, get_business_tz
from app.voice.agent_config import AgentConfig
from app.voice.llm_provider import LLMTarget, ResilientLLMService
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import build_voice_pipeline
from app.voice.routing import route_utterance


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.headers = {"origin": "http://localhost:3000"}
        self.client_state = SimpleNamespace(name="CONNECTED")

    async def send_text(self, data: str) -> None:
        self.sent.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    async def receive(self) -> dict[str, Any]:
        await asyncio.sleep(60)
        return {"type": "websocket.disconnect"}

    async def accept(self) -> None:
        pass

    async def close(self, code: int = 1000, reason: str = "") -> None:
        pass


class _NoopSTT(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _RecordingTTS(FrameProcessor):
    """Minimal TTS processor that records every spoken text (both LLMTextFrame and TTSSpeakFrame)."""

    def __init__(self) -> None:
        super().__init__()
        self.spoken_texts: list[tuple[str, int | None]] = []
        self.audio_emitted: list[tuple[str, int | None, int]] = []
        self._ctx_counter = 0
        self._buf: list[str] = []
        self._buf_gen: int | None = None
        self._buf_meta: dict[str, Any] = {}

    async def _emit_speech(self, text: str, meta: dict[str, Any], direction: FrameDirection) -> None:
        self._ctx_counter += 1
        ctx_id = f"tts-ctx-{self._ctx_counter}"
        gen_id = meta.get("generation_id")
        self.spoken_texts.append((text, gen_id))

        started = TTSStartedFrame(context_id=ctx_id)
        started.metadata = dict(meta)
        await self.push_frame(started, direction)

        from pipecat.frames.frames import TextType

        txt = TTSTextFrame(text=text, text_type=TextType.SENTENCE, context_id=ctx_id)
        txt.metadata = dict(meta)
        await self.push_frame(txt, direction)

        pcm = b"\x01\x02" * 240
        audio = TTSAudioRawFrame(audio=pcm, sample_rate=24000, num_channels=1, context_id=ctx_id)
        audio.metadata = dict(meta)
        self.audio_emitted.append((text, gen_id, len(pcm)))
        await self.push_frame(audio, direction)

        stopped = TTSStoppedFrame(context_id=ctx_id)
        stopped.metadata = dict(meta)
        await self.push_frame(stopped, direction)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSSpeakFrame) and frame.text:
                meta = dict(frame.metadata) if isinstance(frame.metadata, dict) else {}
                await self._emit_speech(frame.text, meta, direction)
                return
            from pipecat.frames.frames import LLMFullResponseEndFrame, LLMTextFrame

            if isinstance(frame, LLMTextFrame) and frame.text:
                meta = dict(frame.metadata) if isinstance(frame.metadata, dict) else {}
                self._buf.append(frame.text)
                self._buf_gen = meta.get("generation_id")
                self._buf_meta = meta
                await self.push_frame(frame, direction)
                return
            if isinstance(frame, LLMFullResponseEndFrame) and self._buf:
                text = "".join(self._buf).strip()
                meta = dict(self._buf_meta)
                self._buf.clear()
                self._buf_gen = None
                self._buf_meta = {}
                if text:
                    await self._emit_speech(text, meta, direction)
                await self.push_frame(frame, direction)
                return
        await self.push_frame(frame, direction)


class _FakeChunkStream:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = list(chunks)
        self._idx = 0

    def __aiter__(self) -> "_FakeChunkStream":
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._idx]
        self._idx += 1
        return chunk

    async def close(self) -> None:
        pass


def _make_text_chunk(text: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))]
    )


def _make_tool_chunk(tc_id: str, name: str, args: dict[str, Any]) -> Any:
    tc = SimpleNamespace(
        index=0,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[tc]))]
    )


class _FakeLLMClient:
    def __init__(self, responses: list[list[Any]]) -> None:
        self._responses = list(responses)
        self.call_count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **_kwargs: Any) -> _FakeChunkStream:
        idx = self.call_count
        self.call_count += 1
        if idx < len(self._responses):
            return _FakeChunkStream(self._responses[idx])
        return _FakeChunkStream([_make_text_chunk("Fallback reply.")])

    async def close(self) -> None:
        pass


class _SyntheticToolExecutor:
    """In-memory ToolExecutor stand-in wired into the REAL build_voice_pipeline."""

    def __init__(self, memory: SessionToolMemory, metrics: SessionMetrics) -> None:
        self.memory = memory
        self._metrics = metrics
        self._emit_event = None
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.enabled_tools = {"check_appointment_availability", "prepare_appointment_booking"}

    async def execute_llm_tool(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        raw_arguments: dict[str, Any],
        turn_id: int,
        generation_id: int,
    ) -> dict[str, Any]:
        # Realistic latency so inline ack playback completes before tool finishes.
        await asyncio.sleep(0.25)
        self.calls.append((tool_name, tool_call_id, dict(raw_arguments)))
        self._metrics.log_event(
            "tool_execution_completed",
            turn_id=turn_id,
            generation_id=generation_id,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            result_status="available" if tool_name == "check_appointment_availability" else "clarification_needed",
            duration_ms=5.0,
        )
        if tool_name == "check_appointment_availability":
            tz = get_business_tz("Asia/Kolkata")
            base = datetime(2026, 12, 29, 15, 30, tzinfo=tz)
            offered = [
                OfferedSlot(1, str(uuid.uuid4()), "Dr. Arjun Rao", "General consultation", base, base + timedelta(minutes=30), "Tuesday, 29 December", "3:30 PM"),
                OfferedSlot(2, str(uuid.uuid4()), "Dr. Priya Nair", "General consultation", base + timedelta(minutes=60), base + timedelta(minutes=90), "Tuesday, 29 December", "4:30 PM"),
                OfferedSlot(3, str(uuid.uuid4()), "Dr. Arjun Rao", "General consultation", base + timedelta(minutes=120), base + timedelta(minutes=150), "Tuesday, 29 December", "5:30 PM"),
            ]
            self.memory.set_recent_slots(offered)
            return {
                "status": "available",
                "timezone": "Asia/Kolkata",
                "date": "Tuesday, 29 December",
                "slots": [
                    {"option": s.option, "date": s.local_date, "time": s.local_time, "provider": s.provider_name, "service": s.service_name}
                    for s in offered
                ],
                "spoken_options": "1. 3:30 PM with Dr. Arjun Rao 2. 4:30 PM with Dr. Priya Nair 3. 5:30 PM with Dr. Arjun Rao.",
                "summary": "3 available slots",
            }
        return {
            "status": "clarification_needed",
            "message": "Which available slot would you like to book?",
            "summary": "Slot option ambiguous",
        }


def _make_settings() -> Settings:
    return Settings(
        app_env="test",
        enable_interruption=True,
        enable_turnsense=False,
        enable_vad=False,
        tool_ack_delay_seconds=5.0,
        deepgram_api_key="test-dg",
        groq_api_key="test-groq",
    )


def _make_agent() -> AgentConfig:
    return AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Sarah",
        system_prompt="You are Sarah, a dental clinic receptionist.",
        voice_id="aura-2-vesta-en",
        greeting_message="",
    )


@pytest.mark.asyncio
async def test_inline_ack_tool_result_is_spoken_automatically_after_ack_completes() -> None:
    """Exact P0 reproduction: inline ack completes G1 before tool result arrives.

    Without a fresh generation / deterministic spoken tool-result delivery,
    the tool result is silently dropped and only the ack is spoken.
    """
    settings = _make_settings()
    agent = _make_agent()
    session_id = "repro-session-8ffae6b6"
    metrics = SessionMetrics(session_id=session_id)
    memory = SessionToolMemory(
        session_id=session_id,
        user_id=str(uuid.uuid4()),
        organization_id=agent.organization_id,
        agent_id=agent.agent_id,
    )
    tool_executor = _SyntheticToolExecutor(memory, metrics)
    ws = _FakeWebSocket()
    stt = _NoopSTT()
    tts = _RecordingTTS()

    fake_client = _FakeLLMClient(
        responses=[
            [
                _make_text_chunk("Let me check the next available slots for you."),
                _make_tool_chunk(
                    "call_avail_1",
                    "check_appointment_availability",
                    {"date_text": "tomorrow"},
                ),
            ],
            [
                _make_text_chunk("I have 3:30 PM with Dr. Arjun Rao, 4:30 PM with Dr. Priya Nair, and 5:30 PM with Dr. Arjun Rao."),
            ],
        ]
    )
    llm = ResilientLLMService(
        targets=[
            LLMTarget(
                provider="cloudflare",
                model="@cf/test/phonellm",
                base_url="https://example.invalid",
                api_key="test-key",
            )
        ],
        session_id=session_id,
        session_metrics=metrics,
        client_factory=lambda _t: fake_client,
    )

    bundle = build_voice_pipeline(
        websocket=ws,
        session_id=session_id,
        settings=settings,
        agent_config=agent,
        metrics=metrics,
        services=(stt, llm, tts),
        tool_executor=tool_executor,
        enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
    )

    runner_task = asyncio.create_task(bundle.runner.run(bundle.task))
    try:
        # Simulate user turn.
        await asyncio.sleep(0.05)
        turn_id = metrics.mark_final_transcript()
        user_msg = {"role": "user", "content": "Yeah. Check for tomorrow."}
        bundle.context.add_message(user_msg)
        metrics.mark_turn_committed(turn_id, user_message_ref=user_msg, transcript_text="Yeah. Check for tomorrow.")

        # Trigger pipeline directly via LLMContextFrame (mirrors user_aggregator output).
        await bundle.task.queue_frame(LLMContextFrame(context=bundle.context))
        await asyncio.sleep(0.1)

        # Simulate browser finishing playback of the inline acknowledgement (G1).
        # In the real session, this completed G1 while the tool was still running.
        ack_gen_id = metrics.current_turn.generation_id if metrics.current_turn else None
        if ack_gen_id is not None:
            metrics.acknowledge_browser_playback_completed(ack_gen_id)

        # Wait for tool execution + automatic substantive spoken output.
        await asyncio.sleep(0.4)
    finally:
        await bundle.task.queue_frame(EndFrame())
        await asyncio.wait_for(runner_task, timeout=5.0)

    # The tool must have executed exactly once.
    assert len(tool_executor.calls) == 1
    assert tool_executor.calls[0][0] == "check_appointment_availability"

    # Substantive spoken result MUST have been submitted to TTS automatically!
    all_spoken = " ".join(text for text, _ in tts.spoken_texts)
    assert "3:30 PM" in all_spoken and "Dr. Arjun Rao" in all_spoken, (
        f"Expected spoken appointment options after inline ack, got spoken={tts.spoken_texts!r}, "
        f"llm_calls={fake_client.call_count}"
    )


def test_rag_routing_greetings_and_slot_followups() -> None:
    """Dynamic agent name greetings and appointment follow-ups must skip RAG."""
    tools = {"check_appointment_availability", "prepare_appointment_booking"}

    g = route_utterance(
        "Hello, Sarah.",
        is_final=True,
        has_ready_documents=True,
        enabled_tools=tools,
        agent_name="Sarah",
    )
    assert not g.should_retrieve
    assert g.category == "greeting_small_talk"

    f = route_utterance(
        "Which doctor is it tomorrow?",
        is_final=True,
        has_ready_documents=True,
        enabled_tools=tools,
        has_recent_slots=True,
    )
    assert not f.should_retrieve
    assert f.category != "mixed_knowledge_and_business"


def test_offered_slot_memory_resolves_specific_offer() -> None:
    """When 3 slots were returned but only 3:30 PM with Dr. Arjun Rao was offered, 'Book it' resolves it."""
    tz = get_business_tz("Asia/Kolkata")
    base = datetime(2026, 12, 29, 15, 30, tzinfo=tz)
    s1 = OfferedSlot(1, str(uuid.uuid4()), "Dr. Arjun Rao", "General consultation", base, base + timedelta(minutes=30), "Tuesday, 29 December", "3:30 PM")
    s2 = OfferedSlot(2, str(uuid.uuid4()), "Dr. Priya Nair", "General consultation", base + timedelta(minutes=60), base + timedelta(minutes=90), "Tuesday, 29 December", "4:30 PM")
    s3 = OfferedSlot(3, str(uuid.uuid4()), "Dr. Arjun Rao", "General consultation", base + timedelta(minutes=120), base + timedelta(minutes=150), "Tuesday, 29 December", "5:30 PM")
    mem = SessionToolMemory("s1", "u1", "o1", "a1")
    mem.set_recent_slots([s1, s2, s3])
    mem.record_presented_slots_from_speech(
        "The earliest slot tomorrow is 3:30 PM with Dr. Arjun Rao. Would you like me to book that?",
        complete=True,
    )
    resolved = mem.resolve_contextual_slot("Yeah. Book it.")
    assert resolved is not None
    assert resolved.slot_id == s1.slot_id


def test_continued_vad_stop_uses_latest_timestamp() -> None:
    """Continued user speech must update VAD stop to the final speech stop."""
    m = SessionMetrics(session_id="vad-repro")
    tid = m.mark_final_transcript()
    m.mark_vad_speech_stopped_raw(tid)
    first_stop = m._vad_stop_timestamps[tid]
    import time
    time.sleep(0.03)
    m.mark_vad_speech_stopped_raw(tid)
    second_stop = m._vad_stop_timestamps[tid]
    assert second_stop > first_stop


def test_deterministic_spoken_renderer_covers_all_six_tools() -> None:
    from app.tools.spoken import render_spoken_tool_result

    # 1. check_appointment_availability: available, period_unavailable, unavailable
    avail = render_spoken_tool_result(
        "check_appointment_availability",
        {
            "status": "available",
            "date": "Tuesday, 29 December",
            "slots": [
                {"option": 1, "date": "Tuesday, 29 December", "time": "3:30 PM", "provider": "Dr. Arjun Rao"},
                {"option": 2, "date": "Tuesday, 29 December", "time": "4:30 PM", "provider": "Dr. Priya Nair"},
                {"option": 3, "date": "Tuesday, 29 December", "time": "5:30 PM", "provider": "Dr. Arjun Rao"},
                {"option": 4, "date": "Tuesday, 29 December", "time": "6:30 PM", "provider": "Dr. Arjun Rao"},
            ],
        },
    )
    from app.voice.speech_normalization import normalize_for_speech

    assert avail is not None and "3:30 PM" in avail and "4:30 PM" in avail and "6:30 PM" not in avail
    assert "more" in avail.lower()
    assert len(normalize_for_speech(avail).split()) <= 30

    period_unavail = render_spoken_tool_result(
        "check_appointment_availability",
        {
            "status": "period_unavailable",
            "requested_period": "evening",
            "date": "Tuesday, 29 December",
            "slots": [{"option": 1, "date": "Tuesday, 29 December", "time": "3:30 PM", "provider": "Dr. Arjun Rao"}],
        },
    )
    assert period_unavail is not None and "no evening slots" in period_unavail.lower() and "3:30 PM" in period_unavail

    # 2. prepare_appointment_booking: missing_customer_name, clarification_needed, confirmation_required
    assert "name" in (render_spoken_tool_result("prepare_appointment_booking", {"status": "missing_customer_name"}) or "").lower()
    assert "which" in (render_spoken_tool_result("prepare_appointment_booking", {"status": "clarification_needed", "message": "Which available slot would you like?"}) or "").lower()
    conf = render_spoken_tool_result(
        "prepare_appointment_booking",
        {"status": "confirmation_required", "confirmation_prompt": "Shall I confirm a cleaning for Amit with Dr. Arjun Rao on Tuesday at 3:30 PM?"},
    )
    assert conf is not None and "Amit" in conf and "3:30 PM" in conf

    # 3. confirm_appointment_booking: booked, slot_conflict, outcome_unknown
    booked = render_spoken_tool_result(
        "confirm_appointment_booking",
        {"status": "booked", "booking_reference": "AV-123456", "message": "Your appointment is confirmed. Your booking reference is AV-123456."},
    )
    assert booked is not None and "AV-123456" in booked
    conflict = render_spoken_tool_result(
        "confirm_appointment_booking",
        {"status": "slot_conflict", "message": "I'm sorry, that slot was just booked."},
    )
    assert conflict is not None and "just booked" in conflict

    # 4. search_properties
    props = render_spoken_tool_result(
        "search_properties",
        {
            "status": "found",
            "properties": [
                {"option": 1, "title": "2 BHK Apartment", "location": "Indiranagar", "price_spoken": "80 lakh"},
            ],
        },
    )
    assert props is not None and "Indiranagar" in props and "80 lakh" in props

    # 5. get_property_details
    det = render_spoken_tool_result(
        "get_property_details",
        {
            "status": "found",
            "property": {"title": "2 BHK Apartment", "location": "Indiranagar", "bedrooms": 2, "area_sqft": 1200, "price_spoken": "80 lakh", "availability_status": "available"},
        },
    )
    assert det is not None and "1200" in det and "available" in det

    # 6. check_property_availability
    p_avail = render_spoken_tool_result(
        "check_property_availability",
        {"status": "checked", "title": "2 BHK Apartment", "location": "Indiranagar", "is_available": True, "availability_status": "available", "price_spoken": "80 lakh"},
    )
    assert p_avail is not None and "available" in p_avail and "80 lakh" in p_avail


def test_offered_slot_memory_handles_ambiguity_and_ordinals() -> None:
    tz = get_business_tz("Asia/Kolkata")
    base = datetime(2026, 12, 29, 15, 30, tzinfo=tz)
    s1 = OfferedSlot(1, str(uuid.uuid4()), "Dr. Arjun Rao", "General consultation", base, base + timedelta(minutes=30), "Tuesday, 29 December", "3:30 PM")
    s2 = OfferedSlot(2, str(uuid.uuid4()), "Dr. Priya Nair", "General consultation", base + timedelta(minutes=60), base + timedelta(minutes=90), "Tuesday, 29 December", "4:30 PM")
    s3 = OfferedSlot(3, str(uuid.uuid4()), "Dr. Arjun Rao", "General consultation", base + timedelta(minutes=120), base + timedelta(minutes=150), "Tuesday, 29 December", "5:30 PM")
    mem = SessionToolMemory("s1", "u1", "o1", "a1")
    mem.set_recent_slots([s1, s2, s3])

    # Ambiguous provider (two slots with Dr. Arjun) -> None
    assert mem.resolve_contextual_slot("the one with Dr. Arjun") is None
    # Unique provider -> exact slot
    assert mem.resolve_contextual_slot("the one with Dr. Priya").slot_id == s2.slot_id
    # Ordinal -> exact slot
    assert mem.resolve_contextual_slot("the second one").slot_id == s2.slot_id
    # Bare "book it" with 3 unnarrowed slots -> None
    assert mem.resolve_contextual_slot("book it") is None


@pytest.mark.asyncio
async def test_llm_continuation_allocates_fresh_generation_after_inline_ack() -> None:
    """When run_llm=True continuation runs after inline ack completes, ResilientLLMService allocates a fresh generation."""
    metrics = SessionMetrics(session_id="cont-repro")
    t1 = metrics.mark_final_transcript()
    g1 = metrics.start_generation(turn_id=t1, user_message_ref=None).generation_id
    metrics.mark_llm_request_started(g1)
    metrics.mark_llm_completed(g1, assistant_text="Let me check.")
    metrics.mark_tts_first_audio(g1, num_bytes=960)
    metrics.record_audio_send_succeeded(g1, 960)
    metrics.mark_server_tx_completed(g1)
    metrics.acknowledge_browser_playback_completed(g1)
    assert metrics.is_generation_terminal_or_stale(g1)

    fake_client = _FakeLLMClient(responses=[[_make_text_chunk("Here are the options.")]])
    llm = ResilientLLMService(
        targets=[LLMTarget(provider="cloudflare", model="@cf/test/phonellm", base_url="https://example.invalid", api_key="k")],
        session_id="cont-repro",
        session_metrics=metrics,
        client_factory=lambda _t: fake_client,
    )
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.frames.frames import LLMFullResponseEndFrame, LLMTextFrame

    emitted: list[tuple[str, int | None]] = []

    async def _capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, LLMTextFrame) and frame.text:
            emitted.append((frame.text, frame.metadata.get("generation_id")))

    llm.push_frame = _capture  # type: ignore[method-assign]
    ctx = LLMContext(messages=[{"role": "user", "content": "check tomorrow"}])
    # Simulate Pipecat's upstream continuation frame (no generation_id/turn_id metadata).
    await llm.process_frame(LLMContextFrame(context=ctx), FrameDirection.UPSTREAM)

    assert len(emitted) == 1
    assert emitted[0][0] == "Here are the options."
    assert emitted[0][1] is not None and emitted[0][1] != g1

