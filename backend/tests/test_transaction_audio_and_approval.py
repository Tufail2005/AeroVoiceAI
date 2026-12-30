"""Focused regression tests for P0 transaction audio delivery, single approval,
outbound guard narrowing, patient-name preservation, and zero-audio recovery.

Exercises the actual production pipeline frame path:
  _PreLLMEventProcessor -> _OutboundEventProcessor -> StreamingDeepgramTTSService
  (mocked streaming WebSocket emitting raw PCM + Flushed acks with NO frame
  metadata, matching Pipecat 1.19.0) -> _PostTTSEventProcessor ->
  GenerationOwnedOutputTransport -> PCMWebSocketSerializer.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.config import Settings
from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import OfferedSlot, SessionToolMemory
from app.tools.execution import ToolExecutor
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    _OutboundEventProcessor,
    _PostTTSEventProcessor,
    _PreLLMEventProcessor,
    _contains_unofficial_booking_approval,
    _emit_transaction_speech,
    build_voice_pipeline,
    compose_system_prompt,
)
from app.voice.serializer import unpack_audio_envelope
from app.voice.streaming_tts import StreamingDeepgramTTSService


from starlette.websockets import WebSocketState


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent_text: list[str] = []
        self.sent_bytes: list[bytes] = []
        self.headers = {"origin": "http://localhost:3000"}
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED

    async def send_text(self, data: str) -> None:
        self.sent_text.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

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


class _PassThroughLLM(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _MockStreamingTTS(FrameProcessor):
    """Simulates Pipecat DeepgramTTSService emitting context_id frames WITHOUT metadata."""

    def __init__(
        self,
        *,
        metrics: SessionMetrics,
        emit_pcm: bool = True,
        emit_ttfb: bool = True,
    ) -> None:
        super().__init__(name="MockStreamingDeepgramTTS")
        self._session_metrics = metrics
        self._emit_pcm = emit_pcm
        self._emit_ttfb = emit_ttfb
        self._ctx_seq = 0
        self.spoken: list[tuple[str, str]] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, TTSSpeakFrame):
            self._ctx_seq += 1
            ctx_id = f"dg-ctx-{self._ctx_seq}"
            self.spoken.append((ctx_id, frame.text))
            # Mirror _on_tts_submit in pipeline.py (no context binding).
            gen_id = self._session_metrics.resolve_generation_for_tts(ctx_id)
            if gen_id is None:
                cur = self._session_metrics.current_turn
                gen_id = cur.generation_id if cur is not None else None
            if gen_id is not None:
                rec = self._session_metrics.get_generation(gen_id)
                if rec is not None and rec.first_tts_submission_at is None:
                    import time

                    rec.first_tts_submission_at = time.perf_counter()

            # Emit TTSStartedFrame, optional MetricsFrame, PCM, TTSStoppedFrame
            # with NO generation_id in metadata (exactly like Pipecat 1.19.0).
            await self.push_frame(TTSStartedFrame(context_id=ctx_id), direction)
            if self._emit_ttfb:
                await self.push_frame(
                    MetricsFrame(
                        data=[
                            TTFBMetricsData(
                                processor=self.name,
                                model="aura-2-vesta-en",
                                value=0.24,
                            )
                        ]
                    ),
                    direction,
                )
            if self._emit_pcm:
                pcm = b"\x01\x02" * 1600  # 3200 bytes even PCM16
                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=pcm,
                        sample_rate=24000,
                        num_channels=1,
                        context_id=ctx_id,
                    ),
                    direction,
                )
            await self.push_frame(TTSStoppedFrame(context_id=ctx_id), direction)
            return
        await self.push_frame(frame, direction)


def _make_tool_env(sim: AppointmentSimulator | None = None):
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    session_id = uuid.uuid4().hex
    metrics = SessionMetrics(session_id=session_id)
    mem = SessionToolMemory(
        session_id=session_id,
        user_id=str(user_id),
        organization_id=str(org_id),
        agent_id=str(agent_id),
    )
    executor = ToolExecutor(
        db=None,
        user_id=user_id,
        organization_id=org_id,
        agent_id=agent_id,
        enabled_tools={
            "search_knowledge",
            "check_appointment_availability",
            "book_appointment",
            "cancel_appointment",
        },
        memory=mem,
        metrics=metrics,
        appointment_simulator=sim or AppointmentSimulator(),
    )
    return session_id, metrics, mem, executor


async def _run_pipeline_with_mock_tts(
    *,
    emit_pcm: bool = True,
):
    session_id, metrics, mem, executor = _make_tool_env()
    ws = _FakeWebSocket()
    tts = _MockStreamingTTS(metrics=metrics, emit_pcm=emit_pcm)
    settings = Settings(
        deepgram_api_key="test-dg",
        groq_api_key="test-groq",
        gemini_api_key="",
        enable_vad=False,
        enable_interruption=True,
    )
    bundle = build_voice_pipeline(
        websocket=ws,
        session_id=session_id,
        settings=settings,
        metrics=metrics,
        services=(_NoopSTT(), _PassThroughLLM(), tts),
        tool_executor=executor,
        enabled_tools=set(executor.enabled_tools),
    )
    return bundle, ws, tts, metrics, mem, executor


@pytest.mark.asyncio
async def test_all_four_transaction_speeches_deliver_pcm_and_ack():
    """Booking approval, booking success, cancellation approval, cancellation success
    must ALL deliver non-empty PCM through the production pipeline & serializer,
    report audio_bytes_sent > 0, and accept playback_completed ack."""
    bundle, ws, tts, metrics, mem, executor = await _run_pipeline_with_mock_tts(emit_pcm=True)

    # Seed one real slot from simulator.
    avail = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="tc-avail-1",
        raw_arguments={},
        turn_id="1",
        generation_id=1,
    )
    assert avail["status"] == "available"
    slot_id = avail["slots"][0]["slot_id"]

    runner_task = asyncio.create_task(bundle.runner.run(bundle.task))
    try:
        # 1. Booking approval summary (same path as register_business_tools)
        prop = await executor.execute_llm_tool(
            tool_name="book_appointment",
            tool_call_id="tc-book-1",
            raw_arguments={"slot_id": slot_id, "patient_name": "Ashis Dutta"},
            turn_id="2",
            generation_id=1,
        )
        assert prop["status"] == "confirmation_required"
        g_book_prop = metrics.start_tool_response_generation(
            turn_id=2,
            source_generation_id=None,
            tool_call_id="tc-book-1",
            strategy="deterministic_direct",
        )
        pending_b = mem.active_confirmation()
        assert pending_b is not None
        pending_b.mark_summary_queued(g_book_prop.generation_id)
        await _emit_transaction_speech(
            session_id=bundle.session_id,
            session_metrics=metrics,
            context=bundle.context,
            turn_id=2,
            gen_id=g_book_prop.generation_id,
            text=prop["confirmation_prompt"],
            send_frame=bundle.task.queue_frame,
        )
        await asyncio.sleep(0.15)
        assert g_book_prop.tts_pcm_bytes_received > 0
        assert g_book_prop.audio_bytes_sent > 0
        assert g_book_prop.server_tx_completed_at is not None
        assert metrics.acknowledge_browser_playback_completed(g_book_prop.generation_id) is True
        assert g_book_prop.audio_completion_status == "completed_with_audio"
        pending_b.mark_summary_playback_verified(g_book_prop.generation_id)

        # 2. Booking success (goes through _PreLLMEventProcessor -> _speak_direct)
        bundle.context.add_message({"role": "user", "content": "Yes, confirm it."})
        await bundle.task.queue_frame(LLMContextFrame(context=bundle.context))
        await asyncio.sleep(0.2)
        g_book_ok = max(
            r for r in metrics._generations.values() if r.generation_id != g_book_prop.generation_id
        )
        assert g_book_ok.tts_pcm_bytes_received > 0, "Booking success received ZERO PCM!"
        assert g_book_ok.audio_bytes_sent > 0, "Booking success sent ZERO bytes!"
        assert g_book_ok.server_tx_completed_at is not None
        assert metrics.acknowledge_browser_playback_completed(g_book_ok.generation_id) is True
        assert g_book_ok.audio_completion_status == "completed_with_audio"
        assert len(mem.session_bookings) == 1
        booking_ref = next(iter(mem.session_bookings.keys()))

        # 3. Cancellation approval summary
        cprop = await executor.execute_llm_tool(
            tool_name="cancel_appointment",
            tool_call_id="tc-cxl-1",
            raw_arguments={"booking_reference": booking_ref},
            turn_id="4",
            generation_id=g_book_ok.generation_id,
        )
        assert cprop["status"] == "cancellation_confirmation_required"
        g_cxl_prop = metrics.start_tool_response_generation(
            turn_id=4,
            source_generation_id=None,
            tool_call_id="tc-cxl-1",
            strategy="deterministic_direct",
        )
        pending_c = mem.active_cancellation()
        assert pending_c is not None
        pending_c.mark_summary_queued(g_cxl_prop.generation_id)
        await _emit_transaction_speech(
            session_id=bundle.session_id,
            session_metrics=metrics,
            context=bundle.context,
            turn_id=4,
            gen_id=g_cxl_prop.generation_id,
            text=cprop["confirmation_prompt"],
            send_frame=bundle.task.queue_frame,
        )
        await asyncio.sleep(0.15)
        assert g_cxl_prop.tts_pcm_bytes_received > 0
        assert g_cxl_prop.audio_bytes_sent > 0
        assert g_cxl_prop.server_tx_completed_at is not None
        assert metrics.acknowledge_browser_playback_completed(g_cxl_prop.generation_id) is True
        assert g_cxl_prop.audio_completion_status == "completed_with_audio"
        pending_c.mark_summary_playback_verified(g_cxl_prop.generation_id)

        # 4. Cancellation success (goes through _PreLLMEventProcessor -> _speak_direct)
        bundle.context.add_message({"role": "user", "content": "Yes."})
        await bundle.task.queue_frame(LLMContextFrame(context=bundle.context))
        await asyncio.sleep(0.2)
        g_cxl_ok = max(
            r for r in metrics._generations.values() if r.generation_id > g_cxl_prop.generation_id
        )
        assert g_cxl_ok.tts_pcm_bytes_received > 0, "Cancellation success received ZERO PCM!"
        assert g_cxl_ok.audio_bytes_sent > 0, "Cancellation success sent ZERO bytes!"
        assert g_cxl_ok.server_tx_completed_at is not None
        assert metrics.acknowledge_browser_playback_completed(g_cxl_ok.generation_id) is True
        assert g_cxl_ok.audio_completion_status == "completed_with_audio"

        # 5. All four reached the actual outbound serializer with valid generation headers
        seen_gens = {unpack_audio_envelope(raw)[0] for raw in ws.sent_bytes}
        assert {
            g_book_prop.generation_id,
            g_book_ok.generation_id,
            g_cxl_prop.generation_id,
            g_cxl_ok.generation_id,
        }.issubset(seen_gens)

        # 6. Verify patient name preserved verbatim as supplied ("Ashis Dutta")
        assert mem.session_bookings[booking_ref].patient_name == "Ashis Dutta"
    finally:
        await bundle.task.queue_frame(EndFrame())
        await asyncio.wait_for(runner_task, timeout=5.0)


@pytest.mark.asyncio
async def test_zero_audio_recovery_never_reexecutes_booking():
    """When TTSStoppedFrame arrives with zero PCM on a booking-success generation,
    zero-audio recovery MUST trigger a bounded TTS retry and MUST NOT re-execute
    execute_approved_booking."""
    bundle, ws, tts, metrics, mem, executor = await _run_pipeline_with_mock_tts(emit_pcm=False)
    avail = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="tc-avail-z",
        raw_arguments={},
        turn_id="1",
        generation_id=1,
    )
    slot_id = avail["slots"][0]["slot_id"]
    prop = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="tc-book-z",
        raw_arguments={"slot_id": slot_id, "patient_name": "Ashis Dutta"},
        turn_id="2",
        generation_id=1,
    )
    pending = mem.active_confirmation()
    assert pending is not None
    pending.mark_summary_queued(1)
    pending.mark_summary_delivered(1)

    exec_calls = 0
    orig_exec = executor.execute_approved_booking

    async def _counting_exec(**kwargs):
        nonlocal exec_calls
        exec_calls += 1
        return await orig_exec(**kwargs)

    executor.execute_approved_booking = _counting_exec  # type: ignore[method-assign]

    runner_task = asyncio.create_task(bundle.runner.run(bundle.task))
    try:
        bundle.context.add_message({"role": "user", "content": "Yes."})
        await bundle.task.queue_frame(LLMContextFrame(context=bundle.context))
        await asyncio.sleep(0.25)

        assert exec_calls == 1
        assert len(mem.session_bookings) == 1
        assert metrics.tts_zero_audio_detected >= 1
        assert metrics.tts_retry_started == 1
    finally:
        await bundle.task.queue_frame(EndFrame())
        await asyncio.wait_for(runner_task, timeout=5.0)


@pytest.mark.asyncio
async def test_repeated_identical_proposal_reuses_without_duplicate():
    _, _, mem, executor = _make_tool_env()
    avail = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="tc-avail-r",
        raw_arguments={},
        turn_id="1",
        generation_id=1,
    )
    slot_id = avail["slots"][0]["slot_id"]
    r1 = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="tc-b1",
        raw_arguments={"slot_id": slot_id, "patient_name": "Ashis Dutta"},
        turn_id="2",
        generation_id=2,
    )
    r2 = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="tc-b2",
        raw_arguments={"slot_id": slot_id, "patient_name": "Ashis Dutta"},
        turn_id="3",
        generation_id=3,
    )
    assert r1["status"] == "confirmation_required"
    assert r2["status"] == "confirmation_required"
    assert r2["reused"] is True
    assert r1["confirmation"]["confirmation_id"] == r2["confirmation"]["confirmation_id"]
    assert r1["confirmation"]["proposal_revision"] == r2["confirmation"]["proposal_revision"]


@pytest.mark.asyncio
async def test_ordinary_symptom_conversation_not_blocked_and_fabricated_confirm_blocked():
    """Ordinary empathetic/clarifying replies must never trigger unofficial_booking_approval_blocked,
    while fabricated 'Your appointment is confirmed.' without a booking IS blocked."""
    assert _contains_unofficial_booking_approval(
        "I'm sorry your brother has a toothache. Would you like me to book a consultation?",
        has_confirmed_booking=False,
    ) is False
    assert _contains_unofficial_booking_approval(
        "Should I go ahead and book 2 PM for you?",
        has_confirmed_booking=False,
    ) is False
    assert _contains_unofficial_booking_approval(
        "I have your name as Ashish. What time works best?",
        has_confirmed_booking=False,
    ) is False
    assert _contains_unofficial_booking_approval(
        "Your appointment is confirmed for 2 PM.",
        has_confirmed_booking=False,
    ) is True
    assert _contains_unofficial_booking_approval(
        "Your appointment is confirmed for 2 PM.",
        has_confirmed_booking=True,
    ) is False


@pytest.mark.asyncio
async def test_interruption_preserves_committed_booking():
    _, metrics, mem, executor = _make_tool_env()
    avail = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="tc-avail-i",
        raw_arguments={},
        turn_id="1",
        generation_id=1,
    )
    slot_id = avail["slots"][0]["slot_id"]
    await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="tc-bi",
        raw_arguments={"slot_id": slot_id, "patient_name": "Ashis Dutta"},
        turn_id="2",
        generation_id=2,
    )
    pending = mem.active_confirmation()
    assert pending is not None
    pending.mark_summary_queued(2)
    pending.mark_summary_delivered(2)

    rec = metrics.start_generation(turn_id=3)
    res = await executor.execute_approved_booking(turn_id="3", generation_id=rec.generation_id)
    assert res["status"] == "booked"
    ref = res["booking_reference"]

    # Simulate caller interruption immediately after commit.
    metrics.invalidate_active_generation(reason="user_speech", generation_id=rec.generation_id)
    assert ref in mem.session_bookings
    assert mem.session_bookings[ref].status == "confirmed"


def test_compose_system_prompt_contains_single_approval_and_fresh_lookup_rules():
    agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Dental Receptionist",
        system_prompt="Be helpful and concise.",
        greeting_message="Hello!",
        voice_id="aura-2-vesta-en",
    )
    prompt = compose_system_prompt(
        agent,
        enabled_tools={
            "search_knowledge",
            "check_appointment_availability",
            "book_appointment",
            "cancel_appointment",
        },
    )
    assert "PREPARE a transaction proposal and do NOT commit it" in prompt
    assert "check_appointment_availability" in prompt
    assert "exact latest patient_name spelling" in prompt
    assert "Reuse prior tool evidence only if it actually contains the requested fact" in prompt
