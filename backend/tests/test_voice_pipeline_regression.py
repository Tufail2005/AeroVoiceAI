"""Focused integration test for SessionToolMemory compatibility in the voice pipeline."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import SessionToolMemory
from app.tools.execution import ToolExecutor
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    _InboundEventProcessor,
    _OutboundEventProcessor,
    _PreLLMEventProcessor,
)


def _capture_push(proc: object, captured: list[object]) -> None:
    async def _push(frame: object, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        captured.append(frame)

    proc.push_frame = AsyncMock(side_effect=_push)  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_production_inbound_and_assistant_processors_two_turns_and_cleanup() -> None:
    session_id = "sess-regression-1"
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()

    memory = SessionToolMemory(
        session_id=session_id,
        user_id=str(user_id),
        organization_id=str(org_id),
        agent_id=str(agent_id),
    )
    tool_executor = ToolExecutor(
        db=None,
        user_id=user_id,
        organization_id=org_id,
        agent_id=agent_id,
        enabled_tools={"check_appointment_availability", "book_appointment", "cancel_appointment"},
        memory=memory,
        appointment_simulator=AppointmentSimulator(),
    )
    metrics = SessionMetrics(session_id=session_id)
    context = LLMContext([{"role": "system", "content": "You are a helpful receptionist."}])

    inbound = _InboundEventProcessor(
        session_id=session_id,
        session_metrics=metrics,
        enable_interruption=True,
        enable_turnsense=False,
        tool_executor=tool_executor,
    )
    user_turn_start = _PreLLMEventProcessor(
        session_id=session_id,
        session_metrics=metrics,
        context=context,
        enable_interruption=True,
        tool_executor=tool_executor,
    )
    assistant_proc = _OutboundEventProcessor(
        session_id=session_id,
        session_metrics=metrics,
        context=context,
        tool_executor=tool_executor,
    )

    inbound_out: list[object] = []
    turn_out: list[object] = []
    assistant_out: list[object] = []
    _capture_push(inbound, inbound_out)
    _capture_push(user_turn_start, turn_out)
    _capture_push(assistant_proc, assistant_out)

    # 1. Session initialization state.
    assert memory.last_vad_start_at is None
    assert memory.last_final_transcript_at is None
    assert memory.confirmation_pending_speech_segment is False

    # Turn 1: VAD start -> interim -> VAD stop -> final -> LLM context -> TTS text.
    await inbound.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert memory.last_vad_start_at is not None

    await inbound.process_frame(
        InterimTranscriptionFrame(text="Hi I want", user_id="u1", timestamp="1"),
        FrameDirection.DOWNSTREAM,
    )
    await inbound.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await inbound.process_frame(
        TranscriptionFrame(text="Hi I want to check clinic hours", user_id="u1", timestamp="2"),
        FrameDirection.DOWNSTREAM,
    )
    assert memory.last_final_transcript_at is not None
    assert memory.last_final_transcript_at >= memory.last_vad_start_at
    assert memory.confirmation_pending_speech_segment is False
    assert any(
        isinstance(f, TranscriptionFrame) and "clinic hours" in f.text
        for f in inbound_out
    )

    context.add_message({"role": "user", "content": "Hi I want to check clinic hours"})
    ctx_frame_1 = LLMContextFrame(context=context)
    await user_turn_start.process_frame(ctx_frame_1, FrameDirection.DOWNSTREAM)
    forwarded_ctx_1 = [f for f in turn_out if isinstance(f, LLMContextFrame)]
    assert len(forwarded_ctx_1) == 1
    assert forwarded_ctx_1[0].context.get_messages()[-1]["content"] == "Hi I want to check clinic hours"

    await assistant_proc.process_frame(forwarded_ctx_1[0], FrameDirection.DOWNSTREAM)
    await assistant_proc.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await assistant_proc.process_frame(
        LLMTextFrame(text="We are open from 9 AM to 6 PM Monday through Saturday."),
        FrameDirection.DOWNSTREAM,
    )
    await assistant_proc.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    tts_texts_1 = [f.text for f in assistant_out if isinstance(f, LLMTextFrame)]
    assert "9 AM to 6 PM" in "".join(tts_texts_1)

    # Turn 2: includes unofficial booking claim without any pending confirmation so
    # the pre-TTS guard path runs without referencing deleted SessionToolMemory fields.
    await inbound.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await inbound.process_frame(
        InterimTranscriptionFrame(text="Book me", user_id="u1", timestamp="3"),
        FrameDirection.DOWNSTREAM,
    )
    await inbound.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await inbound.process_frame(
        TranscriptionFrame(text="Book me for tomorrow morning", user_id="u1", timestamp="4"),
        FrameDirection.DOWNSTREAM,
    )
    context.add_message({"role": "user", "content": "Book me for tomorrow morning"})
    ctx_frame_2 = LLMContextFrame(context=context)
    await user_turn_start.process_frame(ctx_frame_2, FrameDirection.DOWNSTREAM)
    forwarded_ctx_2 = [f for f in turn_out if isinstance(f, LLMContextFrame)]
    assert len(forwarded_ctx_2) == 2

    assistant_out.clear()
    await assistant_proc.process_frame(forwarded_ctx_2[1], FrameDirection.DOWNSTREAM)
    await assistant_proc.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await assistant_proc.process_frame(
        LLMTextFrame(text="Your appointment is confirmed for tomorrow."),
        FrameDirection.DOWNSTREAM,
    )
    await assistant_proc.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    tts_texts_2 = [f.text for f in assistant_out if isinstance(f, LLMTextFrame)]
    assert "confirm the appointment details first" in "".join(tts_texts_2).lower()

    # No unexpected ErrorFrame anywhere.
    all_emitted = inbound_out + turn_out + assistant_out
    assert not any(isinstance(f, ErrorFrame) for f in all_emitted)

    # Expiration helpers & session cleanup.
    memory.clear_pending_booking("expired")
    memory.clear_pending_cancellation("expired")
    memory.clear()
    assert memory.last_vad_start_at is None
    assert memory.last_final_transcript_at is None
    assert memory.confirmation_pending_speech_segment is False
    assert memory.offered_slots == {}
    assert memory.session_bookings == {}
