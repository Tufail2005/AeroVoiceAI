"""Regression tests for Milestone 1.3.1: conversation correctness & turn correlation."""

import asyncio
import logging
import time
from io import StringIO
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.config import Settings
from app.main import configure_logging
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    SYSTEM_PROMPT,
    TranscriptSpeechTimeoutStopStrategy,
    _PostTTSEventProcessor,
    build_voice_pipeline,
    insert_assistant_reply_ordered,
    is_likely_incomplete_utterance,
)
from tests.test_pipeline import _FakeSTT, _FakeTTS, _FakeWebSocket


class _CountingLLM(FrameProcessor):
    def __init__(self, reply: str = "Artificial intelligence is software that performs smart tasks.") -> None:
        super().__init__()
        self.calls = 0
        self.reply = reply
        self.seen_contexts: list[list[dict[str, str]]] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self.calls += 1
            self.seen_contexts.append(list(frame.context.get_messages()))
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text=self.reply))
            await self.push_frame(LLMFullResponseEndFrame())
            return
        await self.push_frame(frame, direction)


# 1. Complete short question commits normally (base timeout).
def test_complete_short_question_uses_base_timeout() -> None:
    strategy = TranscriptSpeechTimeoutStopStrategy(
        user_speech_timeout=0.6,
        incomplete_extra_timeout=0.9,
        max_turn_wait=2.5,
    )
    for text in (
        "Hello.",
        "What is artificial intelligence?",
        "What is my name?",
        "Explain how a voice assistant works.",
        "What is speech recognition?",
    ):
        assert is_likely_incomplete_utterance(text) is False
        strategy._text = text
        strategy._turn_first_transcript_at = time.perf_counter()
        assert strategy._compute_effective_timeout() == pytest.approx(0.6, abs=0.05)


# 2. Incomplete phrase receives additional waiting time.
def test_incomplete_phrase_gets_extra_wait_time() -> None:
    strategy = TranscriptSpeechTimeoutStopStrategy(
        user_speech_timeout=0.6,
        incomplete_extra_timeout=0.9,
        max_turn_wait=2.5,
    )
    for text in (
        "I want to know",
        "Can you explain",
        "I would like to",
        "Tell me about",
        "Explain how this works in",
        "Actually I meant",
        "Explain how a voice assistant worked in",
    ):
        assert is_likely_incomplete_utterance(text) is True
        strategy._text = text
        strategy._turn_first_transcript_at = time.perf_counter()
        assert strategy._compute_effective_timeout() == pytest.approx(1.5, abs=0.05)


# 3 & 4. Continuation merges with pending phrase; one logical utterance -> one LLM request.
@pytest.mark.asyncio
async def test_incomplete_continuation_merges_and_triggers_one_llm_request() -> None:
    settings = Settings(_env_file=None)
    ws = _FakeWebSocket()
    fake_llm = _CountingLLM()
    bundle = build_voice_pipeline(
        websocket=ws,
        session_id="sess-merge",
        settings=settings,
        services=(_FakeSTT(), fake_llm, _FakeTTS()),
    )

    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.05)

    # First fragment is incomplete -> should wait longer than 0.6s.
    await bundle.task.queue_frame(
        TranscriptionFrame(
            text="Explain how a voice assistant works in",
            user_id="u1",
            timestamp="1",
            finalized=True,
        )
    )
    await asyncio.sleep(0.75)
    assert fake_llm.calls == 0

    # Continuation arrives within the extended window and finishes the thought.
    await bundle.task.queue_frame(
        TranscriptionFrame(
            text="four short sentences.",
            user_id="u1",
            timestamp="2",
            finalized=True,
        )
    )
    await asyncio.sleep(0.9)
    await bundle.task.queue_frame(EndFrame())
    await asyncio.wait_for(run_task, timeout=5.0)

    assert fake_llm.calls == 1
    user_msgs = [m["content"] for m in fake_llm.seen_contexts[0] if m.get("role") == "user"]
    assert len(user_msgs) == 1
    assert "Explain how a voice assistant works in" in user_msgs[0]
    assert "four short sentences." in user_msgs[0]


# 5. Incomplete utterance cannot wait indefinitely (hard bounded max_turn_wait).
def test_incomplete_utterance_bounded_by_max_turn_wait() -> None:
    strategy = TranscriptSpeechTimeoutStopStrategy(
        user_speech_timeout=0.6,
        incomplete_extra_timeout=0.9,
        max_turn_wait=2.5,
    )
    strategy._text = "I want to know"
    # Simulate 2.3s already elapsed in incomplete hold.
    strategy._incomplete_hold_started_at = time.perf_counter() - 2.3
    remaining = strategy._compute_effective_timeout()
    assert 0.55 <= remaining <= 0.65

    # Simulate past max_turn_wait -> falls back to ordinary base timeout (0.6s),
    # never 0.0s immediately after active speech.
    strategy._incomplete_hold_started_at = time.perf_counter() - 3.0
    assert strategy._compute_effective_timeout() == pytest.approx(0.6, abs=0.05)


# 6. Delayed previous TTS frame cannot update new-turn metrics.
@pytest.mark.asyncio
async def test_delayed_previous_tts_frame_cannot_pollute_new_turn() -> None:
    metrics = SessionMetrics(session_id="sess-stale-tts")

    t1 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t1)
    g1 = metrics.start_generation(turn_id=t1)
    metrics.bind_tts_context("ctx-1", g1.generation_id)
    metrics.mark_tts_first_audio(g1.generation_id, context_id="ctx-1", num_bytes=480)
    metrics.complete_generation(g1.generation_id)

    t2 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t2)
    g2 = metrics.start_generation(turn_id=t2)
    metrics.mark_llm_request_started(g2.generation_id)

    proc = _PostTTSEventProcessor(session_id="sess-stale-tts", session_metrics=metrics)
    proc.push_frame = AsyncMock()  # type: ignore[method-assign]

    # Late audio frame from generation 1 arrives during generation 2.
    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x01\x02" * 240, sample_rate=24000, num_channels=1, context_id="ctx-1"),
        FrameDirection.DOWNSTREAM,
    )
    # Unknown stale context_id also must not pollute generation 2.
    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x03\x04" * 240, sample_rate=24000, num_channels=1, context_id="ctx-unknown"),
        FrameDirection.DOWNSTREAM,
    )

    assert g2.tts_first_audio_at is None
    assert g2.first_audio_sent_at is None


# 7. First outbound audio is attributed to the correct generation & never precedes TTS audio.
def test_first_outbound_audio_attributed_to_originating_generation() -> None:
    metrics = SessionMetrics(session_id="sess-fifo")

    t1 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t1)
    g1 = metrics.start_generation(turn_id=t1)
    metrics.mark_tts_first_audio(g1.generation_id, num_bytes=480)

    t2 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t2)
    g2 = metrics.start_generation(turn_id=t2)
    metrics.mark_llm_request_started(g2.generation_id)

    # First outbound chunk belongs to g1 (FIFO queue), NOT g2.
    attributed = metrics.record_audio_sent(480)
    assert attributed == g1.generation_id
    assert g1.first_audio_sent_at is not None
    assert g1.first_audio_sent_at >= g1.tts_first_audio_at  # type: ignore[operator]
    assert g2.first_audio_sent_at is None

    # Unattributed extra audio (e.g. startup silence) returns None and never hits g2.
    assert metrics.record_audio_sent(480) is None
    assert g2.first_audio_sent_at is None


# 8. A new turn cannot overwrite previous generation timestamps.
def test_new_turn_cannot_overwrite_previous_generation_timestamps() -> None:
    metrics = SessionMetrics(session_id="sess-no-overwrite")

    t1 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t1)
    g1 = metrics.start_generation(turn_id=t1)
    metrics.mark_llm_request_started(g1.generation_id)
    metrics.mark_llm_first_token(g1.generation_id)
    t1_committed = g1.turn_committed_at
    t1_first_tok = g1.llm_first_token_at

    t2 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t2)
    g2 = metrics.start_generation(turn_id=t2)
    metrics.mark_llm_request_started(g2.generation_id)
    metrics.mark_llm_first_token(g2.generation_id)

    assert g1.turn_id != g2.turn_id
    assert g1.generation_id != g2.generation_id
    assert g1.turn_committed_at == t1_committed
    assert g1.llm_first_token_at == t1_first_tok
    assert g2.turn_committed_at != t1_committed


# 9. Assistant context remains correctly ordered even when turn 2 arrives early.
def test_assistant_context_remains_ordered_under_overlap() -> None:
    u1 = {"role": "user", "content": "What is AI?"}
    u2 = {"role": "user", "content": "What is my name?"}
    context = LLMContext(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            u1,
            u2,
        ]
    )

    # Late reply for u1 must land directly after u1 (BEFORE u2).
    ok = insert_assistant_reply_ordered(
        context, user_message_ref=u1, content="AI is software that performs tasks requiring intelligence."
    )
    assert ok is True
    msgs = context.get_messages()
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "What is AI?"
    assert msgs[2]["content"] == "AI is software that performs tasks requiring intelligence."
    assert msgs[3]["content"] == "What is my name?"

    # If originating user message was evicted, reply is NOT appended under the wrong turn.
    evicted_user = {"role": "user", "content": "Old question"}
    assert insert_assistant_reply_ordered(context, user_message_ref=evicted_user, content="Stale reply") is False
    assert len(context.get_messages()) == 4


# 10. Multiple TTS segments retain the same generation identity.
@pytest.mark.asyncio
async def test_multiple_tts_segments_retain_same_generation_identity() -> None:
    metrics = SessionMetrics(session_id="sess-multi-tts")
    t1 = metrics.mark_final_transcript()
    metrics.mark_turn_committed(t1)
    g1 = metrics.start_generation(turn_id=t1)
    metrics.mark_llm_request_started(g1.generation_id)
    metrics.bind_tts_context("ctx-seg-1", g1.generation_id)

    proc = _PostTTSEventProcessor(session_id="sess-multi-tts", session_metrics=metrics)
    proc.push_frame = AsyncMock()  # type: ignore[method-assign]

    # Segment 1 finishes while LLM is still generating -> generation stays open.
    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x00\x00" * 100, sample_rate=24000, num_channels=1, context_id="ctx-seg-1"),
        FrameDirection.DOWNSTREAM,
    )
    await proc.process_frame(TTSStoppedFrame(context_id="ctx-seg-1"), FrameDirection.DOWNSTREAM)
    assert g1.is_terminal is False

    # Segment 2 arrives with the same generation via metadata/context binding.
    metrics.bind_tts_context("ctx-seg-2", g1.generation_id)
    metrics.mark_llm_completed(g1.generation_id, assistant_text="First sentence. Second sentence.")
    await proc.process_frame(
        TTSAudioRawFrame(audio=b"\x00\x00" * 100, sample_rate=24000, num_channels=1, context_id="ctx-seg-2"),
        FrameDirection.DOWNSTREAM,
    )
    await proc.process_frame(TTSStoppedFrame(context_id="ctx-seg-2"), FrameDirection.DOWNSTREAM)
    assert g1.tts_completed_at is not None
    # Server transmission + browser playback acknowledgement finalize the generation.
    metrics.record_audio_send_succeeded(g1.generation_id, 200)
    metrics.mark_server_tx_completed(g1.generation_id)
    assert g1.state == "awaiting_playback_ack"
    assert metrics.acknowledge_browser_playback_completed(g1.generation_id) is True
    assert g1.state == "completed"
    assert len(metrics.completed_turns) == 1
    assert metrics.completed_turns[0]["generation_id"] == g1.generation_id


# 11. Independent sessions have independent generation state.
def test_independent_sessions_have_independent_generation_state() -> None:
    m1 = SessionMetrics(session_id="sess-a")
    m2 = SessionMetrics(session_id="sess-b")

    g1 = m1.start_turn()
    g2 = m2.start_turn()
    m1.mark_llm_request_started(g1.generation_id)
    m1.mark_tts_first_audio(g1.generation_id, num_bytes=480)
    m1.cancel_generation(g1.generation_id, interrupted=True)

    assert g1.state == "interrupted"
    assert g2.state == "pending"
    assert g1.generation_id == 1
    assert g2.generation_id == 1
    assert m2.current_turn is g2
    assert len(m1.completed_turns) == 1
    assert len(m2.completed_turns) == 0


# 12. Default logs exclude conversation content from Pipecat/loguru & third-party loggers.
def test_default_logging_excludes_conversation_content() -> None:
    from loguru import logger as loguru_logger

    configure_logging("INFO", diagnostic_logs=False)
    buf = StringIO()
    handler_id = loguru_logger.add(buf, level="DEBUG")
    try:
        # Third-party stdlib loggers are clamped to WARNING.
        for name in ("httpx", "httpcore", "websockets", "openai", "groq", "deepgram"):
            assert logging.getLogger(name).level >= logging.WARNING
        # Loguru sink configured by configure_logging ignores DEBUG transcripts.
        loguru_logger.remove(handler_id)
        loguru_logger.debug("SENSITIVE_USER_TRANSCRIPT_SHOULD_NOT_APPEAR")
    finally:
        # Restore logging cleanly.
        try:
            loguru_logger.remove(handler_id)
        except ValueError:
            pass

    assert "SENSITIVE_USER_TRANSCRIPT_SHOULD_NOT_APPEAR" not in buf.getvalue()
