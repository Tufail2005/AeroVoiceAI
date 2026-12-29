"""Regression tests for Milestone 7.2.3 — STT timing, late transcripts, and LLM first-content timeout."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import (
    LLMContextFrame,
    LLMTextFrame,
    TranscriptionFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.voice.llm_provider import (
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
)
from app.voice.metrics import SessionMetrics
from app.voice.stt_provider import GeminiLiveSTTService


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


def _text_chunk(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))]
    )


def _tool_chunk(name: str, args: str, tc_id: str = "call_1", idx: int = 0):
    tc = SimpleNamespace(
        index=idx,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=args),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[tc]))]
    )


class _SlowHeadersClient:
    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.closed = False
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        return _AsyncListStream([_text_chunk("Too late.")])

    async def close(self) -> None:
        self.closed = True


class _FastHeadersSlowBodyClient:
    def __init__(self, header_delay_s: float, body_delay_s: float, chunks: list[object]) -> None:
        self.header_delay_s = header_delay_s
        self.body_delay_s = body_delay_s
        self.chunks = chunks
        self.closed = False
        self.calls = 0
        self.stream_closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls += 1
        await asyncio.sleep(self.header_delay_s)
        return _SlowStream(self.chunks, self.body_delay_s, on_close=self._mark_closed)

    def _mark_closed(self) -> None:
        self.stream_closed = True

    async def close(self) -> None:
        self.closed = True


class _PartialThenFailClient:
    def __init__(self) -> None:
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls += 1
        return _PartialErrorStream()

    async def close(self) -> None:
        pass


class _HealthyClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls += 1
        return _AsyncListStream([_text_chunk(self.text)])

    async def close(self) -> None:
        pass


class _AsyncListStream:
    def __init__(self, items: list[object]) -> None:
        self._items = items
        self._idx = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._idx >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._idx]
        self._idx += 1
        return item

    async def close(self) -> None:
        pass


class _SlowStream:
    def __init__(self, items: list[object], delay_s: float, on_close=None) -> None:
        self._items = items
        self._idx = 0
        self._delay_s = delay_s
        self._on_close = on_close

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(self._delay_s)
        if self._idx >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._idx]
        self._idx += 1
        return item

    async def close(self) -> None:
        if self._on_close is not None:
            self._on_close()


class _PartialErrorStream:
    def __init__(self) -> None:
        self._sent = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._sent:
            self._sent = True
            return _text_chunk("Hello ")
        raise TimeoutError("mid_stream_stall")

    async def close(self) -> None:
        pass


def _make_targets(*names: tuple[str, str]) -> list[LLMTarget]:
    return [
        LLMTarget(
            provider=prov,  # type: ignore[arg-type]
            model=mod,
            base_url="https://example.invalid/v1",
            api_key="test-key",
        )
        for prov, mod in names
    ]


# ---------------------------------------------------------------------------
# STT timing, late transcripts, dedup, and init buffering
# ---------------------------------------------------------------------------


def test_late_final_transcript_after_turn_abandonment_logged(caplog: pytest.LogCaptureFixture) -> None:
    metrics = SessionMetrics(session_id="s-late", vad_enabled=True, diagnostic_logs=False)
    caplog.set_level(logging.INFO, logger="app.voice.metrics")

    t1 = metrics.mark_vad_speech_started_raw()
    metrics.mark_vad_speech_stopped_raw(t1)
    metrics.abandon_turn(t1, reason="empty_transcript")

    # Late transcript arrives after abandonment with no new VAD onset -> recovers original turn_id.
    t2 = metrics.mark_final_transcript()
    assert t2 == t1

    events = [getattr(r, "event", None) for r in caplog.records if r.message == "voice_metric"]
    assert "vad_speech_started_raw" in events
    assert "vad_speech_stopped_raw" in events
    assert "user_turn_abandoned" in events
    assert "stt_final_delayed" in events
    assert "stt_turn_recovered" in events

    rec = next(r for r in caplog.records if getattr(r, "event", None) == "stt_turn_recovered")
    assert rec.turn_id == t1
    assert rec.abandoned_to_arrival_ms >= 0.0


def test_first_stt_interim_logged_once_per_turn(caplog: pytest.LogCaptureFixture) -> None:
    metrics = SessionMetrics(session_id="s-interim", vad_enabled=True, diagnostic_logs=False)
    caplog.set_level(logging.INFO, logger="app.voice.metrics")

    t1 = metrics.mark_vad_speech_started_raw()
    metrics.mark_first_stt_interim(t1)
    metrics.mark_first_stt_interim(t1)
    metrics.mark_first_stt_interim(t1)

    interim_records = [r for r in caplog.records if getattr(r, "event", None) == "first_stt_interim"]
    assert len(interim_records) == 1
    assert interim_records[0].vad_start_to_interim_ms >= 0.0


def test_privacy_no_transcript_text_when_diagnostics_disabled(caplog: pytest.LogCaptureFixture) -> None:
    metrics = SessionMetrics(session_id="s-priv", diagnostic_logs=False)
    caplog.set_level(logging.INFO, logger="app.voice.metrics")

    metrics.mark_turn_committed(transcript_text="Secret phone 9876543210")
    for rec in caplog.records:
        assert not hasattr(rec, "transcript_text")


def test_transcript_arriving_during_another_turn_keeps_isolation() -> None:
    metrics = SessionMetrics(session_id="s-iso", vad_enabled=True)
    t1 = metrics.mark_vad_speech_started_raw()
    metrics.mark_final_transcript(t1)
    metrics.mark_turn_committed(t1, transcript_text="Turn one")

    # Turn 2 begins and receives its own transcript without corrupting turn 1.
    t2 = metrics.mark_vad_speech_started_raw()
    assert t2 != t1
    metrics.mark_final_transcript(t2)
    ct1 = metrics.get_committed_turn(t1)
    assert ct1 is not None
    assert ct1.transcript_text == "Turn one"


async def test_identical_consecutive_utterances_not_suppressed_across_turns() -> None:
    emitted: list[object] = []
    stt = GeminiLiveSTTService(api_key="k", ws_connect=AsyncMock(return_value=_FakeWS([json.dumps({"setupComplete": {}})])))
    stt.push_frame = AsyncMock(side_effect=lambda f, *a: emitted.append(f))  # type: ignore[method-assign]

    # Turn 1: "Yes."
    await stt._handle_server_message(json.dumps({"serverContent": {"inputTranscription": {"text": "Yes."}}}))
    # Duplicate inside SAME turn MUST still be suppressed.
    await stt._handle_server_message(json.dumps({"serverContent": {"inputTranscription": {"text": "Yes."}}}))
    assert len([f for f in emitted if isinstance(f, TranscriptionFrame)]) == 1

    # New VAD speech onset resets dedup -> legitimate repeated "Yes." in Turn 2 passes!
    stt.reset_utterance_dedup()
    await stt._handle_server_message(json.dumps({"serverContent": {"inputTranscription": {"text": "Yes."}}}))
    assert len([f for f in emitted if isinstance(f, TranscriptionFrame)]) == 2


async def test_audio_buffered_during_gemini_initialization() -> None:
    stt = GeminiLiveSTTService(api_key="k", ws_connect=AsyncMock(return_value=_FakeWS([json.dumps({"setupComplete": {}})])))
    # Before _connected=True, audio frames must be buffered rather than dropped.
    assert stt.is_connected is False
    async for _ in stt.run_stt(b"\x01\x02" * 160):
        pass
    assert stt.audio_queue_size == 1
    assert stt.dropped_audio_frames == 0


# ---------------------------------------------------------------------------
# Bounded LLM first-content timeout & failover telemetry
# ---------------------------------------------------------------------------


class _ModelDispatchClient:
    def __init__(self, clients_by_model: dict[str, object]) -> None:
        self._clients = clients_by_model
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        return await self._clients[kwargs["model"]].chat.completions.create(**kwargs)  # type: ignore[attr-defined]

    async def close(self) -> None:
        pass


async def test_slow_llm_before_first_token_times_out_and_fails_over() -> None:
    metrics = SessionMetrics(session_id="llm-slow-hdr")
    rec = metrics.start_generation(turn_id=1)
    health = ProviderHealthRegistry()
    slow = _SlowHeadersClient(delay_s=2.0)
    fast = _HealthyClient("Backup response.")
    dispatch = _ModelDispatchClient({"gemini-primary": slow, "gemini-fallback": fast})

    svc = ResilientLLMService(
        targets=_make_targets(("gemini", "gemini-primary"), ("gemini", "gemini-fallback")),
        session_id="llm-slow-hdr",
        session_metrics=metrics,
        health_registry=health,
        first_content_timeout_seconds=0.15,
        request_timeout_seconds=3.0,
        max_failover_duration_seconds=3.0,
        client_factory=lambda t: dispatch,
    )
    pushed: list[object] = []
    svc.push_frame = AsyncMock(side_effect=lambda f, *a: pushed.append(f))  # type: ignore[method-assign]

    frame = LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "Hi"}]))
    frame.metadata = {"turn_id": 1, "generation_id": rec.generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

    texts = [f.text for f in pushed if isinstance(f, LLMTextFrame)]
    assert texts == ["Backup response."]
    assert slow.calls == 1
    assert fast.calls == 1
    assert rec.effective_model == "gemini-fallback"
    assert rec.first_token_timed_out is True
    assert rec.fallback_reason == "first_token_timeout"
    assert rec.fallback_delay_ms is not None and rec.fallback_delay_ms >= 100.0
    assert rec.orchestration_total_ms is not None
    assert rec.time_to_first_speakable_text_ms is not None


async def test_fast_headers_but_slow_first_content_times_out_and_closes_stream() -> None:
    metrics = SessionMetrics(session_id="llm-hdr-ok")
    rec = metrics.start_generation(turn_id=1)
    health = ProviderHealthRegistry()
    slow_body = _FastHeadersSlowBodyClient(
        header_delay_s=0.02,
        body_delay_s=1.0,
        chunks=[_text_chunk("Never reached")],
    )
    fast = _HealthyClient("Fast fallback.")
    dispatch = _ModelDispatchClient({"gemini-primary": slow_body, "gemini-fallback": fast})

    svc = ResilientLLMService(
        targets=_make_targets(("gemini", "gemini-primary"), ("gemini", "gemini-fallback")),
        session_id="llm-hdr-ok",
        session_metrics=metrics,
        health_registry=health,
        first_content_timeout_seconds=0.18,
        request_timeout_seconds=3.0,
        max_failover_duration_seconds=3.0,
        client_factory=lambda t: dispatch,
    )
    pushed: list[object] = []
    svc.push_frame = AsyncMock(side_effect=lambda f, *a: pushed.append(f))  # type: ignore[method-assign]

    frame = LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "Hi"}]))
    frame.metadata = {"turn_id": 1, "generation_id": rec.generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert [f.text for f in pushed if isinstance(f, LLMTextFrame)] == ["Fast fallback."]
    assert slow_body.stream_closed is True
    assert rec.provider_headers_ms is not None
    assert rec.first_token_timed_out is True


async def test_slow_llm_after_partial_text_never_restarts_or_duplicates() -> None:
    metrics = SessionMetrics(session_id="llm-partial")
    rec = metrics.start_generation(turn_id=1)
    health = ProviderHealthRegistry()
    partial = _PartialThenFailClient()
    fallback = _HealthyClient("Should never run.")
    dispatch = _ModelDispatchClient({"gemini-primary": partial, "gemini-fallback": fallback})

    svc = ResilientLLMService(
        targets=_make_targets(("gemini", "gemini-primary"), ("gemini", "gemini-fallback")),
        session_id="llm-partial",
        session_metrics=metrics,
        health_registry=health,
        first_content_timeout_seconds=0.5,
        request_timeout_seconds=3.0,
        client_factory=lambda t: dispatch,
    )
    pushed: list[object] = []
    svc.push_frame = AsyncMock(side_effect=lambda f, *a: pushed.append(f))  # type: ignore[method-assign]

    frame = LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "Hi"}]))
    frame.metadata = {"turn_id": 1, "generation_id": rec.generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert [f.text for f in pushed if isinstance(f, LLMTextFrame)] == ["Hello "]
    assert fallback.calls == 0
    assert rec.generation_failure_status == "partial_stream_failure"


async def test_tool_call_progress_prevents_failover_and_duplicate_booking() -> None:
    metrics = SessionMetrics(session_id="llm-tool-once")
    rec = metrics.start_generation(turn_id=1)
    health = ProviderHealthRegistry()
    # Header arrives quickly, tool call delta arrives within timeout, then stream stalls.
    tool_client = _FastHeadersSlowBodyClient(
        header_delay_s=0.01,
        body_delay_s=0.05,
        chunks=[_tool_chunk("prepare_appointment_booking", '{"date":"2026-12-28"}', "tc_1")],
    )
    fallback = _HealthyClient("Should never run.")
    dispatch = _ModelDispatchClient({"gemini-primary": tool_client, "gemini-fallback": fallback})

    svc = ResilientLLMService(
        targets=_make_targets(("gemini", "gemini-primary"), ("gemini", "gemini-fallback")),
        session_id="llm-tool-once",
        session_metrics=metrics,
        health_registry=health,
        first_content_timeout_seconds=0.3,
        client_factory=lambda t: dispatch,
    )
    svc.run_function_calls = AsyncMock()  # type: ignore[method-assign]
    svc.push_frame = AsyncMock()  # type: ignore[method-assign]

    frame = LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "Book tomorrow"}]))
    frame.metadata = {"turn_id": 1, "generation_id": rec.generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert svc.run_function_calls.await_count == 1
    assert fallback.calls == 0


async def test_interruption_during_provider_timeout_cancels_cleanly_without_fallback() -> None:
    metrics = SessionMetrics(session_id="llm-int")
    rec = metrics.start_generation(turn_id=1)
    health = ProviderHealthRegistry()
    slow = _SlowHeadersClient(delay_s=1.0)
    fallback = _HealthyClient("Should never run.")
    dispatch = _ModelDispatchClient({"gemini-primary": slow, "gemini-fallback": fallback})

    svc = ResilientLLMService(
        targets=_make_targets(("gemini", "gemini-primary"), ("gemini", "gemini-fallback")),
        session_id="llm-int",
        session_metrics=metrics,
        health_registry=health,
        first_content_timeout_seconds=0.15,
        client_factory=lambda t: dispatch,
    )
    svc.push_frame = AsyncMock()  # type: ignore[method-assign]

    async def _interrupt_soon() -> None:
        await asyncio.sleep(0.05)
        metrics.invalidate_active_generation(reason="user_speech", generation_id=rec.generation_id)

    interrupter = asyncio.create_task(_interrupt_soon())
    frame = LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "Hi"}]))
    frame.metadata = {"turn_id": 1, "generation_id": rec.generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)
    await interrupter

    assert fallback.calls == 0
    assert rec.state == "interrupted"
