"""Focused offline tests for latency, 429 diagnostics, cooldown recovery, and direct availability speech."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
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
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.config import Settings
from app.tools.confirmation import SessionToolMemory
from app.tools.spoken import (
    format_availability_message,
    render_spoken_tool_result,
)
from app.voice.agent_config import AgentConfig
from app.voice.llm_provider import (
    DETERMINISTIC_UNAVAILABLE_MESSAGE,
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
    classify_llm_error,
    extract_rate_limit_diagnostics,
)
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import build_voice_pipeline


class _FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class _FakeStream:
    def __init__(self, items: list[Any], *, delay_per_item: float = 0.0) -> None:
        self._items = items
        self._delay = delay_per_item
        self._idx = 0

    def __aiter__(self) -> "_FakeStream":
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._idx]
        self._idx += 1
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self) -> None:
        pass


class _FakeClient:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return await self._handler(kwargs)

    async def close(self) -> None:
        pass


class _FakeRateLimitError(Exception):
    def __init__(self, message: str, *, headers: dict[str, str] | None = None, body: Any = None) -> None:
        super().__init__(message)
        self.status_code = 429
        self.response = SimpleNamespace(status_code=429, headers=headers or {})
        self.body = body


def _text_chunk(text: str) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))])


def _tool_chunk(tc_id: str | None, name: str | None, args: str | None, index: int = 0) -> Any:
    tc = SimpleNamespace(
        index=index,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=args),
    )
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[tc]))])


class _FakeWS:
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
    def __init__(self) -> None:
        super().__init__()
        self.spoken: list[tuple[str, int | None]] = []
        self.audio_bytes = 0
        self._ctx = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, TTSSpeakFrame) and frame.text:
            self._ctx += 1
            ctx_id = f"ctx-{self._ctx}"
            meta = dict(frame.metadata) if isinstance(frame.metadata, dict) else {}
            self.spoken.append((frame.text, meta.get("generation_id")))
            from pipecat.frames.frames import TextType

            for f in (
                TTSStartedFrame(context_id=ctx_id),
                TTSTextFrame(text=frame.text, text_type=TextType.SENTENCE, context_id=ctx_id),
                TTSAudioRawFrame(audio=b"\x01\x02" * 160, sample_rate=24000, num_channels=1, context_id=ctx_id),
                TTSStoppedFrame(context_id=ctx_id),
            ):
                f.metadata = dict(meta)
                self.audio_bytes += len(f.audio) if isinstance(f, TTSAudioRawFrame) else 0
                await self.push_frame(f, direction)
            return
        await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_first_native_tool_delta_recognized_as_first_content() -> None:
    """A valid tool-call name/argument delta stops the first-content timer."""
    targets = [
        LLMTarget(provider="gemini", model="gemini-3.5-flash-lite", base_url="https://g.test", api_key="k1"),
        LLMTarget(provider="groq", model="openai/gpt-oss-20b", base_url="https://q.test", api_key="k2"),
    ]
    executed: list[str] = []

    async def _gemini_handler(_kwargs: dict[str, Any]) -> _FakeStream:
        # First chunk arrives quickly with tool name, second chunk arrives AFTER
        # first_content_timeout_seconds (0.2s) with arguments.
        return _FakeStream(
            [
                _tool_chunk("call_1", "check_appointment_availability", None),
                _tool_chunk(None, None, '{"doctor": "Dr. Priya Nair"}'),
            ],
            delay_per_item=0.25,
        )

    async def _groq_handler(_kwargs: dict[str, Any]) -> _FakeStream:
        pytest.fail("Groq fallback must not be called when Gemini emitted tool-call delta")

    clients = {"gemini": _FakeClient(_gemini_handler), "groq": _FakeClient(_groq_handler)}
    metrics = SessionMetrics(session_id="s-tool-delta")
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-tool-delta",
        session_metrics=metrics,
        health_registry=ProviderHealthRegistry(),
        first_content_timeout_seconds=0.35,
        total_first_content_budget_seconds=1.0,
        client_factory=lambda t: clients[t.provider],
    )

    async def _fake_run(calls: list[Any]) -> None:
        executed.extend(c.function_name for c in calls)

    svc.run_function_calls = _fake_run  # type: ignore[method-assign]
    ctx = LLMContext(messages=[{"role": "user", "content": "Check availability"}])
    frame = LLMContextFrame(context=ctx)
    frame.metadata = {"turn_id": 1, "generation_id": metrics.start_generation(user_message_ref=None).generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert executed == ["check_appointment_availability"]
    assert len(clients["groq"].calls) == 0


@pytest.mark.asyncio
async def test_gemini_timeout_falls_back_to_groq_with_short_cooldown() -> None:
    clock = _FakeClock(100.0)
    health = ProviderHealthRegistry(clock=clock)
    targets = [
        LLMTarget(provider="gemini", model="gemini-3.5-flash-lite", base_url="https://g.test", api_key="k1"),
        LLMTarget(provider="groq", model="openai/gpt-oss-20b", base_url="https://q.test", api_key="k2"),
    ]

    async def _gemini_handler(_kwargs: dict[str, Any]) -> _FakeStream:
        await asyncio.sleep(1.5)
        return _FakeStream([_text_chunk("Too late")])

    async def _groq_handler(_kwargs: dict[str, Any]) -> _FakeStream:
        return _FakeStream([_text_chunk("Hello from Groq.")])

    clients = {"gemini": _FakeClient(_gemini_handler), "groq": _FakeClient(_groq_handler)}
    metrics = SessionMetrics(session_id="s-fallback")
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-fallback",
        session_metrics=metrics,
        health_registry=health,
        first_content_timeout_seconds=0.15,
        total_first_content_budget_seconds=1.5,
        client_factory=lambda t: clients[t.provider],
    )
    pushed: list[Frame] = []

    async def _capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    svc.push_frame = _capture  # type: ignore[method-assign]
    ctx = LLMContext(messages=[{"role": "user", "content": "Hi"}])
    frame = LLMContextFrame(context=ctx)
    frame.metadata = {"turn_id": 1, "generation_id": metrics.start_generation(user_message_ref=None).generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert len(clients["gemini"].calls) == 1
    assert len(clients["groq"].calls) == 1
    assert health.is_cooling_down("gemini", "gemini-3.5-flash-lite") is True
    # Soft timeout cooldown must be <= 4.0s (not 15.0s).
    clock.now += 4.1
    assert health.is_cooling_down("gemini", "gemini-3.5-flash-lite") is False


def test_groq_429_retry_after_and_safe_header_diagnostics() -> None:
    exc = _FakeRateLimitError(
        "secret transcript should never leak",
        headers={
            "Retry-After": "12",
            "x-ratelimit-limit-requests": "30",
            "x-ratelimit-remaining-requests": "28",
            "x-ratelimit-reset-requests": "4s",
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "7.5s",
        },
        body={"error": {"message": "raw secret body"}, "usage": {"prompt_tokens": 1200, "total_tokens": 1200}},
    )
    diag = extract_rate_limit_diagnostics(exc, provider="groq", model="openai/gpt-oss-20b")
    assert diag["rate_limit_category"] == "tokens_per_minute"
    assert diag["retry_after_seconds"] == 12.0
    assert diag["ratelimit_remaining_tokens"] == 0
    assert diag["ratelimit_reset_tokens_seconds"] == 7.5
    assert diag["reported_prompt_tokens"] == 1200
    assert "raw secret body" not in json.dumps(diag)
    assert "secret transcript" not in json.dumps(diag)

    classified = classify_llm_error(exc, default_cooldown_seconds=60.0)
    assert classified.code == "provider_rate_limited"
    assert classified.cooldown_seconds == 12.0
    assert classified.retry_after_enforced is True


@pytest.mark.asyncio
async def test_all_provider_cooldown_recovers_soft_timeout_never_bypasses_retry_after() -> None:
    clock = _FakeClock(100.0)
    health = ProviderHealthRegistry(clock=clock)
    targets = [
        LLMTarget(provider="gemini", model="gemini-3.5-flash-lite", base_url="https://g.test", api_key="k1"),
        LLMTarget(provider="groq", model="openai/gpt-oss-20b", base_url="https://q.test", api_key="k2"),
    ]
    # Gemini had a soft latency timeout; Groq is under hard Retry-After.
    health.record_failure(
        "gemini", "gemini-3.5-flash-lite",
        scope="model", reason="first_token_timeout", cooldown_seconds=4.0, retry_after_enforced=False,
    )
    health.record_failure(
        "groq", "openai/gpt-oss-20b",
        scope="model", reason="provider_rate_limited", cooldown_seconds=30.0, retry_after_enforced=True,
    )

    async def _gemini_ok(_kwargs: dict[str, Any]) -> _FakeStream:
        return _FakeStream([_text_chunk("Recovered response.")])

    async def _groq_fail(_kwargs: dict[str, Any]) -> _FakeStream:
        pytest.fail("Must never bypass Retry-After on Groq")

    clients = {"gemini": _FakeClient(_gemini_ok), "groq": _FakeClient(_groq_fail)}
    metrics = SessionMetrics(session_id="s-cooldown-rec")
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-cooldown-rec",
        session_metrics=metrics,
        health_registry=health,
        client_factory=lambda t: clients[t.provider],
    )
    pushed: list[Frame] = []

    async def _capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    svc.push_frame = _capture  # type: ignore[method-assign]
    ctx = LLMContext(messages=[{"role": "user", "content": "Hello again"}])
    frame = LLMContextFrame(context=ctx)
    frame.metadata = {"turn_id": 2, "generation_id": metrics.start_generation(user_message_ref=None).generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert len(clients["gemini"].calls) == 1
    assert len(clients["groq"].calls) == 0


@pytest.mark.asyncio
async def test_no_silent_committed_turn_when_all_providers_under_retry_after() -> None:
    clock = _FakeClock(100.0)
    health = ProviderHealthRegistry(clock=clock)
    targets = [
        LLMTarget(provider="gemini", model="gemini-3.5-flash-lite", base_url="https://g.test", api_key="k1"),
        LLMTarget(provider="groq", model="openai/gpt-oss-20b", base_url="https://q.test", api_key="k2"),
    ]
    health.record_failure(
        "gemini", "gemini-3.5-flash-lite",
        scope="model", reason="provider_rate_limited", cooldown_seconds=30.0, retry_after_enforced=True,
    )
    health.record_failure(
        "groq", "openai/gpt-oss-20b",
        scope="model", reason="provider_rate_limited", cooldown_seconds=30.0, retry_after_enforced=True,
    )
    metrics = SessionMetrics(session_id="s-no-silent")
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-no-silent",
        session_metrics=metrics,
        health_registry=health,
        client_factory=lambda _t: _FakeClient(lambda _k: pytest.fail("Should not call provider under Retry-After")),
    )
    # Simulate an apology spoken 6 seconds ago (inside old 20s dedup window).
    svc._last_fallback_speech_at = time.monotonic() - 6.0
    pushed: list[Frame] = []

    async def _capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    svc.push_frame = _capture  # type: ignore[method-assign]
    ctx = LLMContext(messages=[{"role": "user", "content": "Are you there?"}])
    frame = LLMContextFrame(context=ctx)
    frame.metadata = {"turn_id": 15, "generation_id": metrics.start_generation(user_message_ref=None).generation_id}
    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

    spoken_frames = [f for f in pushed if isinstance(f, TTSSpeakFrame)]
    assert len(spoken_frames) == 1
    assert spoken_frames[0].text == DETERMINISTIC_UNAVAILABLE_MESSAGE


def test_format_availability_message_zero_one_multiple() -> None:
    today = date(2026, 12, 30)
    tomorrow = today + timedelta(days=1)

    # Zero slots
    empty = {"status": "unavailable", "requested_date": today.isoformat(), "slots": []}
    assert "Today" in (format_availability_message(empty, now_date=today) or "")

    # One slot
    one = {
        "status": "available",
        "slots": [
            {"slot_id": "s1", "date": today.isoformat(), "start_time": "5:00 PM", "doctor": "Dr. Priya Nair", "service": "General consultation"},
        ],
    }
    msg_one = format_availability_message(one, now_date=today)
    assert msg_one == "Today, Doctor Priya Nair has a consultation at 5 PM. Would you like to book it?"

    # Multiple slots grouped chronologically
    multi = {
        "status": "available",
        "slots": [
            {"slot_id": "s1", "date": today.isoformat(), "start_time": "5:00 PM", "doctor": "Dr. Priya Nair", "service": "General consultation"},
            {"slot_id": "s2", "date": tomorrow.isoformat(), "start_time": "9:00 AM", "doctor": "Dr. Arjun Rao", "service": "General consultation"},
            {"slot_id": "s3", "date": tomorrow.isoformat(), "start_time": "11:00 AM", "doctor": "Dr. Arjun Rao", "service": "General consultation"},
        ],
    }
    msg_multi = format_availability_message(multi, now_date=today)
    assert msg_multi == (
        "Today, Doctor Priya Nair has a consultation at 5 PM. "
        "Tomorrow, Doctor Arjun Rao has 9 AM and 11 AM. Which works best?"
    )


@pytest.mark.asyncio
async def test_availability_direct_speech_skips_second_llm_request_and_keeps_context() -> None:
    settings = Settings(
        app_env="test",
        deepgram_api_key="test-dg",
        groq_api_key="test-groq",
        tool_ack_delay_seconds=5.0,
        business_timezone="Asia/Kolkata",
    )
    agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="BrightSmile",
        system_prompt="Dental receptionist.",
        voice_id="aura-2-vesta-en",
        greeting_message="",
    )
    metrics = SessionMetrics(session_id="s-direct-avail")
    mem = SessionToolMemory(
        session_id="s-direct-avail",
        user_id=str(uuid.uuid4()),
        organization_id=agent.organization_id,
        agent_id=agent.agent_id,
    )
    slots_payload = [
        {"slot_id": "slot_p1", "date": "2026-12-30", "start_time": "5:00 PM", "end_time": "5:30 PM", "doctor": "Dr. Priya Nair", "service": "General consultation"},
        {"slot_id": "slot_a1", "date": "2026-12-31", "start_time": "9:00 AM", "end_time": "9:30 AM", "doctor": "Dr. Arjun Rao", "service": "General consultation"},
    ]

    class _AvailExecutor:
        memory = mem
        enabled_tools = {"check_appointment_availability"}
        calls = 0

        async def execute_llm_tool(self, **_kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            mem.record_offered_slots(slots_payload)
            return {"status": "available", "slots": slots_payload, "summary": "2 slot(s) found"}

    exec_stub = _AvailExecutor()
    llm_calls = 0

    async def _llm_handler(_kwargs: dict[str, Any]) -> _FakeStream:
        nonlocal llm_calls
        llm_calls += 1
        return _FakeStream([_tool_chunk("call_avail_1", "check_appointment_availability", "{}")])

    llm = ResilientLLMService(
        targets=[LLMTarget(provider="groq", model="openai/gpt-oss-20b", base_url="https://q.test", api_key="k")],
        session_id="s-direct-avail",
        session_metrics=metrics,
        health_registry=ProviderHealthRegistry(),
        client_factory=lambda _t: _FakeClient(_llm_handler),
    )
    tts = _RecordingTTS()
    bundle = build_voice_pipeline(
        websocket=_FakeWS(),
        session_id="s-direct-avail",
        settings=settings,
        agent_config=agent,
        metrics=metrics,
        services=(_NoopSTT(), llm, tts),
        tool_executor=exec_stub,
        enabled_tools={"check_appointment_availability"},
    )
    runner_task = asyncio.create_task(bundle.runner.run(bundle.task))
    try:
        await bundle.task.queue_frame(
            TranscriptionFrame(text="What appointments are available?", user_id="u1", timestamp="")
        )
        await bundle.task.queue_frame(VADUserStoppedSpeakingFrame())
        for _ in range(40):
            if tts.spoken:
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.15)
        assert exec_stub.calls == 1
        assert llm_calls == 1  # No 2nd LLM continuation request!
        assert tts.spoken
        assert "Doctor Priya Nair" in tts.spoken[0][0]
        assert "Doctor Arjun Rao" in tts.spoken[0][0]
        assert tts.audio_bytes > 0
        # Full structured result with exact slot_ids retained in LLM context.
        tool_msgs = [m for m in bundle.context.get_messages() if m.get("role") == "tool"]
        assert tool_msgs
        assert "slot_p1" in str(tool_msgs[0].get("content"))
        assert "slot_a1" in str(tool_msgs[0].get("content"))
    finally:
        await bundle.task.queue_frame(EndFrame())
        await asyncio.wait_for(runner_task, timeout=5.0)


def test_booking_and_cancellation_spoken_results_regression() -> None:
    booked = render_spoken_tool_result(
        "book_appointment",
        {"status": "booked", "booking_reference": "AV-123456", "message": "Your consultation is confirmed. Your booking reference is AV-123456."},
    )
    assert booked and "AV-123456" in booked

    cancelled = render_spoken_tool_result(
        "cancel_appointment",
        {"status": "cancelled", "booking_reference": "AV-123456"},
    )
    assert cancelled and "AV-123456" in cancelled and "cancelled" in cancelled.lower()

    # search_knowledge must still use native LLM continuation.
    assert render_spoken_tool_result("search_knowledge", {"status": "found", "evidence": []}) is None
