"""Focused offline tests for Phase 4: latency, timeout budgets, diagnostics, and ack concurrency."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from pipecat.frames.frames import (
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    LLMContextFrame,
    LLMTextFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.utils.asyncio.task_manager import TaskManager

from app.config import Settings
from app.tools.registry import TOOL_REGISTRY
from app.voice.agent_config import AgentConfig
from app.voice.llm_provider import (
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
    build_llm_targets,
)
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import compose_system_prompt
from app.voice.streaming_tts import StreamingDeepgramTTSService


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[object] | None = None,
    finish_reason: str | None = None,
    usage: object | None = None,
) -> object:
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        reasoning=None,
        tool_calls=tool_calls,
        model_extra={},
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


class _FakeStream:
    def __init__(self, items: list[object | Exception], *, delay_s: float = 0.0, hang_after: int | None = None):
        self._items = items
        self._delay_s = delay_s
        self._hang_after = hang_after
        self.closed = False

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for idx, item in enumerate(self._items):
            if self._hang_after is not None and idx >= self._hang_after:
                await asyncio.sleep(30.0)
            if self._delay_s > 0:
                await asyncio.sleep(self._delay_s)
            if isinstance(item, Exception):
                raise item
            yield item


def _make_targets() -> list[LLMTarget]:
    return [
        LLMTarget(
            provider="cloudflare",
            model="@cf/zai-org/glm-4.7-flash",
            base_url="https://api.cloudflare.com/client/v4/accounts/acct/ai/v1",
            api_key="cf-secret-token",
            enable_thinking=False,
            max_completion_tokens=320,
        ),
        LLMTarget(
            provider="gemini",
            model="gemini-3.5-flash-lite",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="gem-secret-token",
            reasoning_effort="minimal",
        ),
    ]


def _make_service(
    clients: dict[str, object],
    *,
    session_metrics: SessionMetrics | None = None,
    health: ProviderHealthRegistry | None = None,
    first_content_timeout: float = 0.3,
    total_fc_budget: float = 0.65,
    max_failover: float = 1.5,
    turn_budget: float = 1.5,
) -> ResilientLLMService:
    metrics = session_metrics or SessionMetrics(session_id="test-p4")
    svc = ResilientLLMService(
        targets=_make_targets(),
        session_id="test-p4",
        session_metrics=metrics,
        health_registry=health or ProviderHealthRegistry(),
        request_timeout_seconds=2.0,
        first_content_timeout_seconds=first_content_timeout,
        total_first_content_budget_seconds=total_fc_budget,
        failover_strategy="budgeted_chain",
        max_failover_duration_seconds=max_failover,
        turn_budget_seconds=turn_budget,
        client_factory=lambda t: clients[t.provider],
    )
    return svc


class _FakeClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **params):
        self.calls.append(params)
        return await self._handler(params)


@pytest.mark.asyncio
async def test_session_startup_logs_sanitized_effective_config(caplog):
    metrics = SessionMetrics(session_id="test-p4-cfg")
    with caplog.at_level(logging.INFO):
        _make_service({"cloudflare": _FakeClient(lambda _: None), "gemini": _FakeClient(lambda _: None)}, session_metrics=metrics)

    cfg_records = [r for r in caplog.records if getattr(r, "event", None) == "llm_session_config"]
    assert len(cfg_records) == 1
    rec = cfg_records[0]
    assert rec.first_content_timeout_seconds == 0.3
    assert rec.total_first_content_budget_seconds == 0.65
    assert rec.targets[0]["provider"] == "cloudflare"
    assert rec.targets[0]["enable_thinking"] is False
    assert rec.targets[0]["reasoning_mode"] == "disabled"
    assert rec.targets[0]["max_completion_tokens"] == 320
    # Never expose credentials.
    serialized = str(rec.__dict__)
    assert "cf-secret-token" not in serialized
    assert "gem-secret-token" not in serialized


@pytest.mark.asyncio
async def test_effective_cloudflare_thinking_settings_from_env_model():
    settings = Settings(
        _env_file=None,
        llm_primary_provider="cloudflare",
        llm_primary_model="@cf/zai-org/glm-4.7-flash",
        llm_cloudflare_enable_thinking=False,
        llm_cloudflare_max_completion_tokens=320,
        cloudflare_account_id="acct-id",
        cloudflare_api_token="acct-tok",
    )
    targets = build_llm_targets(settings)
    assert len(targets) == 1
    assert targets[0].enable_thinking is False
    assert targets[0].max_completion_tokens == 320

    cf_client = _FakeClient(lambda _: _ok_stream())

    async def _ok_stream():
        return _FakeStream([_chunk(content="Hi.", finish_reason="stop")])

    svc = _make_service({"cloudflare": cf_client, "gemini": _FakeClient(lambda _: _ok_stream())})
    params = svc._build_params(targets[0], {"messages": [{"role": "user", "content": "Hello"}]})
    assert params["max_completion_tokens"] == 320
    assert params["stream_options"] == {"include_usage": True}
    assert params["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.asyncio
async def test_timeout_before_headers_falls_back_and_logs_diagnostics(caplog):
    async def slow_headers(_params):
        await asyncio.sleep(5.0)

    async def fast_gemini(_params):
        return _FakeStream([
            _chunk(
                content="Consultation is 500 rupees.",
                finish_reason="stop",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=6, total_tokens=16, completion_tokens_details=None),
            )
        ])

    cf_client = _FakeClient(slow_headers)
    gem_client = _FakeClient(fast_gemini)
    metrics = SessionMetrics(session_id="test-p4-hdr")
    rec = metrics.start_generation(turn_id=1)
    svc = _make_service({"cloudflare": cf_client, "gemini": gem_client}, session_metrics=metrics, first_content_timeout=0.15, total_fc_budget=0.8)

    pushed = []
    svc.push_frame = lambda frame, direction=FrameDirection.DOWNSTREAM: _append(pushed, frame)

    with caplog.at_level(logging.INFO):
        await svc._run_with_failover(LLMContext([{"role": "user", "content": "Fee?"}]), turn_id=1, gen_id=rec.generation_id)

    assert any(isinstance(f, LLMTextFrame) and "500" in f.text for f in pushed)
    fail_logs = [r for r in caplog.records if r.getMessage() == "llm_provider_attempt_failed"]
    ok_logs = [r for r in caplog.records if r.getMessage() == "llm_provider_attempt_completed"]
    assert len(fail_logs) == 1
    assert fail_logs[0].provider == "cloudflare"
    assert fail_logs[0].provider_headers_ms is None
    assert fail_logs[0].first_token_timed_out is True
    assert fail_logs[0].reasoning_mode == "disabled"
    assert fail_logs[0].configured_completion_limit == 320
    assert len(ok_logs) == 1
    assert ok_logs[0].provider == "gemini"
    assert ok_logs[0].finish_reason == "stop"
    assert ok_logs[0].prompt_tokens == 10
    assert ok_logs[0].completion_tokens == 6
    assert ok_logs[0].first_chunk_ms is not None
    assert ok_logs[0].remaining_turn_budget_ms is not None
    assert ok_logs[0].remaining_fc_budget_ms is not None


@pytest.mark.asyncio
async def test_headers_received_without_usable_content_closes_stream_and_falls_back(caplog):
    cf_stream = _FakeStream([_chunk(content=None)], hang_after=0)

    async def cf_headers_then_stall(_params):
        return cf_stream

    async def gem_ok(_params):
        return _FakeStream([_chunk(content="Open 9 AM to 6 PM.", finish_reason="stop")])

    metrics = SessionMetrics(session_id="test-p4-stall")
    rec = metrics.start_generation(turn_id=1)
    svc = _make_service(
        {"cloudflare": _FakeClient(cf_headers_then_stall), "gemini": _FakeClient(gem_ok)},
        session_metrics=metrics,
        first_content_timeout=0.15,
        total_fc_budget=0.8,
    )
    pushed = []
    svc.push_frame = lambda frame, direction=FrameDirection.DOWNSTREAM: _append(pushed, frame)

    with caplog.at_level(logging.WARNING):
        await svc._run_with_failover(LLMContext([{"role": "user", "content": "Hours?"}]), turn_id=1, gen_id=rec.generation_id)

    assert cf_stream.closed is True
    assert any(isinstance(f, LLMTextFrame) and "9 AM" in f.text for f in pushed)
    fail_logs = [r for r in caplog.records if r.getMessage() == "llm_provider_attempt_failed"]
    assert len(fail_logs) == 1
    assert fail_logs[0].provider_headers_ms is not None
    assert fail_logs[0].first_token_timed_out is True


@pytest.mark.asyncio
async def test_shared_first_content_budget_across_tool_continuation_and_excludes_tool_time():
    """Prior failed LLM attempt reduces continuation FC budget, while legitimate tool time does not."""
    async def cf_stall(_params):
        await asyncio.sleep(5.0)

    async def gem_ok(_params):
        return _FakeStream([_chunk(content="Done.", finish_reason="stop")])

    metrics = SessionMetrics(session_id="test-p4-budget")
    rec = metrics.start_generation(turn_id=1)
    svc = _make_service(
        {"cloudflare": _FakeClient(cf_stall), "gemini": _FakeClient(gem_ok)},
        session_metrics=metrics,
        first_content_timeout=0.2,
        total_fc_budget=0.8,
        max_failover=2.0,
        turn_budget=2.0,
    )
    pushed = []
    svc.push_frame = lambda frame, direction=FrameDirection.DOWNSTREAM: _append(pushed, frame)

    # Pass 1: Cloudflare stalls 0.2s (charged to FC budget), Gemini succeeds quickly.
    await svc._run_with_failover(LLMContext([{"role": "user", "content": "Fee?"}]), turn_id=1, gen_id=rec.generation_id)
    rem_after_pass1 = svc._get_remaining_fc_budget(1, 0.0)
    assert rem_after_pass1 < 0.62
    assert rem_after_pass1 > 0.25

    # Simulate 0.3s of legitimate tool execution: FC budget must remain unchanged.
    await asyncio.sleep(0.3)
    rem_after_tool = svc._get_remaining_fc_budget(1, 0.0)
    assert rem_after_tool == pytest.approx(rem_after_pass1, abs=0.001)

    # Now exhaust the remaining FC budget and confirm continuation stops immediately.
    svc._charge_fc_budget(1, rem_after_tool)
    gem_calls_before = len(svc._raw_clients["gemini"].calls)
    rec2 = metrics.start_generation(turn_id=1)
    await svc._run_with_failover(
        LLMContext([{"role": "user", "content": "Fee?"}]),
        turn_id=1,
        gen_id=rec2.generation_id,
        is_tool_continuation=True,
    )
    # Continuation must NOT make a fresh full-budget request.
    assert len(svc._raw_clients["gemini"].calls) == gem_calls_before


@pytest.mark.asyncio
async def test_retry_after_header_preserved_in_cooldown():
    req = httpx.Request("POST", "https://example.com/v1/chat/completions")
    resp = httpx.Response(429, headers={"Retry-After": "45"}, request=req)

    class _RateLimitErr(Exception):
        status_code = 429
        response = resp

    async def cf_429(_params):
        raise _RateLimitErr("rate limited")

    async def gem_ok(_params):
        return _FakeStream([_chunk(content="Fallback OK.", finish_reason="stop")])

    health = ProviderHealthRegistry()
    metrics = SessionMetrics(session_id="test-p4-429")
    rec = metrics.start_generation(turn_id=1)
    svc = _make_service(
        {"cloudflare": _FakeClient(cf_429), "gemini": _FakeClient(gem_ok)},
        session_metrics=metrics,
        health=health,
    )
    svc.push_frame = lambda frame, direction=FrameDirection.DOWNSTREAM: _noop()

    await svc._run_with_failover(LLMContext([{"role": "user", "content": "Hi"}]), turn_id=1, gen_id=rec.generation_id)
    snap = health.snapshot()
    cf_entry = snap["models"]["cloudflare:@cf/zai-org/glm-4.7-flash"]
    assert cf_entry["reason"] == "provider_rate_limited"
    assert cf_entry["remaining_cooldown_s"] > 40.0
    assert health.select_earliest_latency_recovery(_make_targets()[:1]) is None


@pytest.mark.asyncio
async def test_cancellation_during_attempt_releases_probe_and_affinity():
    started = asyncio.Event()

    async def cf_wait(_params):
        started.set()
        await asyncio.sleep(5.0)

    health = ProviderHealthRegistry()
    metrics = SessionMetrics(session_id="test-p4-cancel")
    rec = metrics.start_generation(turn_id=1)
    svc = _make_service(
        {"cloudflare": _FakeClient(cf_wait), "gemini": _FakeClient(cf_wait)},
        session_metrics=metrics,
        health=health,
        first_content_timeout=2.0,
    )
    task = asyncio.create_task(
        svc._run_with_failover(LLMContext([{"role": "user", "content": "Hi"}]), turn_id=1, gen_id=rec.generation_id)
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert 1 not in svc._turn_tool_affinity


@pytest.mark.asyncio
async def test_successful_first_tool_call_delta_triggers_single_execution(caplog):
    tc_delta = SimpleNamespace(
        index=0,
        id="call_abc123",
        function=SimpleNamespace(name="search_knowledge", arguments='{"query":"fee"}'),
        extra_content=None,
        model_extra={},
    )

    async def cf_tool(_params):
        return _FakeStream([_chunk(tool_calls=[tc_delta], finish_reason="tool_calls")])

    metrics = SessionMetrics(session_id="test-p4-tool")
    rec = metrics.start_generation(turn_id=1)
    svc = _make_service({"cloudflare": _FakeClient(cf_tool), "gemini": _FakeClient(cf_tool)}, session_metrics=metrics)
    executed = []

    async def _run_fc(calls):
        executed.extend(calls)

    svc.run_function_calls = _run_fc
    svc.push_frame = lambda frame, direction=FrameDirection.DOWNSTREAM: _noop()

    with caplog.at_level(logging.INFO):
        await svc._run_with_failover(LLMContext([{"role": "user", "content": "Fee?"}]), turn_id=1, gen_id=rec.generation_id)

    assert len(executed) == 1
    assert executed[0].function_name == "search_knowledge"
    ok_logs = [r for r in caplog.records if r.getMessage() == "llm_provider_attempt_completed"]
    assert len(ok_logs) == 1
    assert ok_logs[0].first_tool_call_ms is not None
    assert ok_logs[0].tool_call_count == 1
    assert ok_logs[0].tool_args_complete is True


@pytest.mark.asyncio
async def test_streaming_tts_bypasses_function_call_result_while_ack_audio_queued():
    """FunctionCallResultFrame must not wait behind StreamingDeepgramTTSService._audio_context_manager."""
    tts = StreamingDeepgramTTSService(api_key="fake-key", voice="aura-asteria-en")
    pushed: list[object] = []

    async def _capture(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    tts.push_frame = _capture

    # Spy on _audio_context_manager.put_frame: if function frames were queued there,
    # they would block behind slow-tool acknowledgement synthesis/streaming.
    queued_in_ctx: list[object] = []

    async def _ctx_put(frame):
        queued_in_ctx.append(frame)

    tts._audio_context_manager = SimpleNamespace(put_frame=_ctx_put)

    in_prog = FunctionCallInProgressFrame(
        function_name="search_knowledge",
        tool_call_id="call_1",
        arguments={"query": "fee"},
    )
    result = FunctionCallResultFrame(
        function_name="search_knowledge",
        tool_call_id="call_1",
        arguments={"query": "fee"},
        result={"status": "ok"},
    )

    await tts.process_frame(in_prog, FrameDirection.DOWNSTREAM)
    await tts.process_frame(result, FrameDirection.DOWNSTREAM)

    assert pushed == [in_prog, result]
    assert queued_in_ctx == []


def test_patient_name_schema_and_multipart_knowledge_rule():
    desc = TOOL_REGISTRY["book_appointment"].json_properties["patient_name"]["description"].lower()
    assert "surname" in desc
    assert "combine" in desc
    assert "single" in desc
    assert "someone else" in desc
    assert "caller's name" in desc

    prompt = compose_system_prompt(
        AgentConfig(
            agent_id="agent-1",
            organization_id="org-1",
            name="Smile Clinic",
            system_prompt="Be helpful.",
            greeting_message="Hello!",
            voice_id="aura-2-vesta-en",
        ),
        enabled_tools={"search_knowledge", "check_appointment_availability", "book_appointment", "cancel_appointment"},
    )
    assert "multi-part knowledge question" in prompt.lower()
    assert "someone else" in prompt.lower()
    assert "never substitute the caller's name" in prompt.lower()


@pytest.mark.asyncio
async def test_streaming_tts_delivers_function_result_during_inflight_ack_synthesis():
    """FunctionCallResultFrame bypasses __process_queue while TTSSpeakFrame holds pause."""
    tts = StreamingDeepgramTTSService(api_key="fake-key", voice="aura-asteria-en")
    tts._pause_frame_processing = True

    ack_started = asyncio.Event()
    ack_finished = asyncio.Event()
    events: list[tuple[str, float]] = []

    async def _fake_connect():
        return None

    async def _fake_run_tts(text: str, context_id: str):
        ack_started.set()
        await asyncio.sleep(0.2)
        ack_finished.set()
        yield TTSStoppedFrame(context_id=context_id)

    tts._connect = _fake_connect
    tts._disconnect = _fake_connect
    tts._connect_websocket = _fake_connect
    tts.run_tts = _fake_run_tts
    tts._websocket = SimpleNamespace(
        state=None,
        send=lambda _payload: _noop(),
    )

    loop = asyncio.get_running_loop()
    task_manager = TaskManager()
    await tts.setup(
        FrameProcessorSetup(
            clock=MagicMock(),
            task_manager=task_manager,
            pipeline_worker=MagicMock(),
        )
    )

    class _DownstreamSink:
        async def queue_frame(self, frame, direction=FrameDirection.DOWNSTREAM, callback=None):
            if isinstance(frame, FunctionCallResultFrame):
                events.append(("fc_result", loop.time()))
            elif isinstance(frame, TTSStoppedFrame):
                events.append(("tts_stopped", loop.time()))
            elif isinstance(frame, LLMTextFrame):
                events.append(("llm_text", loop.time()))

    tts._next = _DownstreamSink()
    await tts.queue_frame(StartFrame())

    # Send TTSSpeakFrame which holds the TTS processor paused while run_tts runs.
    await tts.queue_frame(TTSSpeakFrame(text="One moment, please.", append_to_context=False))
    await asyncio.wait_for(ack_started.wait(), timeout=1.0)
    await tts.pause_processing_frames()

    fc_result = FunctionCallResultFrame(
        function_name="search_knowledge",
        tool_call_id="call_ack_1",
        arguments={"query": "opening hours"},
        result={"status": "found"},
    )
    t_sent = loop.time()
    await tts.queue_frame(fc_result)

    # FunctionCallResultFrame must arrive immediately while ack synthesis is still running.
    fc_times = [t for name, t in events if name == "fc_result"]
    assert len(fc_times) == 1
    assert (fc_times[0] - t_sent) < 0.05
    assert not ack_finished.is_set()

    await asyncio.wait_for(ack_finished.wait(), timeout=1.0)
    await tts.resume_processing_frames()
    await tts.cleanup()


@pytest.mark.asyncio
async def test_turn8_continuation_tries_groq_after_affinity_timeout():
    """Pass 1: Cloudflare timeout -> Gemini tool call. Pass 2: Gemini timeout -> Groq succeeds."""
    targets = _make_targets() + [
        LLMTarget(
            provider="groq",
            model="openai/gpt-oss-20b",
            base_url="https://api.groq.com/openai/v1",
            api_key="groq-secret-token",
            reasoning_effort="low",
        )
    ]

    tc_delta = SimpleNamespace(
        index=0,
        id="call_t8",
        function=SimpleNamespace(name="search_knowledge", arguments='{"query":"hours and address"}'),
        extra_content=None,
        model_extra={},
    )
    gem_pass = {"count": 0}

    async def cf_timeout(_params):
        await asyncio.sleep(5.0)

    async def gem_handler(_params):
        gem_pass["count"] += 1
        if gem_pass["count"] == 1:
            await asyncio.sleep(0.18)
            return _FakeStream([_chunk(tool_calls=[tc_delta], finish_reason="tool_calls")])
        # Pass 2: affinity Gemini times out, consuming remaining FC budget.
        await asyncio.sleep(5.0)

    async def groq_ok(_params):
        return _FakeStream([_chunk(content="Open 9 AM to 7 PM on MG Road.", finish_reason="stop")])

    clients = {
        "cloudflare": _FakeClient(cf_timeout),
        "gemini": _FakeClient(gem_handler),
        "groq": _FakeClient(groq_ok),
    }
    health = ProviderHealthRegistry()
    metrics = SessionMetrics(session_id="test-p4-t8")
    svc = ResilientLLMService(
        targets=targets,
        session_id="test-p4-t8",
        session_metrics=metrics,
        health_registry=health,
        request_timeout_seconds=3.0,
        first_content_timeout_seconds=0.35,
        total_first_content_budget_seconds=0.75,
        failover_strategy="budgeted_chain",
        max_failover_duration_seconds=3.0,
        turn_budget_seconds=3.0,
        client_factory=lambda t: clients[t.provider],
    )
    pushed: list[object] = []
    svc.push_frame = lambda frame, direction=FrameDirection.DOWNSTREAM: _append(pushed, frame)

    async def _noop_fc(_calls):
        return None

    svc.run_function_calls = _noop_fc

    # Pass 1: Cloudflare times out (~0.35s) -> Gemini returns tool call (~0.18s), leaving ~0.22s-0.30s FC budget.
    rec1 = metrics.start_generation(turn_id=8)
    await svc._run_with_failover(
        LLMContext([{"role": "user", "content": "What are your hours and address?"}]),
        turn_id=8,
        gen_id=rec1.generation_id,
    )
    assert gem_pass["count"] == 1
    affinity = svc._turn_tool_affinity[8]
    assert affinity.provider == "gemini"

    # Simulate realistic Turn 8 FC budget remaining right before Pass 2 (~0.28s > 0.25s).
    svc._turn_fc_remaining[8] = 0.28

    # Pass 2: Gemini affinity times out leaving ~0s FC budget, Cloudflare is cooling down,
    # and Groq must still be attempted within remaining_turn_budget and succeed.
    rec2 = metrics.start_generation(turn_id=8)
    await svc._run_with_failover(
        LLMContext([{"role": "user", "content": "What are your hours and address?"}]),
        turn_id=8,
        gen_id=rec2.generation_id,
        is_tool_continuation=True,
        affinity=affinity,
    )

    assert len(clients["groq"].calls) == 1
    assert any(isinstance(f, LLMTextFrame) and "MG Road" in f.text for f in pushed)


@pytest.mark.asyncio
async def test_stale_generation_rejection_and_interrupted_ack_cleanup():
    metrics = SessionMetrics(session_id="test-p4-stale")
    gen1 = metrics.start_generation(turn_id=1)
    ack = metrics.start_tool_ack_generation(turn_id=1, source_generation_id=gen1.generation_id)
    assert metrics.is_generation_allowed_for_audio(ack.generation_id) is True

    # Simulate barge-in invalidating turn/generation.
    metrics.invalidate_active_generation(reason="barge_in")
    assert metrics.is_generation_allowed_for_audio(ack.generation_id) is False
    assert metrics.is_generation_terminal_or_stale(gen1.generation_id) is True


@pytest.mark.asyncio
async def test_cancel_appointment_resolves_omitted_or_stt_truncated_session_booking():
    """Omitted or STT-truncated ref ('AVA58' -> 'AV-A58430') resolves unique active session booking."""
    import uuid
    from app.tools.confirmation import SessionToolMemory
    from app.tools.execution import ToolExecutor

    def _make_executor():
        mem = SessionToolMemory(
            session_id="sess-cancel-1",
            user_id=str(uuid.uuid4()),
            organization_id=str(uuid.uuid4()),
            agent_id=str(uuid.uuid4()),
        )
        ex = ToolExecutor(
            db=None,
            user_id=uuid.UUID(mem.user_id),
            organization_id=uuid.UUID(mem.organization_id),
            agent_id=uuid.UUID(mem.agent_id),
            enabled_tools={"check_appointment_availability", "book_appointment", "cancel_appointment"},
            memory=mem,
        )
        return ex, mem

    def _add_booking(mem: SessionToolMemory, ref: str, slot_id: str) -> None:
        mem.record_session_booking(
            {
                "booking_reference": ref,
                "slot_id": slot_id,
                "session_id": mem.session_id,
                "patient_name": "Asha Rao",
                "doctor": "Dr. Priya",
                "service": "Dental cleaning",
                "date": "2027-01-03",
                "start_time": "10:00",
                "end_time": "10:30",
            }
        )

    # 1. Unique booking + STT-truncated prefix "AVA58" -> resolves to AV-A58430 proposal.
    ex, mem = _make_executor()
    _add_booking(mem, "AV-A58430", "slot_1")
    res_prefix = await ex.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="tc_cxl_1",
        raw_arguments={"booking_reference": "AVA58"},
        turn_id="18",
    )
    assert res_prefix["status"] == "cancellation_confirmation_required"
    assert res_prefix["confirmation"]["booking_reference"] == "AV-A58430"

    # 2. Unique booking + omitted booking_reference -> resolves to AV-A58430 proposal.
    ex2, mem2 = _make_executor()
    _add_booking(mem2, "AV-A58430", "slot_1")
    res_omitted = await ex2.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="tc_cxl_2",
        raw_arguments={},
        turn_id="16",
    )
    assert res_omitted["status"] == "cancellation_confirmation_required"
    assert res_omitted["confirmation"]["booking_reference"] == "AV-A58430"

    # 3. Unknown/cross-session reference is still rejected even when another booking exists.
    res_other = await ex2.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="tc_cxl_3",
        raw_arguments={"booking_reference": "AV-999999"},
        turn_id="17",
    )
    assert res_other["status"] == "unauthorized_target"

    # 4. No booking in session -> omitted or unknown ref is rejected as unauthorized_target.
    ex_empty, _ = _make_executor()
    res_empty = await ex_empty.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="tc_cxl_4",
        raw_arguments={},
        turn_id="10",
    )
    assert res_empty["status"] == "unauthorized_target"

    # 5. Multiple active bookings with ambiguous prefix or omitted ref -> rejected safely.
    ex_multi, mem_multi = _make_executor()
    _add_booking(mem_multi, "AV-A58430", "slot_1")
    _add_booking(mem_multi, "AV-A58999", "slot_2")
    res_ambig = await ex_multi.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="tc_cxl_5",
        raw_arguments={"booking_reference": "AVA58"},
        turn_id="11",
    )
    assert res_ambig["status"] == "unauthorized_target"
    res_multi_omitted = await ex_multi.execute_llm_tool(
        tool_name="cancel_appointment",
        tool_call_id="tc_cxl_6",
        raw_arguments={},
        turn_id="12",
    )
    assert res_multi_omitted["status"] == "unauthorized_target"


async def _append(lst: list, item: object) -> None:
    lst.append(item)


async def _noop() -> None:
    return None
