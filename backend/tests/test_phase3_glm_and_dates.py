"""Focused Phase 3 offline tests for Cloudflare GLM diagnostics and date handling."""

from __future__ import annotations

import logging
import uuid
from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from pipecat.frames.frames import LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from app.config import Settings
from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import SessionToolMemory
from app.tools.execution import ToolExecutor
from app.tools.schemas import (
    CheckAppointmentAvailabilityInput,
    get_business_tz,
    resolve_local_date,
)
from app.voice.llm_provider import (
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
    build_llm_targets,
)


class _FakeStream:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = list(chunks)

    def __aiter__(self):
        self._idx = 0
        return self

    async def __anext__(self):
        if self._idx >= len(self._chunks):
            raise StopAsyncIteration
        item = self._chunks[self._idx]
        self._idx += 1
        return item

    async def close(self) -> None:
        return None


class _FakeClient:
    def __init__(self, streams: list[list[Any]]) -> None:
        self._streams = list(streams)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> _FakeStream:
        self.calls.append(kwargs)
        chunks = self._streams.pop(0) if self._streams else []
        return _FakeStream(chunks)

    async def close(self) -> None:
        return None


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
) -> Any:
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        reasoning=None,
        tool_calls=tool_calls,
        model_extra={},
    )
    choices = [SimpleNamespace(delta=delta, finish_reason=finish_reason)] if (
        content is not None or reasoning_content is not None or tool_calls is not None or finish_reason is not None
    ) else []
    return SimpleNamespace(choices=choices, usage=usage)


def _tc_delta(index: int = 0, tc_id: str | None = None, name: str | None = None, arguments: str | None = None) -> Any:
    return SimpleNamespace(
        index=index,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=arguments),
        extra_content=None,
        model_extra={},
    )


def _make_service(
    targets: list[LLMTarget],
    clients: dict[str, _FakeClient],
) -> tuple[ResilientLLMService, list[Any], list[dict[str, Any]]]:
    pushed: list[Any] = []
    fn_calls: list[dict[str, Any]] = []

    svc = ResilientLLMService(
        targets=targets,
        session_id="sess-p3",
        session_metrics=None,
        health_registry=ProviderHealthRegistry(),
        max_completion_tokens=160,
        client_factory=lambda t: clients[t.provider],
    )

    async def _fake_push(frame: Any, direction: Any = None) -> None:
        pushed.append(frame)

    async def _fake_run_fn(calls: list[Any]) -> None:
        for c in calls:
            fn_calls.append({"id": c.tool_call_id, "name": c.function_name, "args": c.arguments})

    svc.push_frame = _fake_push  # type: ignore[method-assign]
    svc.run_function_calls = _fake_run_fn  # type: ignore[method-assign]
    return svc, pushed, fn_calls


def test_provider_specific_config_isolation() -> None:
    settings = Settings(
        _env_file=None,
        cloudflare_account_id="acct-123",
        cloudflare_api_token="cf-tok",
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
        llm_primary_provider="cloudflare",
        llm_primary_model="@cf/zai-org/glm-4.7-flash",
        llm_fallback_enabled=True,
        llm_fallback_1_provider="gemini",
        llm_fallback_1_model="gemini-3.5-flash-lite",
        llm_fallback_2_provider="groq",
        llm_fallback_2_model="openai/gpt-oss-20b",
        llm_cloudflare_enable_thinking=False,
        llm_cloudflare_max_completion_tokens=320,
    )
    targets = build_llm_targets(settings)
    cf, gem, groq = targets
    svc, _, _ = _make_service(targets, {})

    cf_params = svc._build_params(cf, {"messages": [{"role": "user", "content": "hi"}]})
    gem_params = svc._build_params(gem, {"messages": [{"role": "user", "content": "hi"}]})
    groq_params = svc._build_params(groq, {"messages": [{"role": "user", "content": "hi"}]})

    assert cf_params["max_completion_tokens"] == 320
    assert cf_params["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert cf_params["stream_options"] == {"include_usage": True}
    assert "reasoning_effort" not in cf_params

    assert gem_params["max_completion_tokens"] == 160
    assert "extra_body" not in gem_params
    assert "stream_options" not in gem_params
    assert gem_params["reasoning_effort"] == "minimal"

    assert groq_params["max_completion_tokens"] == 160
    assert "extra_body" not in groq_params
    assert "stream_options" not in groq_params
    assert groq_params["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_valid_streamed_glm_tool_call_not_classified_empty(caplog: pytest.LogCaptureFixture) -> None:
    cf = LLMTarget("cloudflare", "@cf/zai-org/glm-4.7-flash", "https://cf.local", "k1", enable_thinking=False)
    clients = {
        "cloudflare": _FakeClient([[
            _chunk(tool_calls=[_tc_delta(0, "call_1", "check_appointment_availability", '{"date":')]),
            _chunk(tool_calls=[_tc_delta(0, None, None, '"2027-01-01"}')]),
            _chunk(finish_reason="tool_calls"),
        ]])
    }
    svc, pushed, fn_calls = _make_service([cf], clients)
    ctx = LLMContext(messages=[{"role": "user", "content": "tomorrow?"}])
    with caplog.at_level(logging.WARNING):
        await svc._run_with_failover(ctx, turn_id=1, gen_id=1)

    assert len(fn_calls) == 1
    assert fn_calls[0]["name"] == "check_appointment_availability"
    assert fn_calls[0]["args"] == {"date": "2027-01-01"}
    assert not any(r.message == "llm_provider_empty_response" for r in caplog.records)
    assert not any(isinstance(f, LLMTextFrame) for f in pushed)


@pytest.mark.asyncio
async def test_reasoning_only_exhausted_length_never_reaches_tts_and_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cf = LLMTarget("cloudflare", "@cf/zai-org/glm-4.7-flash", "https://cf.local", "k1")
    gem = LLMTarget("gemini", "gemini-3.5-flash-lite", "https://gem.local", "k2", reasoning_effort="minimal")
    secret_thought = "SECRET_INTERNAL_REASONING_NEVER_SPEAK"
    clients = {
        "cloudflare": _FakeClient([[
            _chunk(reasoning_content=secret_thought),
            _chunk(finish_reason="length"),
            _chunk(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=160, total_tokens=260, completion_tokens_details=None)),
        ]]),
        "gemini": _FakeClient([[
            _chunk(content="Hello from Gemini."),
            _chunk(finish_reason="stop"),
        ]]),
    }
    svc, pushed, _ = _make_service([cf, gem], clients)
    ctx = LLMContext(messages=[{"role": "user", "content": "hi"}])
    with caplog.at_level(logging.WARNING):
        await svc._run_with_failover(ctx, turn_id=1, gen_id=1)

    spoken = "".join(f.text for f in pushed if isinstance(f, LLMTextFrame))
    assert spoken == "Hello from Gemini."
    assert secret_thought not in spoken
    empty_logs = [r for r in caplog.records if r.message == "llm_provider_empty_response"]
    assert len(empty_logs) == 1
    rec = empty_logs[0]
    assert rec.empty_response_category == "completion_budget_exhausted_reasoning_only"  # type: ignore[attr-defined]
    assert rec.finish_reason == "length"  # type: ignore[attr-defined]
    assert rec.reasoning_chars == len(secret_thought)  # type: ignore[attr-defined]
    assert rec.completion_tokens == 160  # type: ignore[attr-defined]
    assert secret_thought not in str(rec.__dict__)


@pytest.mark.asyncio
async def test_incomplete_tool_args_logs_and_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    cf = LLMTarget("cloudflare", "@cf/zai-org/glm-4.7-flash", "https://cf.local", "k1")
    gem = LLMTarget("gemini", "gemini-3.5-flash-lite", "https://gem.local", "k2")
    clients = {
        "cloudflare": _FakeClient([[
            _chunk(tool_calls=[_tc_delta(0, "call_bad", "check_appointment_availability", '{"date":"2027-')]),
            _chunk(finish_reason="length"),
        ]]),
        "gemini": _FakeClient([[
            _chunk(content="Fallback response."),
            _chunk(finish_reason="stop"),
        ]]),
    }
    svc, pushed, fn_calls = _make_service([cf, gem], clients)
    ctx = LLMContext(messages=[{"role": "user", "content": "tomorrow?"}])
    with caplog.at_level(logging.WARNING):
        await svc._run_with_failover(ctx, turn_id=1, gen_id=1)

    assert fn_calls == []
    assert "".join(f.text for f in pushed if isinstance(f, LLMTextFrame)) == "Fallback response."
    assert any(r.message == "llm_tool_args_parse_failed" for r in caplog.records)


@pytest.mark.asyncio
async def test_empty_response_no_chunks_classified(caplog: pytest.LogCaptureFixture) -> None:
    cf = LLMTarget("cloudflare", "@cf/zai-org/glm-4.7-flash", "https://cf.local", "k1")
    gem = LLMTarget("gemini", "gemini-3.5-flash-lite", "https://gem.local", "k2")
    clients = {
        "cloudflare": _FakeClient([[]]),
        "gemini": _FakeClient([[_chunk(content="OK."), _chunk(finish_reason="stop")]]),
    }
    svc, _, _ = _make_service([cf, gem], clients)
    ctx = LLMContext(messages=[{"role": "user", "content": "hi"}])
    with caplog.at_level(logging.WARNING):
        await svc._run_with_failover(ctx, turn_id=1, gen_id=1)
    empty_logs = [r for r in caplog.records if r.message == "llm_provider_empty_response"]
    assert len(empty_logs) == 1
    assert empty_logs[0].empty_response_category == "no_response_chunks"  # type: ignore[attr-defined]


def test_dec_31_to_jan_1_tomorrow_and_invalid_dates() -> None:
    tz = get_business_tz("Asia/Kolkata")
    now = datetime(2026, 12, 31, 15, 30, tzinfo=tz)

    assert resolve_local_date("tomorrow", tz=tz, now=now) == (date(2027, 1, 1), None)
    assert resolve_local_date("2027-01-01", tz=tz, now=now) == (date(2027, 1, 1), None)
    assert resolve_local_date("1 January", tz=tz, now=now) == (date(2027, 1, 1), None)
    assert resolve_local_date("today", tz=tz, now=now) == (date(2026, 12, 31), None)
    assert resolve_local_date("2026-12-30", tz=tz, now=now) == (None, "past_date")
    assert resolve_local_date("evening", tz=tz, now=now) == (None, "missing_date")
    assert resolve_local_date("not-a-date", tz=tz, now=now) == (None, "invalid_date")


@pytest.mark.asyncio
async def test_simulator_explicit_date_empty_date_open_ended_and_exact_slot() -> None:
    sim = AppointmentSimulator()
    tz = get_business_tz("Asia/Kolkata")
    now = datetime(2026, 12, 31, 15, 30, tzinfo=tz)
    org_id = "org-1"
    agent_id = "agent-1"

    # Explicit tomorrow (Dec 31 -> Jan 1) returns only 2027-01-01 slots.
    tomorrow_slots = await sim.check_availability(
        organization_id=org_id,
        agent_id=agent_id,
        target_date=date(2027, 1, 1),
        tz_name="Asia/Kolkata",
        now=now,
        limit=3,
    )
    assert tomorrow_slots
    assert all(s["date"] == "2027-01-01" for s in tomorrow_slots)

    # Sunday 2027-01-03 is closed -> returns 0 slots, never substitutes another date.
    sunday_slots = await sim.check_availability(
        organization_id=org_id,
        agent_id=agent_id,
        target_date=date(2027, 1, 3),
        tz_name="Asia/Kolkata",
        now=now,
        limit=3,
    )
    assert sunday_slots == []

    # Open-ended availability (target_date=None) starts from upcoming slots today.
    open_slots = await sim.check_availability(
        organization_id=org_id,
        agent_id=agent_id,
        target_date=None,
        tz_name="Asia/Kolkata",
        now=now,
        limit=3,
    )
    assert open_slots
    assert open_slots[0]["date"] == "2026-12-31"

    # Exact slot booking succeeds on the chosen tomorrow slot_id.
    chosen = tomorrow_slots[0]
    booked, err = await sim.book_slot(
        organization_id=org_id,
        agent_id=agent_id,
        slot_id=chosen["slot_id"],
        patient_name="Rohan Verma",
        session_id="sess-1",
        tz_name="Asia/Kolkata",
        now=now,
    )
    assert err is None
    assert booked is not None
    assert booked["slot_id"] == chosen["slot_id"]
    assert booked["date"] == "2027-01-01"


@pytest.mark.asyncio
async def test_executor_availability_diagnostics_and_invalid_date() -> None:
    sim = AppointmentSimulator()
    events: list[tuple[str, dict[str, Any]]] = []
    metrics = SimpleNamespace(
        log_event=lambda name, **kw: events.append((name, kw)),
        record_tool_call=lambda **kw: None,
    )
    uid = uuid.uuid4()
    oid = uuid.uuid4()
    aid = uuid.uuid4()
    executor = ToolExecutor(
        db=None,
        user_id=uid,
        organization_id=oid,
        agent_id=aid,
        enabled_tools={"check_appointment_availability"},
        memory=SessionToolMemory(
            session_id="sess-p3",
            user_id=str(uid),
            organization_id=str(oid),
            agent_id=str(aid),
        ),
        metrics=metrics,
        appointment_simulator=sim,
        timezone_name="Asia/Kolkata",
    )

    res_bad = await executor._handle_check_availability(
        CheckAppointmentAvailabilityInput(date="evening"),
        turn_id=1,
        generation_id=1,
    )
    assert res_bad["status"] == "invalid_date"
    completed_bad = next(kw for name, kw in events if name == "availability_check_completed")
    assert completed_bad["date_argument_kind"] == "invalid"
    assert completed_bad["date_filter_applied"] is False
    assert completed_bad["constraints_satisfied"] is False

    events.clear()
    res_ok = await executor._handle_check_availability(
        CheckAppointmentAvailabilityInput(date="tomorrow"),
        turn_id=2,
        generation_id=2,
    )
    assert res_ok["status"] == "available"
    completed_ok = next(kw for name, kw in events if name == "availability_check_completed")
    assert completed_ok["date_argument_present"] is True
    assert completed_ok["date_argument_kind"] == "relative"
    assert completed_ok["date_filter_applied"] is True
    assert completed_ok["constraints_satisfied"] is True
    assert completed_ok["returned_slot_count"] == len(res_ok["slots"])
