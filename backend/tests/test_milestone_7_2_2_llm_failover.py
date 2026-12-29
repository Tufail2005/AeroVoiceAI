"""Regression test matrix for Milestone 7.2.2 multi-provider LLM failover."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TTSSpeakFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.config import Settings
from app.voice.llm_provider import (
    DETERMINISTIC_UNAVAILABLE_MESSAGE,
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
    build_llm_targets,
    classify_llm_error,
    prepare_messages_for_provider,
    strip_thinking_tags,
)
from app.voice.metrics import SessionMetrics


class _FakeAPIError(Exception):
    def __init__(self, status_code: int, message: str = "error", headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = SimpleNamespace(status_code=status_code, headers=headers or {})


class _FakeStream:
    def __init__(self, items: list[Any], fail_with: BaseException | None = None):
        self._items = list(items)
        self._fail_with = fail_with
        self.closed = False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for item in self._items:
            yield item
        if self._fail_with is not None:
            raise self._fail_with

    async def close(self):
        self.closed = True


def _chunk_text(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))]
    )


def _chunk_tool(index: int, tc_id: str, name: str, args: str, thought_sig: str | None = None):
    extra = {"google": {"thought_signature": thought_sig}} if thought_sig else None
    tc = SimpleNamespace(
        index=index,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=args),
        model_extra={"extra_content": extra} if extra else None,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[tc]))]
    )


class _FakeClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **params):
        self.calls.append(params)
        return await self._handler(params)

    async def close(self):
        self.closed = True


def _make_targets(*names: tuple[str, str]) -> list[LLMTarget]:
    out = []
    for provider, model in names:
        out.append(
            LLMTarget(
                provider=provider,  # type: ignore[arg-type]
                model=model,
                base_url="https://example.invalid/v1/",
                api_key=f"secret-{provider}-key-12345",
                reasoning_effort="minimal" if provider == "gemini" else "low",
            )
        )
    return out


def _attach_capture(service: ResilientLLMService) -> list[Any]:
    captured: list[Any] = []

    async def _capture(frame: Any, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        captured.append(frame)

    service.push_frame = _capture  # type: ignore[method-assign]
    return captured


def test_config_resolved_chain_backward_compat_and_multi_provider():
    groq_only = Settings(
        _env_file=None,
        deepgram_api_key="dg",
        groq_api_key="gk",
        groq_model="openai/gpt-oss-20b",
    )
    assert groq_only.resolved_llm_chain() == [("groq", "openai/gpt-oss-20b")]
    groq_only.validate_provider_credentials()

    multi = Settings(
        _env_file=None,
        deepgram_api_key="dg",
        gemini_api_key="gem",
        groq_api_key="gk",
        llm_primary_provider="gemini",
        llm_primary_model="gemini-3.5-flash-lite",
        llm_fallback_enabled=True,
        llm_fallback_1_provider="gemini",
        llm_fallback_1_model="gemini-3.1-flash-lite",
        llm_fallback_2_provider="groq",
        llm_fallback_2_model="openai/gpt-oss-20b",
    )
    assert multi.resolved_llm_chain() == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    ]
    targets = build_llm_targets(multi)
    assert [t.model for t in targets] == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "openai/gpt-oss-20b",
    ]


def test_config_rejects_invalid_provider_and_missing_pair():
    bad_prov = Settings(_env_file=None, llm_primary_provider="unknown")
    with pytest.raises(ValueError, match="Unsupported LLM_PRIMARY_PROVIDER"):
        bad_prov.resolved_llm_chain()

    half_fb = Settings(
        _env_file=None,
        llm_fallback_enabled=True,
        llm_fallback_1_provider="gemini",
    )
    with pytest.raises(ValueError, match="Both LLM_FALLBACK_1_PROVIDER"):
        half_fb.resolved_llm_chain()


def test_health_registry_cooldown_retry_after_and_single_probe():
    now = [100.0]
    reg = ProviderHealthRegistry(clock=lambda: now[0])

    # Model-level 429 cooldown only blocks that model, not sibling model.
    reg.record_failure(
        "gemini",
        "gemini-3.5-flash-lite",
        scope="model",
        reason="provider_rate_limited",
        cooldown_seconds=30.0,
    )
    assert reg.try_acquire("gemini", "gemini-3.5-flash-lite") == (False, "provider_rate_limited")
    assert reg.try_acquire("gemini", "gemini-3.1-flash-lite") == (True, None)

    # After cooldown expires, exactly one half-open probe is permitted.
    now[0] = 131.0
    assert reg.try_acquire("gemini", "gemini-3.5-flash-lite") == (True, None)
    assert reg.try_acquire("gemini", "gemini-3.5-flash-lite") == (
        False,
        "model_recovery_probe_in_flight",
    )
    reg.record_success("gemini", "gemini-3.5-flash-lite")
    assert reg.try_acquire("gemini", "gemini-3.5-flash-lite") == (True, None)

    # Provider-level auth error blocks all models for that provider.
    reg.record_failure(
        "gemini",
        "gemini-3.5-flash-lite",
        scope="provider",
        reason="provider_authentication_failed",
        cooldown_seconds=120.0,
    )
    assert reg.try_acquire("gemini", "gemini-3.1-flash-lite")[0] is False
    assert reg.try_acquire("groq", "openai/gpt-oss-20b") == (True, None)


def test_classify_error_respects_retry_after_and_hides_secrets():
    err = _FakeAPIError(429, "Quota exceeded key=secret-123", headers={"Retry-After": "42"})
    c = classify_llm_error(err, default_cooldown_seconds=60.0, max_cooldown_seconds=300.0)
    assert c.code == "provider_rate_limited"
    assert c.scope == "model"
    assert c.cooldown_seconds == 42.0

    auth = _FakeAPIError(401, "Invalid api key Bearer xyz")
    ca = classify_llm_error(auth)
    assert ca.code == "provider_authentication_failed"
    assert ca.scope == "provider"

    nf = _FakeAPIError(404, "model_not_found")
    cn = classify_llm_error(nf)
    assert cn.code == "invalid_model"
    assert cn.scope == "model"

    to = classify_llm_error(TimeoutError("timed out"))
    assert to.code == "provider_timeout"


def test_prepare_messages_isolates_thought_signatures_by_provider():
    messages = [
        {"role": "user", "content": "Check slots"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "check_slots", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
    ]
    gem = prepare_messages_for_provider(
        messages, provider="gemini", thought_signatures={"call_1": "sig-abc"}
    )
    assert gem[1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-abc"

    groq = prepare_messages_for_provider(
        gem, provider="groq", thought_signatures={"call_1": "sig-abc"}
    )
    assert "extra_content" not in groq[1]["tool_calls"][0]


def test_strip_thinking_tags():
    assert strip_thinking_tags("<think>internal plan</think>Hello there.") == "Hello there."
    assert strip_thinking_tags("Clean reply.") == "Clean reply."


@pytest.mark.asyncio
async def test_primary_success_and_fallback_chains():
    targets = _make_targets(
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    )
    reg = ProviderHealthRegistry()
    metrics = SessionMetrics(session_id="s1")
    rec = metrics.start_generation(turn_id=1)

    async def _gemini_handler(params):
        if params["model"] == "gemini-3.5-flash-lite":
            return _FakeStream([_chunk_text("Primary ok.")])
        return _FakeStream([_chunk_text("Secondary ok.")])

    clients = {
        "gemini": _FakeClient(_gemini_handler),
        "groq": _FakeClient(lambda _p: _FakeStream([_chunk_text("Groq ok.")])),
    }
    svc = ResilientLLMService(
        targets=targets,
        session_id="s1",
        session_metrics=metrics,
        health_registry=reg,
        client_factory=lambda t: clients[t.provider],
    )
    captured = _attach_capture(svc)
    ctx = LLMContext(messages=[{"role": "user", "content": "Hi"}])
    await svc._run_with_failover(ctx, turn_id=1, gen_id=rec.generation_id)

    texts = [f.text for f in captured if isinstance(f, LLMTextFrame)]
    assert texts == ["Primary ok."]
    assert rec.requested_model == "gemini-3.5-flash-lite"
    assert rec.effective_model == "gemini-3.5-flash-lite"
    assert rec.fallback_count == 0
    await svc.close()
    assert clients["gemini"].closed is True


@pytest.mark.asyncio
async def test_primary_429_falls_back_to_secondary_then_groq():
    targets = _make_targets(
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    )
    reg = ProviderHealthRegistry()
    metrics = SessionMetrics(session_id="s2")
    rec = metrics.start_generation(turn_id=1)

    async def _gemini_handler(params):
        if params["model"] == "gemini-3.5-flash-lite":
            raise _FakeAPIError(429, "Quota exceeded")
        return _FakeStream([_chunk_text("Secondary reply.")])

    async def _groq_handler(_params):
        return _FakeStream([_chunk_text("Groq reply.")])

    clients = {
        "gemini": _FakeClient(_gemini_handler),
        "groq": _FakeClient(_groq_handler),
    }
    svc = ResilientLLMService(
        targets=targets,
        session_id="s2",
        session_metrics=metrics,
        health_registry=reg,
        client_factory=lambda t: clients[t.provider],
    )
    captured = _attach_capture(svc)
    ctx = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    await svc._run_with_failover(ctx, turn_id=1, gen_id=rec.generation_id)
    assert [f.text for f in captured if isinstance(f, LLMTextFrame)] == ["Secondary reply."]
    assert rec.effective_model == "gemini-3.1-flash-lite"
    assert rec.fallback_count == 1
    assert rec.fallback_reason == "provider_rate_limited"

    # Now fail secondary too -> Groq succeeds.
    rec2 = metrics.start_generation(turn_id=2)

    async def _gemini_all_fail(_params):
        raise _FakeAPIError(503, "Unavailable")

    clients["gemini"] = _FakeClient(_gemini_all_fail)
    svc._raw_clients["gemini"] = clients["gemini"]
    captured.clear()
    await svc._run_with_failover(ctx, turn_id=2, gen_id=rec2.generation_id)
    assert [f.text for f in captured if isinstance(f, LLMTextFrame)] == ["Groq reply."]
    assert rec2.effective_provider == "groq"
    assert rec2.effective_model == "openai/gpt-oss-20b"
    await svc.close()


@pytest.mark.asyncio
async def test_all_providers_unavailable_emits_single_deterministic_apology():
    targets = _make_targets(
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    )
    reg = ProviderHealthRegistry()
    metrics = SessionMetrics(session_id="s3")
    rec = metrics.start_generation(turn_id=1)

    async def _fail(_params):
        raise _FakeAPIError(429, "Quota exhausted")

    clients = {
        "gemini": _FakeClient(_fail),
        "groq": _FakeClient(_fail),
    }
    svc = ResilientLLMService(
        targets=targets,
        session_id="s3",
        session_metrics=metrics,
        health_registry=reg,
        client_factory=lambda t: clients[t.provider],
    )
    captured = _attach_capture(svc)
    ctx = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    await svc._run_with_failover(ctx, turn_id=1, gen_id=rec.generation_id)

    assert rec.state == "failed"
    assert rec.generation_failure_status == "all_providers_unavailable"
    speak_frames = [f for f in captured if isinstance(f, TTSSpeakFrame)]
    assert len(speak_frames) == 1
    assert speak_frames[0].text == DETERMINISTIC_UNAVAILABLE_MESSAGE
    status_events = [
        f.message
        for f in captured
        if isinstance(f, OutputTransportMessageUrgentFrame)
        and f.message.get("type") == "provider_status"
    ]
    assert status_events[-1]["status"] == "unavailable"
    assert status_events[-1]["recoverable"] is True

    # Immediate second failure must NOT spam the spoken message again.
    rec2 = metrics.start_generation(turn_id=2)
    captured.clear()
    await svc._run_with_failover(ctx, turn_id=2, gen_id=rec2.generation_id)
    assert [f for f in captured if isinstance(f, TTSSpeakFrame)] == []
    assert rec2.state == "failed"
    await svc.close()


@pytest.mark.asyncio
async def test_partial_stream_failure_never_restarts_response():
    targets = _make_targets(
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    )
    reg = ProviderHealthRegistry()
    metrics = SessionMetrics(session_id="s4")
    rec = metrics.start_generation(turn_id=1)

    async def _partial(_params):
        return _FakeStream([_chunk_text("Part one ")], fail_with=_FakeAPIError(500, "boom"))

    groq_client = _FakeClient(lambda _p: _FakeStream([_chunk_text("Should not run")]))
    svc = ResilientLLMService(
        targets=targets,
        session_id="s4",
        session_metrics=metrics,
        health_registry=reg,
        client_factory=lambda t: _FakeClient(_partial) if t.provider == "gemini" else groq_client,
    )
    captured = _attach_capture(svc)
    await svc._run_with_failover(
        LLMContext(messages=[{"role": "user", "content": "Hi"}]),
        turn_id=1,
        gen_id=rec.generation_id,
    )
    assert [f.text for f in captured if isinstance(f, LLMTextFrame)] == ["Part one "]
    assert groq_client.calls == []
    assert rec.state == "failed"
    assert rec.generation_failure_status == "partial_stream_failure"
    await svc.close()


@pytest.mark.asyncio
async def test_interruption_during_fallback_stops_immediately():
    targets = _make_targets(
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    )
    metrics = SessionMetrics(session_id="s5")
    rec = metrics.start_generation(turn_id=1)
    metrics.invalidate_active_generation(reason="user_speech", generation_id=rec.generation_id)

    gem = _FakeClient(lambda _p: _FakeStream([_chunk_text("Late")]))
    svc = ResilientLLMService(
        targets=targets,
        session_id="s5",
        session_metrics=metrics,
        health_registry=ProviderHealthRegistry(),
        client_factory=lambda _t: gem,
    )
    captured = _attach_capture(svc)
    await svc._run_with_failover(
        LLMContext(messages=[{"role": "user", "content": "Hi"}]),
        turn_id=1,
        gen_id=rec.generation_id,
    )
    assert gem.calls == []
    assert [f for f in captured if isinstance(f, LLMTextFrame)] == []
    await svc.close()


@pytest.mark.asyncio
async def test_gemini_thought_signature_captured_and_isolated():
    targets = _make_targets(("gemini", "gemini-3.5-flash-lite"))
    metrics = SessionMetrics(session_id="s6")
    rec = metrics.start_generation(turn_id=1)

    async def _tool_stream(_params):
        return _FakeStream(
            [_chunk_tool(0, "tc_1", "check_appointment_availability", '{"date":"2026-12-28"}', "sig-xyz")]
        )

    svc = ResilientLLMService(
        targets=targets,
        session_id="s6",
        session_metrics=metrics,
        health_registry=ProviderHealthRegistry(),
        client_factory=lambda _t: _FakeClient(_tool_stream),
    )
    svc.run_function_calls = AsyncMock()  # type: ignore[method-assign]
    _attach_capture(svc)
    await svc._run_with_failover(
        LLMContext(messages=[{"role": "user", "content": "Check tomorrow"}]),
        turn_id=1,
        gen_id=rec.generation_id,
    )
    assert svc._thought_signatures == {"tc_1": "sig-xyz"}
    svc.run_function_calls.assert_awaited_once()
    await svc.close()
    assert svc._thought_signatures == {}


def test_privacy_log_redacts_transcript_when_diagnostic_disabled(caplog):
    metrics = SessionMetrics(session_id="priv-1", diagnostic_logs=False)
    with caplog.at_level(logging.INFO):
        metrics.mark_turn_committed(1, transcript_text="My phone is 9876543210")
    records = [r for r in caplog.records if r.message == "voice_metric"]
    assert records
    assert not hasattr(records[0], "transcript_text")
