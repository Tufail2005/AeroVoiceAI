"""Focused tests for per-turn provider affinity, cross-provider tool-result
preservation, safe HTTP 400 classification, and stale source generation cleanup.

Covers session acf4e9436feb46c3a5ac14134ef34d0a defects without live providers.
"""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest
from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.voice.llm_provider import (
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
    extract_safe_provider_error_details,
    sanitize_messages_for_provider,
)
from app.voice.metrics import SessionMetrics


class _FakeChunk:
    def __init__(
        self,
        content: str | None = None,
        tool_calls: list[Any] | None = None,
    ) -> None:
        self.choices = [
            SimpleNamespace(
                delta=SimpleNamespace(content=content, tool_calls=tool_calls)
            )
        ]


class _FakeStream:
    def __init__(self, chunks: list[_FakeChunk], delay_before_first: float = 0.0) -> None:
        self._chunks = list(chunks)
        self._delay = delay_before_first
        self._idx = 0

    def __aiter__(self) -> _FakeStream:
        return self

    async def __anext__(self) -> _FakeChunk:
        if self._idx == 0 and self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._idx >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._idx]
        self._idx += 1
        return chunk

    async def close(self) -> None:
        return None


class _FakeClient:
    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **params: Any) -> Any:
        self.calls.append(copy.deepcopy(params))
        return await self._handler(params)


class _ManualClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _CollectingLLM(ResilientLLMService):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.emitted_texts: list[str] = []
        self.function_call_batches: list[list[Any]] = []
        self.tool_execution_count = 0

    async def push_frame(self, frame: Any, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, LLMTextFrame):
            self.emitted_texts.append(frame.text)

    async def run_function_calls(self, function_calls: list[Any]) -> None:
        self.tool_execution_count += len(function_calls)
        self.function_call_batches.append(list(function_calls))


def _targets() -> list[LLMTarget]:
    return [
        LLMTarget(
            provider="gemini",
            model="gemini-3.5-flash-lite",
            base_url="https://example.invalid/gemini",
            api_key="test-gemini-key",
            reasoning_effort="minimal",
        ),
        LLMTarget(
            provider="cloudflare",
            model="@cf/daily-co/phonellm-mini-alpha-2",
            base_url="https://example.invalid/cf",
            api_key="test-cf-key",
            reasoning_effort=None,
        ),
        LLMTarget(
            provider="groq",
            model="openai/gpt-oss-20b",
            base_url="https://example.invalid/groq",
            api_key="test-groq-key",
            reasoning_effort="low",
        ),
    ]


def _make_tool_call_chunk(
    *,
    call_id: str,
    name: str = "search_knowledge",
    arguments: str = '{"query":"parking"}',
    thought_signature: str | None = None,
) -> _FakeChunk:
    tc = SimpleNamespace(
        index=0,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
        extra_content=(
            {"google": {"thought_signature": thought_signature}}
            if thought_signature
            else None
        ),
        model_extra=None,
    )
    return _FakeChunk(tool_calls=[tc])


def _user_frame(context: LLMContext, *, turn_id: int, generation_id: int) -> LLMContextFrame:
    frame = LLMContextFrame(context)
    frame.metadata = {"turn_id": turn_id, "generation_id": generation_id}
    return frame


def _continuation_frame(context: LLMContext) -> LLMContextFrame:
    # Matches Pipecat's run_function_calls continuation frame (no turn/gen metadata).
    return LLMContextFrame(context)


def _append_tool_exchange(
    context: LLMContext,
    *,
    call_id: str,
    name: str = "search_knowledge",
    arguments: str = '{"query":"parking"}',
    result: dict[str, Any],
    assistant_content: str = "",
) -> None:
    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }
    if assistant_content:
        assistant_msg["content"] = assistant_content
    context.add_message(assistant_msg)
    context.add_message(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(result),
        }
    )


class _RecordingMetrics(SessionMetrics):
    def __init__(self, session_id: str) -> None:
        super().__init__(session_id=session_id)
        self.captured: list[dict[str, Any]] = []

    def log_event(self, event: str, **kwargs: Any) -> None:
        self.captured.append({"event": event, **kwargs})
        super().log_event(event, **kwargs)


def _make_metrics(session_id: str) -> tuple[SessionMetrics, list[dict[str, Any]]]:
    metrics = _RecordingMetrics(session_id=session_id)
    return metrics, metrics.captured


def _events(captured: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [e for e in captured if e.get("event") == name]


@pytest.mark.asyncio
async def test_gemini_tool_call_continues_on_gemini_with_thought_signature() -> None:
    metrics, captured = _make_metrics("sess-gem-affinity")
    rec = metrics.start_generation()
    clients: dict[str, _FakeClient] = {}

    async def gem_handler(params: dict[str, Any]) -> _FakeStream:
        if len(clients["gemini"].calls) == 1:
            return _FakeStream(
                [
                    _make_tool_call_chunk(
                        call_id="gem_tc_1",
                        thought_signature="sig-gem-abc",
                    )
                ]
            )
        return _FakeStream([_FakeChunk(content="Parking is free behind the clinic.")])

    async def unused_handler(params: dict[str, Any]) -> _FakeStream:
        raise AssertionError("Fallback provider should not be called")

    def factory(target: LLMTarget) -> _FakeClient:
        handler = gem_handler if target.provider == "gemini" else unused_handler
        clients[target.provider] = _FakeClient(handler)
        return clients[target.provider]

    llm = _CollectingLLM(
        targets=_targets(),
        session_id=metrics.session_id,
        session_metrics=metrics,
        health_registry=ProviderHealthRegistry(),
        client_factory=factory,
    )
    ctx = LLMContext(messages=[{"role": "user", "content": "Is parking available?"}])

    await llm.process_frame(_user_frame(ctx, turn_id=rec.turn_id, generation_id=rec.generation_id), FrameDirection.DOWNSTREAM)
    assert llm.tool_execution_count == 1

    _append_tool_exchange(
        ctx,
        call_id="gem_tc_1",
        result={"status": "ok", "evidence": "Free patient parking behind Building A."},
    )
    await llm.process_frame(_continuation_frame(ctx), FrameDirection.DOWNSTREAM)

    assert len(clients["gemini"].calls) == 2
    cont_msgs = clients["gemini"].calls[1]["messages"]
    assert cont_msgs[-1]["role"] == "tool"
    assert cont_msgs[-1]["tool_call_id"] == "gem_tc_1"
    tc = cont_msgs[-2]["tool_calls"][0]
    assert tc["id"] == "gem_tc_1"
    assert tc["extra_content"]["google"]["thought_signature"] == "sig-gem-abc"

    sel_events = _events(captured, "tool_continuation_provider_selected")
    assert sel_events
    ev = sel_events[-1]
    assert ev["originating_provider"] == "gemini"
    assert ev["continuation_provider"] == "gemini"
    assert ev["provider_affinity_preserved"] is True
    assert ev["provider_switch_reason"] is None
    assert ev["tool_result_preserved"] is True
    assert ev["tool_execution_count"] == 1
    assert llm.emitted_texts == ["Parking is free behind the clinic."]


@pytest.mark.asyncio
async def test_cloudflare_affinity_survives_gemini_cooldown_recovery_and_new_turn_returns_to_gemini() -> None:
    clock = _ManualClock()
    health = ProviderHealthRegistry(clock=clock)
    metrics, captured = _make_metrics("sess-cf-affinity")
    rec1 = metrics.start_generation()
    clients: dict[str, _FakeClient] = {}

    async def gem_handler(params: dict[str, Any]) -> _FakeStream:
        # Turn 1 initial call times out; Turn 2 should recover back to Gemini.
        if len(clients["gemini"].calls) == 1:
            raise TimeoutError("gemini first-token timeout")
        return _FakeStream([_FakeChunk(content="Hello again from Gemini.")])

    async def cf_handler(params: dict[str, Any]) -> _FakeStream:
        if len(clients["cloudflare"].calls) == 1:
            return _FakeStream([_make_tool_call_chunk(call_id="cf_tc_10")])
        return _FakeStream([_FakeChunk(content="The clinic offers dental cleaning.")])

    async def groq_handler(params: dict[str, Any]) -> _FakeStream:
        raise AssertionError("Groq should not be called")

    def factory(target: LLMTarget) -> _FakeClient:
        handler = {
            "gemini": gem_handler,
            "cloudflare": cf_handler,
            "groq": groq_handler,
        }[target.provider]
        clients[target.provider] = _FakeClient(handler)
        return clients[target.provider]

    llm = _CollectingLLM(
        targets=_targets(),
        session_id=metrics.session_id,
        session_metrics=metrics,
        health_registry=health,
        client_factory=factory,
    )
    ctx = LLMContext(messages=[{"role": "user", "content": "What services do you offer?"}])

    # Turn 1: Gemini times out (15s cooldown), Cloudflare emits search_knowledge.
    await llm.process_frame(_user_frame(ctx, turn_id=rec1.turn_id, generation_id=rec1.generation_id), FrameDirection.DOWNSTREAM)
    assert len(clients["gemini"].calls) == 1
    assert len(clients["cloudflare"].calls) == 1
    assert health.is_cooling_down("gemini", "gemini-3.5-flash-lite")

    # Simulate Gemini cooldown expiring during knowledge retrieval.
    clock.advance(20.0)
    assert not health.is_cooling_down("gemini", "gemini-3.5-flash-lite")

    _append_tool_exchange(
        ctx,
        call_id="cf_tc_10",
        result={"evidence_status": "sufficient", "retrieved_chunk_count": 5, "summary": "Dental cleaning available."},
    )
    # Continuation MUST stay on Cloudflare, NOT switch back to Gemini.
    await llm.process_frame(_continuation_frame(ctx), FrameDirection.DOWNSTREAM)
    assert len(clients["gemini"].calls) == 1
    assert len(clients["cloudflare"].calls) == 2

    ev = _events(captured, "tool_continuation_provider_selected")[-1]
    assert ev["originating_provider"] == "cloudflare"
    assert ev["continuation_provider"] == "cloudflare"
    assert ev["provider_affinity_preserved"] is True
    assert ev["provider_switch_reason"] is None
    assert ev["tool_result_preserved"] is True
    assert ev["tool_execution_count"] == 1

    # Turn 2: New independent user turn is free to return to Gemini.
    rec2 = metrics.start_generation()
    ctx.add_message({"role": "assistant", "content": "The clinic offers dental cleaning."})
    ctx.add_message({"role": "user", "content": "Thanks, what about tomorrow?"})
    await llm.process_frame(_user_frame(ctx, turn_id=rec2.turn_id, generation_id=rec2.generation_id), FrameDirection.DOWNSTREAM)
    assert len(clients["gemini"].calls) == 2
    assert llm.emitted_texts[-1] == "Hello again from Gemini."


@pytest.mark.asyncio
async def test_groq_originated_tool_call_remains_on_groq() -> None:
    health = ProviderHealthRegistry()
    # Gemini and Cloudflare start in cooldown so Groq originates the tool call.
    health.record_failure("gemini", "gemini-3.5-flash-lite", scope="model", reason="provider_timeout", cooldown_seconds=1.0)
    health.record_failure("cloudflare", "@cf/daily-co/phonellm-mini-alpha-2", scope="model", reason="provider_timeout", cooldown_seconds=1.0)
    # Even if Gemini and Cloudflare recover later, Groq must finish its tool turn.
    clock = _ManualClock()
    health._clock = clock

    metrics, captured = _make_metrics("sess-groq-affinity")
    rec = metrics.start_generation()
    clients: dict[str, _FakeClient] = {}

    async def groq_handler(params: dict[str, Any]) -> _FakeStream:
        if len(clients["groq"].calls) == 1:
            return _FakeStream([_make_tool_call_chunk(call_id="groq_tc_1")])
        return _FakeStream([_FakeChunk(content="We open at 9 AM.")])

    async def unused_handler(params: dict[str, Any]) -> _FakeStream:
        raise AssertionError("Should stay on Groq during active tool turn")

    def factory(target: LLMTarget) -> _FakeClient:
        handler = groq_handler if target.provider == "groq" else unused_handler
        clients[target.provider] = _FakeClient(handler)
        return clients[target.provider]

    llm = _CollectingLLM(
        targets=_targets(),
        session_id=metrics.session_id,
        session_metrics=metrics,
        health_registry=health,
        client_factory=factory,
    )
    # Re-record cooldowns under manual clock.
    health.record_failure("gemini", "gemini-3.5-flash-lite", scope="model", reason="provider_timeout", cooldown_seconds=5.0)
    health.record_failure("cloudflare", "@cf/daily-co/phonellm-mini-alpha-2", scope="model", reason="provider_timeout", cooldown_seconds=5.0)

    ctx = LLMContext(messages=[{"role": "user", "content": "When do you open?"}])
    await llm.process_frame(_user_frame(ctx, turn_id=rec.turn_id, generation_id=rec.generation_id), FrameDirection.DOWNSTREAM)
    assert len(clients["groq"].calls) == 1

    # Both higher-priority providers recover during tool execution.
    clock.advance(10.0)
    _append_tool_exchange(ctx, call_id="groq_tc_1", result={"hours": "9 AM to 6 PM"})
    await llm.process_frame(_continuation_frame(ctx), FrameDirection.DOWNSTREAM)

    assert len(clients["groq"].calls) == 2
    assert "gemini" not in clients
    assert "cloudflare" not in clients
    ev = _events(captured, "tool_continuation_provider_selected")[-1]
    assert ev["originating_provider"] == "groq"
    assert ev["continuation_provider"] == "groq"
    assert ev["provider_affinity_preserved"] is True


@pytest.mark.asyncio
async def test_originating_provider_continuation_failure_falls_back_safely_without_reexecuting_tool() -> None:
    metrics, captured = _make_metrics("sess-cf-fallback")
    rec = metrics.start_generation()
    clients: dict[str, _FakeClient] = {}
    long_evidence = "Verified clinic policy: " + ("Root canal consultation includes X-ray. " * 25)
    assert len(long_evidence) > 600

    async def gem_handler(params: dict[str, Any]) -> _FakeStream:
        if len(clients["gemini"].calls) == 1:
            raise TimeoutError("initial gemini timeout")
        # Second Gemini call is the cross-provider continuation fallback.
        return _FakeStream([_FakeChunk(content="Root canal consultation includes X-ray.")])

    async def cf_handler(params: dict[str, Any]) -> _FakeStream:
        if len(clients["cloudflare"].calls) == 1:
            return _FakeStream([_make_tool_call_chunk(call_id="cf_tc_fail")])
        raise RuntimeError("cloudflare 500 during continuation")

    def factory(target: LLMTarget) -> _FakeClient:
        handler = gem_handler if target.provider == "gemini" else cf_handler
        clients[target.provider] = _FakeClient(handler)
        return clients[target.provider]

    llm = _CollectingLLM(
        targets=_targets(),
        session_id=metrics.session_id,
        session_metrics=metrics,
        health_registry=ProviderHealthRegistry(),
        client_factory=factory,
    )
    ctx = LLMContext(messages=[{"role": "user", "content": "What is included in a root canal consult?"}])
    await llm.process_frame(_user_frame(ctx, turn_id=rec.turn_id, generation_id=rec.generation_id), FrameDirection.DOWNSTREAM)
    assert llm.tool_execution_count == 1

    # Re-enable Gemini so it can serve as fallback when Cloudflare genuinely fails.
    llm._health.record_success("gemini", "gemini-3.5-flash-lite")

    original_msgs_snapshot = copy.deepcopy(ctx.get_messages())
    _append_tool_exchange(
        ctx,
        call_id="cf_tc_fail",
        result={"evidence_status": "sufficient", "content": long_evidence},
    )
    canonical_after_tool = copy.deepcopy(ctx.get_messages())

    await llm.process_frame(_continuation_frame(ctx), FrameDirection.DOWNSTREAM)

    # Tool must NEVER be executed a second time.
    assert llm.tool_execution_count == 1
    assert len(clients["cloudflare"].calls) == 2
    assert len(clients["gemini"].calls) == 2

    # Gemini fallback request must NOT end in role='assistant' and must preserve full evidence.
    gem_cont_msgs = clients["gemini"].calls[1]["messages"]
    assert gem_cont_msgs[-1]["role"] == "user"
    assert long_evidence in gem_cont_msgs[-1]["content"]
    # Canonical history must remain completely unmutated.
    assert ctx.get_messages() == canonical_after_tool
    assert len(canonical_after_tool) == len(original_msgs_snapshot) + 2

    sel_events = _events(captured, "tool_continuation_provider_selected")
    assert len(sel_events) == 2
    assert sel_events[0]["continuation_provider"] == "cloudflare"
    assert sel_events[0]["provider_affinity_preserved"] is True
    assert sel_events[1]["continuation_provider"] == "gemini"
    assert sel_events[1]["provider_affinity_preserved"] is False
    assert sel_events[1]["provider_switch_reason"] == "provider_error"
    assert sel_events[1]["tool_result_preserved"] is True
    assert sel_events[1]["tool_execution_count"] == 1
    assert llm.emitted_texts == ["Root canal consultation includes X-ray."]


def test_sanitize_preserves_trailing_unsigned_evidence_for_gemini_without_mutating_history() -> None:
    long_evidence = "Verified FAQ: " + ("Evening appointments are open until 8 PM. " * 20)
    messages = [
        {"role": "system", "content": "You are a helpful clinic assistant."},
        {"role": "user", "content": "Do you have evening appointments?"},
        {
            "role": "assistant",
            "content": "Let me check our hours for you.",
            "tool_calls": [
                {
                    "id": "cf_call_99",
                    "type": "function",
                    "function": {"name": "search_knowledge", "arguments": '{"query":"evening"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "cf_call_99",
            "content": json.dumps({"evidence_status": "sufficient", "text": long_evidence}),
        },
    ]
    before = copy.deepcopy(messages)
    sanitized, stats = sanitize_messages_for_provider(
        messages,
        provider="gemini",
        thought_signatures={},
    )

    assert messages == before
    assert stats["unsigned_tc_converted"] == 1
    assert stats["trailing_tool_result_preserved"] is True
    assert [m["role"] for m in sanitized] == ["system", "user", "assistant", "user"]
    assert sanitized[-2]["content"] == "Let me check our hours for you."
    assert long_evidence in sanitized[-1]["content"]
    assert "system" not in sanitized[-1]["role"]


def test_extract_safe_provider_error_details_handles_gemini_list_body_and_turn_order() -> None:
    class _ListBodyBadRequest(Exception):
        def __init__(self) -> None:
            super().__init__("Bad request")
            self.status_code = 400
            self.body = [
                {
                    "error": {
                        "code": 400,
                        "message": "Requests must end with a user turn or function response.",
                        "status": "INVALID_ARGUMENT",
                    }
                }
            ]
            self.response = SimpleNamespace(status_code=400, headers={"x-goog-request-id": "req-123"})

    details = extract_safe_provider_error_details(_ListBodyBadRequest())
    assert details["status_code"] == 400
    assert details["validation_category"] == "turn_order_invalid"
    assert details["provider_error_code"] == "INVALID_ARGUMENT"
    assert details["request_id"] == "req-123"
    assert "Requests must end" not in str(details)


def test_ack_completion_and_completed_continuation_leave_no_stale_source_generation() -> None:
    # Turn 11 pattern: gen 17 (tool caller) -> gen 18 (retrieval ack) -> gen 19 (continuation).
    metrics = SessionMetrics(session_id="sess-stale-gen")
    src = metrics.start_generation()  # gen 1
    ack = metrics.start_retrieval_ack_generation(
        turn_id=src.turn_id,
        source_generation_id=src.generation_id,
    )  # gen 2
    ack.audio_bytes_sent = 3200
    metrics.complete_generation(ack.generation_id)
    assert ack.state == "completed"
    assert ack.audio_bytes_sent == 3200

    cont = metrics.start_tool_response_generation(
        turn_id=src.turn_id,
        source_generation_id=src.generation_id,
        strategy="llm_continuation",
    )  # gen 3

    # Originating tool-calling generation must be terminal/superseded immediately.
    assert src.state == "completed"
    assert src.superseded_by_generation_id == cont.generation_id
    assert src.audio_completion_status == "superseded"
    assert metrics.is_generation_terminal_or_stale(src.generation_id) is True
    # Delivered ack audio must never be invalidated.
    assert ack.state == "completed"
    assert ack.audio_bytes_sent == 3200

    # Once continuation completes, NO generation remains interruptible.
    metrics.complete_generation(cont.generation_id)
    assert metrics.interruptible_generation is None


def test_failed_continuation_and_error_announcement_leave_no_stale_source_generation() -> None:
    # Turn 10 pattern: src -> ack -> cont (fails) -> error announcement (completes).
    metrics = SessionMetrics(session_id="sess-stale-gen-fail")
    src = metrics.start_generation()
    ack = metrics.start_retrieval_ack_generation(
        turn_id=src.turn_id,
        source_generation_id=src.generation_id,
    )
    metrics.complete_generation(ack.generation_id)

    cont = metrics.start_tool_response_generation(
        turn_id=src.turn_id,
        source_generation_id=src.generation_id,
        strategy="llm_continuation",
    )
    metrics.mark_generation_failed(cont.generation_id, error_code="provider_bad_request")
    err_ann = metrics.start_error_announcement_generation(
        turn_id=src.turn_id,
        source_generation_id=cont.generation_id,
    )
    metrics.complete_generation(err_ann.generation_id)

    assert src.state == "completed"
    assert src.superseded_by_generation_id == cont.generation_id
    assert metrics.interruptible_generation is None


@pytest.mark.asyncio
async def test_user_interruption_clears_provider_affinity() -> None:
    health = ProviderHealthRegistry()
    health.record_failure("gemini", "gemini-3.5-flash-lite", scope="model", reason="provider_timeout", cooldown_seconds=30.0)
    metrics = SessionMetrics(session_id="sess-interrupt-affinity")
    rec = metrics.start_generation()
    clients: dict[str, _FakeClient] = {}

    async def cf_handler(params: dict[str, Any]) -> _FakeStream:
        return _FakeStream([_make_tool_call_chunk(call_id="cf_int_1")])

    async def gem_handler(params: dict[str, Any]) -> _FakeStream:
        return _FakeStream([_FakeChunk(content="Fresh Gemini turn.")])

    def factory(target: LLMTarget) -> _FakeClient:
        handler = cf_handler if target.provider == "cloudflare" else gem_handler
        clients[target.provider] = _FakeClient(handler)
        return clients[target.provider]

    llm = _CollectingLLM(
        targets=_targets(),
        session_id=metrics.session_id,
        session_metrics=metrics,
        health_registry=health,
        client_factory=factory,
    )
    ctx = LLMContext(messages=[{"role": "user", "content": "Check policy"}])
    await llm.process_frame(_user_frame(ctx, turn_id=rec.turn_id, generation_id=rec.generation_id), FrameDirection.DOWNSTREAM)
    assert rec.turn_id in llm._turn_tool_affinity

    # User interrupts the active generation.
    metrics.invalidate_active_generation(reason="user_speech", generation_id=rec.generation_id)
    # Gemini recovers and a stale continuation frame arrives.
    health.record_success("gemini", "gemini-3.5-flash-lite")
    await llm.process_frame(_continuation_frame(ctx), FrameDirection.DOWNSTREAM)

    assert rec.turn_id not in llm._turn_tool_affinity
