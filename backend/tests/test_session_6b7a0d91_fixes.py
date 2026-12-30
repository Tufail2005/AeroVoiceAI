"""Focused regression tests for Gemini 400 history compatibility, failover,
tool-continuation generation ownership, interrupted approval recovery, and
concise cancellation summaries (session 6b7a0d91f8654273969539d05e4a51db).
"""

from __future__ import annotations

import asyncio
import copy
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import SessionToolMemory
from app.tools.execution import ToolExecutor
from app.tools.spoken import format_cancellation_approval_prompt
from app.voice.llm_provider import (
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
    classify_llm_error,
    extract_safe_provider_error_details,
    sanitize_messages_for_provider,
)
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import _PreLLMEventProcessor, trim_conversation_context


class _FakeBadRequest(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.response = SimpleNamespace(status_code=status_code, headers=headers or {})


class _FakeChunk:
    def __init__(self, content: str | None = None, tool_calls: list[Any] | None = None) -> None:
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
    ]


def _make_metrics(session_id: str = "sess-test") -> SessionMetrics:
    return SessionMetrics(session_id=session_id)


def _tc_msg(call_id: str, name: str = "check_appointment_availability", args: str = "{}") -> dict[str, Any]:
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        ],
    }


def _tool_msg(call_id: str, content: str = '{"status": "available"}') -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def test_1_valid_gemini_history_preserves_signature_and_canonical_copy() -> None:
    canonical = [
        {"role": "system", "content": "You are a helpful clinic assistant."},
        {"role": "user", "content": "Check tomorrow morning."},
        _tc_msg("call_g1"),
        _tool_msg("call_g1", '{"slots": []}'),
        {"role": "user", "content": "Any afternoon slots?"},
    ]
    snapshot = copy.deepcopy(canonical)
    out, diag = sanitize_messages_for_provider(
        canonical,
        provider="gemini",
        thought_signatures={"call_g1": "sig_native_1"},
        target_model="gemini-3.5-flash-lite",
        thought_signature_models={"call_g1": "gemini-3.5-flash-lite"},
    )
    assert canonical == snapshot
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "user"]
    assert out[2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig_native_1"
    assert diag["unsigned_tc_converted"] == 0
    assert diag["leading_tc_converted"] == 0


def test_2_trim_conversation_context_starts_on_user_not_assistant_tool_call() -> None:
    ctx = LLMContext(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            _tc_msg("c1"),
            _tool_msg("c1"),
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]
    )
    trim_conversation_context(ctx, max_history_messages=4)
    roles = [m["role"] for m in ctx.get_messages()]
    assert roles[0] == "system"
    assert roles[1] == "user"
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user", "assistant"]


def test_3_and_4_cross_provider_transition_and_signature_isolation() -> None:
    canonical = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Check slots"},
        _tc_msg("g_call"),
        _tool_msg("g_call", '{"slot_id": "s1"}'),
        {"role": "assistant", "content": "Slot s1 is open."},
        {"role": "user", "content": "Book it for Mustak"},
        _tc_msg("cf_call", "book_appointment", '{"slot_id": "s1"}'),
        _tool_msg("cf_call", '{"status": "confirmation_required"}'),
        {"role": "assistant", "content": "Shall I book for Mustak?"},
        {"role": "user", "content": "Yes"},
    ]
    cf_out, _ = sanitize_messages_for_provider(
        canonical,
        provider="cloudflare",
        thought_signatures={"g_call": "sig_g"},
        thought_signature_models={"g_call": "gemini-3.5-flash-lite"},
    )
    assert "extra_content" not in cf_out[2]["tool_calls"][0]

    gem_out, gem_diag = sanitize_messages_for_provider(
        canonical,
        provider="gemini",
        thought_signatures={"g_call": "sig_g"},
        target_model="gemini-3.5-flash-lite",
        thought_signature_models={"g_call": "gemini-3.5-flash-lite"},
    )
    assert gem_diag["unsigned_tc_converted"] == 1
    assert gem_out[2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig_g"
    # Verify no consecutive assistant messages or assistant(text) -> assistant(tool_calls) remain.
    for prev, cur in zip(gem_out, gem_out[1:]):
        if prev["role"] == "assistant" and cur["role"] == "assistant":
            raise AssertionError(f"Consecutive assistant messages leaked: {prev} -> {cur}")

    # Cross-model Gemini signature must be flattened instead of reused.
    gem_31_out, gem_31_diag = sanitize_messages_for_provider(
        canonical,
        provider="gemini",
        thought_signatures={"g_call": "sig_g"},
        target_model="gemini-3.1-flash-lite",
        thought_signature_models={"g_call": "gemini-3.5-flash-lite"},
    )
    assert gem_31_diag["unsigned_tc_converted"] == 2
    assert all(not m.get("tool_calls") for m in gem_31_out)


def test_5_and_6_gemini_merges_consecutive_user_and_assistant_tool_call_turns() -> None:
    history = [
        {"role": "system", "content": "sys"},
        _tc_msg("lead_tc"),
        _tool_msg("lead_tc", '{"slot_id": "s0"}'),
        {"role": "user", "content": "Check Mustak"},
        {"role": "assistant", "content": "Checking."},
        _tc_msg("mid_tc"),
        _tool_msg("mid_tc", '{"booking_reference": "AV-B5B98D"}'),
        {"role": "user", "content": "Yes."},
        {"role": "user", "content": "Go ahead."},
    ]
    out, diag = sanitize_messages_for_provider(
        history,
        provider="gemini",
        thought_signatures={"lead_tc": "sig_lead", "mid_tc": "sig_mid"},
        target_model="gemini-3.5-flash-lite",
        thought_signature_models={"lead_tc": "gemini-3.5-flash-lite", "mid_tc": "gemini-3.5-flash-lite"},
    )
    assert diag["leading_tc_converted"] == 1
    assert diag["consecutive_merged"] >= 2
    # Every assistant tool_calls turn must immediately follow user or tool.
    for idx, msg in enumerate(out):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            assert idx > 0 and out[idx - 1]["role"] in ("user", "tool")
    # Trailing two user turns merged into one.
    assert out[-1]["role"] == "user"
    assert "Yes." in out[-1]["content"] and "Go ahead." in out[-1]["content"]


def test_7_and_8_tool_continuation_uses_fresh_generation_and_times_out_cleanly() -> None:
    async def _run() -> None:
        metrics = _make_metrics()
        turn_id = metrics.ensure_user_turn()
        orig_rec = metrics.start_generation(turn_id=turn_id, user_message_ref={"role": "user", "content": "What are clinic hours?"})
        ack_rec = metrics.start_tool_ack_generation(turn_id=turn_id, source_generation_id=orig_rec.generation_id)

        # Simulate active ack generation when continuation frame arrives (matching live Turn 8 race).
        ack_rec.state = "synthesizing"
        metrics._active_tts_gen_id = ack_rec.generation_id

        clients: dict[str, _FakeClient] = {}

        async def _gem_stall(_params: dict[str, Any]) -> Any:
            return _FakeStream([_FakeChunk(content="Late answer")], delay_before_first=0.5)

        async def _cf_fast(_params: dict[str, Any]) -> Any:
            return _FakeStream([_FakeChunk(content="Clinic opens at 9 AM.")])

        def _factory(target: LLMTarget) -> _FakeClient:
            c = _FakeClient(_gem_stall if target.provider == "gemini" else _cf_fast)
            clients[target.provider] = c
            return c

        svc = ResilientLLMService(
            targets=_targets(),
            session_id="sess-test",
            session_metrics=metrics,
            health_registry=ProviderHealthRegistry(),
            first_content_timeout_seconds=0.1,
            total_first_content_budget_seconds=1.0,
            max_failover_duration_seconds=2.0,
            turn_budget_seconds=2.0,
            client_factory=_factory,
        )
        emitted: list[str] = []

        async def _capture(frame: Any, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            if isinstance(frame, LLMTextFrame):
                emitted.append(frame.text)

        svc.push_frame = _capture  # type: ignore[method-assign]

        # Re-open ack as active TTS right before continuation (matching live Turn 8 race).
        ack_rec.state = "synthesizing"
        metrics._active_tts_gen_id = ack_rec.generation_id

        ctx = LLMContext(
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "What are clinic hours?"},
                _tc_msg("k1", "search_knowledge", '{"query": "clinic hours"}'),
                _tool_msg("k1", '{"status": "found", "evidence": [{"text": "9 AM to 6 PM"}]}'),
            ]
        )
        # Pipecat tool continuation frame has no turn_id/generation_id metadata.
        frame = LLMContextFrame(context=ctx)
        await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

        assert "".join(emitted) == "Clinic opens at 9 AM."
        assert len(clients["gemini"].calls) == 1
        assert len(clients["cloudflare"].calls) == 1
        # Continuation MUST have allocated a fresh generation distinct from ack_rec.
        assert svc._last_gen_id != ack_rec.generation_id
        cont_rec = metrics.get_generation(svc._last_gen_id)
        assert cont_rec is not None and cont_rec.is_tool_response is True

    asyncio.run(_run())


def test_9_safe_400_diagnostics_and_provider_specific_failover() -> None:
    exc = _FakeBadRequest(
        "Please ensure that function call turn comes immediately after a user turn. Patient: Mustak 9876543210",
        status_code=400,
        body={"error": {"status": "INVALID_ARGUMENT", "message": "Please ensure that function call turn comes immediately after a user turn."}},
        headers={"x-goog-request-id": "req-abc-123"},
    )
    details = extract_safe_provider_error_details(exc)
    assert details["validation_category"] == "turn_order_invalid"
    assert details["provider_error_code"] == "INVALID_ARGUMENT"
    assert details["request_id"] == "req-abc-123"
    serialized = str(details)
    assert "Mustak" not in serialized
    assert "9876543210" not in serialized

    classified = classify_llm_error(exc)
    assert classified.code == "provider_incompatible_request"
    assert classified.retryable_failover is True
    assert classified.scope == "none"

    generic_exc = _FakeBadRequest("Totally opaque error text with secret Mustak", status_code=400)
    generic_details = extract_safe_provider_error_details(generic_exc)
    assert generic_details["validation_category"] == "unknown_validation_error"
    assert "Mustak" not in str(generic_details)
    generic_classified = classify_llm_error(generic_exc)
    assert generic_classified.code == "provider_bad_request"
    assert generic_classified.retryable_failover is False


def test_10_11_12_interrupted_cancellation_recovery_and_concise_summary() -> None:
    # Concise summary omits reference for unique booking, includes when ambiguous.
    concise = format_cancellation_approval_prompt(
        booking_reference="AV-B5B98D",
        service="General consultation",
        doctor="Dr. Arjun Rao",
        patient_name="Mustak",
        iso_date="2026-12-31",
        start_time="9:00 AM",
    )
    assert concise == "Shall I cancel Mustak's general consultation with Doctor Arjun Rao on Thursday, 31 December at 9 AM?"
    assert "AV-B5B98D" not in concise

    ambiguous = format_cancellation_approval_prompt(
        booking_reference="AV-B5B98D",
        service="General consultation",
        doctor="Dr. Arjun Rao",
        patient_name="Mustak",
        iso_date="2026-12-31",
        start_time="9:00 AM",
        include_reference=True,
    )
    assert "AV-B5B98D" in ambiguous

    async def _run() -> None:
        sim = AppointmentSimulator()
        org_id = uuid.uuid4()
        agent_id = uuid.uuid4()
        user_id = uuid.uuid4()
        slots = await sim.check_availability(
            organization_id=str(org_id),
            agent_id=str(agent_id),
            limit=1,
        )
        assert slots
        booked, err = await sim.book_slot(
            organization_id=str(org_id),
            agent_id=str(agent_id),
            slot_id=slots[0]["slot_id"],
            patient_name="Mustak",
            patient_phone=None,
            session_id="sess-cancel",
        )
        assert err is None and booked is not None

        mem = SessionToolMemory(
            session_id="sess-cancel",
            user_id=str(user_id),
            organization_id=str(org_id),
            agent_id=str(agent_id),
        )
        rec = mem.record_session_booking(booked)
        pending = mem.set_pending_cancellation(booking=rec)
        pending.mark_summary_queued(17)
        pending.mark_summary_interrupted(17)

        executor = ToolExecutor(
            db=None,
            user_id=user_id,
            organization_id=org_id,
            agent_id=agent_id,
            enabled_tools={"cancel_appointment", "book_appointment", "check_appointment_availability"},
            memory=mem,
            appointment_simulator=sim,
        )
        metrics = _make_metrics("sess-cancel")
        ctx = LLMContext(messages=[{"role": "system", "content": "sys"}])
        proc = _PreLLMEventProcessor(
            session_id="sess-cancel",
            session_metrics=metrics,
            context=ctx,
            tool_executor=executor,
        )
        spoken: list[str] = []

        async def _capture(frame: Any, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            msg = getattr(frame, "message", None)
            if isinstance(msg, dict) and msg.get("type") == "transcript" and msg.get("role") == "assistant":
                spoken.append(str(msg.get("text")))

        proc.push_frame = _capture  # type: ignore[method-assign]

        # 11: Saying "Yes." after interrupted summary MUST NOT cancel; it replays the summary.
        handled = await proc._maybe_handle_pending_approval(
            user_text="Yes.",
            turn_id=12,
            gen_id=18,
            direction=FrameDirection.DOWNSTREAM,
        )
        assert handled is True
        assert mem.get_session_booking(rec.booking_reference).status == "confirmed"  # type: ignore[union-attr]
        assert pending.summary_generation_id == 18
        assert pending.is_delivery_verified() is False
        assert spoken and spoken[-1].startswith("Shall I cancel Mustak's ")

        # 12: Once the replayed summary completes verified playback, fresh "Yes." cancels exactly once.
        ok, err_reason = pending.mark_summary_playback_verified(18, session_id="sess-cancel")
        assert ok is True and err_reason is None
        handled2 = await proc._maybe_handle_pending_approval(
            user_text="Yes.",
            turn_id=13,
            gen_id=19,
            direction=FrameDirection.DOWNSTREAM,
        )
        assert handled2 is True
        assert mem.get_session_booking(rec.booking_reference).status == "cancelled"  # type: ignore[union-attr]
        assert f"Your appointment {rec.booking_reference} has been cancelled" in spoken[-1]

        # Repeated approval cannot cancel twice (exactly once).
        handled3 = await proc._maybe_handle_pending_approval(
            user_text="Yes.",
            turn_id=14,
            gen_id=20,
            direction=FrameDirection.DOWNSTREAM,
        )
        assert handled3 is False

    asyncio.run(_run())
