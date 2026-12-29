"""Tests for Milestone 7.2.7: Cloudflare PhoneLLM integration, live defect fixes, and adaptive RAG."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.config import Settings
from app.rag.retrieval import RetrievedChunk, select_adaptive_context
from app.tools.confirmation import classify_confirmation_intent
from app.voice.llm_provider import (
    CLOUDFLARE_OPENAI_BASE_URL_TEMPLATE,
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
    build_llm_targets,
    sanitize_messages_for_provider,
)
from app.voice.metrics import SessionMetrics
from app.voice.routing import route_utterance
from app.voice.telemetry import SessionTelemetryCollector, _QueuedEvent


class _FakeStream:
    """Async stream yielding OpenAI-like streaming chunks."""

    def __init__(self, chunks: list[Any], *, fail_with: BaseException | None = None, delay_s: float = 0.0) -> None:
        self._chunks = list(chunks)
        self._fail_with = fail_with
        self._delay_s = delay_s
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._fail_with is not None:
            exc = self._fail_with
            self._fail_with = None
            raise exc
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)

    async def aclose(self) -> None:
        self.closed = True


def _chunk(*, content: str | None = None, tool_calls: list[Any] | None = None, reasoning_content: str | None = None) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=reasoning_content)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def _tc_delta(index: int, *, tc_id: str | None = None, name: str | None = None, args: str | None = None, extra_content: dict[str, Any] | None = None) -> Any:
    fn = SimpleNamespace(name=name, arguments=args)
    return SimpleNamespace(index=index, id=tc_id, function=fn, extra_content=extra_content)


def _http_error(status_code: int, *, retry_after: str | None = None) -> Exception:
    headers = {"retry-after": retry_after} if retry_after else {}
    req = httpx.Request("POST", "https://api.cloudflare.com/test")
    resp = httpx.Response(status_code, headers=headers, request=req)
    exc = RuntimeError(f"HTTP {status_code}")
    exc.status_code = status_code  # type: ignore[attr-defined]
    exc.response = resp  # type: ignore[attr-defined]
    return exc


class _FakeClient:
    def __init__(self, handler) -> None:
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._handler = handler

    async def _create(self, **kwargs: Any):
        self.calls.append(kwargs)
        return await self._handler(kwargs)

    async def close(self) -> None:
        return None


def _cf_settings(**overrides: Any) -> Settings:
    base = dict(
        app_env="test",
        deepgram_api_key="dg-test",
        cloudflare_account_id="acct-123",
        cloudflare_api_token="cf-tok-secret",
        groq_api_key="groq-test",
        gemini_api_key="gem-test",
        llm_primary_provider="cloudflare",
        llm_primary_model="@cf/daily-co/phonellm-mini-alpha-2",
        llm_fallback_enabled=True,
        llm_fallback_1_provider="groq",
        llm_fallback_1_model="openai/gpt-oss-20b",
        llm_fallback_2_provider="gemini",
        llm_fallback_2_model="gemini-3.1-flash-lite",
    )
    base.update(overrides)
    return Settings(**base)


def test_cloudflare_pricing_constants_corrected() -> None:
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import benchmark_llm_providers as bench

    assert bench.CF_NEURON_RATES["@cf/daily-co/phonellm-mini-alpha-2"] == (5455.0, 21818.0)
    # Verify actual formula on 1,745 input + 30 output tokens
    est = bench._estimate_neurons("cloudflare", "@cf/daily-co/phonellm-mini-alpha-2", 1745, 30)
    assert est == pytest.approx(10.1735, abs=0.01)


def test_cloudflare_chain_and_backward_compatibility() -> None:
    cfg = _cf_settings()
    assert cfg.resolved_llm_chain() == [
        ("cloudflare", "@cf/daily-co/phonellm-mini-alpha-2"),
        ("groq", "openai/gpt-oss-20b"),
        ("gemini", "gemini-3.1-flash-lite"),
    ]
    targets = build_llm_targets(cfg)
    assert len(targets) == 3
    assert targets[0].provider == "cloudflare"
    assert targets[0].base_url == CLOUDFLARE_OPENAI_BASE_URL_TEMPLATE.format(account_id="acct-123")
    assert isinstance(targets[0].api_key, SecretStr)
    assert "cf-tok-secret" not in repr(targets[0])
    assert targets[0].reasoning_effort is None

    # Backward compatibility: Gemini-first
    gem_cfg = _cf_settings(
        llm_primary_provider="gemini",
        llm_primary_model="gemini-3.5-flash-lite",
        llm_fallback_1_provider="groq",
        llm_fallback_1_model="openai/gpt-oss-20b",
        llm_fallback_2_provider=None,
        llm_fallback_2_model=None,
    )
    assert gem_cfg.resolved_llm_chain()[0] == ("gemini", "gemini-3.5-flash-lite")

    # Backward compatibility: Groq-only when primary unset
    groq_cfg = Settings(_env_file=None, app_env="test", deepgram_api_key="dg-test", groq_api_key="groq-test")
    assert groq_cfg.resolved_llm_chain() == [("groq", "openai/gpt-oss-20b")]


def test_sanitize_messages_strips_gemini_signatures_and_reasoning_for_cloudflare() -> None:
    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Check tomorrow"},
        {
            "role": "assistant",
            "reasoning_content": "hidden chain of thought",
            "reasoning": "more hidden",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "check_appointment_availability", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": "sig-secret"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"available"}'},
    ]
    sanitized, _ = sanitize_messages_for_provider(
        messages,
        provider="cloudflare",
        thought_signatures={"call_1": "sig-secret"},
    )
    assistant = sanitized[2]
    assert "reasoning_content" not in assistant
    assert "reasoning" not in assistant
    assert "extra_content" not in assistant["tool_calls"][0]


def test_live_session_defects_refusal_and_confirmation() -> None:
    # 4A: "Actually, I don't want to book it." -> deterministic decline, skip RAG
    assert classify_confirmation_intent("Actually, I don't want to book it.", is_final=True) == "decline"
    dec_refusal = route_utterance(
        "Actually, I don't want to book it.",
        is_final=True,
        has_ready_documents=True,
        has_pending_booking=True,
    )
    assert dec_refusal.category == "pending_booking_response"
    assert dec_refusal.should_retrieve is False

    # 4B: "Yeah. Go for it." -> deterministic confirm, skip RAG
    assert classify_confirmation_intent("Yeah. Go for it.", is_final=True) == "confirm"
    dec_confirm = route_utterance(
        "Yeah. Go for it.",
        is_final=True,
        has_ready_documents=True,
        has_pending_booking=True,
    )
    assert dec_confirm.category == "pending_booking_response"
    assert dec_confirm.should_retrieve is False

    # Safeguard: question/conditional must never confirm
    assert classify_confirmation_intent("If I say yeah, go for it, does it charge me?", is_final=True) == "ambiguous"


def test_tool_ack_distinct_from_error_announcement() -> None:
    metrics = SessionMetrics(session_id="s-ack")
    ack_rec = metrics.start_tool_ack_generation(turn_id=1, source_generation_id=1)
    assert ack_rec.is_tool_acknowledgement is True
    assert ack_rec.is_error_announcement is False
    summary = ack_rec.summary()
    assert summary["is_tool_acknowledgement"] is True
    assert summary["is_error_announcement"] is False

    err_rec = metrics.start_error_announcement_generation(turn_id=1, source_generation_id=1)
    assert err_rec.is_error_announcement is True
    assert err_rec.is_tool_acknowledgement is False


@pytest.mark.asyncio
async def test_inline_tool_ack_recorded_and_turn_budget_shared() -> None:
    metrics = SessionMetrics(session_id="s-inline")
    turn_id = metrics.ensure_user_turn()
    gen = metrics.start_generation(turn_id=turn_id, user_message_ref=None)

    async def _cf_handler(_kwargs: dict[str, Any]):
        return _FakeStream(
            [
                _chunk(content="Let me check that for you."),
                _chunk(tool_calls=[_tc_delta(0, tc_id="call_cf_1", name="check_appointment_availability", args='{"date_text":"tomorrow"}')]),
            ]
        )

    client = _FakeClient(_cf_handler)
    targets = [
        LLMTarget(
            provider="cloudflare",
            model="@cf/daily-co/phonellm-mini-alpha-2",
            base_url=CLOUDFLARE_OPENAI_BASE_URL_TEMPLATE.format(account_id="acct"),
            api_key=SecretStr("tok"),
        )
    ]
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-inline",
        session_metrics=metrics,
        health_registry=ProviderHealthRegistry(),
        turn_budget_seconds=5.0,
        client_factory=lambda _t: client,
    )
    svc.push_frame = AsyncMock()  # type: ignore[method-assign]
    svc.run_function_calls = AsyncMock()  # type: ignore[method-assign]

    ctx = LLMContext(messages=[{"role": "user", "content": "Available tomorrow?"}])
    frame = LLMContextFrame(context=ctx)
    frame.metadata = {}  # Intentionally omit turn_id/generation_id to test recovery (4E)

    await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert svc.has_inline_tool_ack(gen.generation_id) is True
    assert gen.requested_provider == "cloudflare"
    assert gen.effective_provider == "cloudflare"
    assert "reasoning_effort" not in client.calls[0]

    # Shared cumulative turn budget across passes
    d1 = svc._get_turn_deadline(turn_id, time.monotonic())
    await asyncio.sleep(0.05)
    d2 = svc._get_turn_deadline(turn_id, time.monotonic())
    assert d2 <= d1 + 1e-6


@pytest.mark.asyncio
async def test_forced_failover_scenarios_cf_to_groq_and_gemini() -> None:
    scenarios = [
        ("empty_output", _FakeStream([]), "groq", True),
        ("http_429", _http_error(429, retry_after="30"), "groq", True),
        ("http_401", _http_error(401), "groq", True),
        ("timeout", TimeoutError("timed out"), "groq", True),
        ("http_400", _http_error(400), "none", False),
    ]
    for name, cf_behavior, expected_provider, should_succeed in scenarios:
        metrics = SessionMetrics(session_id=f"s-{name}")
        gen = metrics.start_generation(turn_id=1, user_message_ref=None)

        async def _cf(_kw, b=cf_behavior):
            if isinstance(b, BaseException):
                raise b
            return b

        async def _groq(_kw):
            return _FakeStream([_chunk(content="Hello from Groq.")])

        clients = {
            "cloudflare": _FakeClient(_cf),
            "groq": _FakeClient(_groq),
        }
        targets = [
            LLMTarget(provider="cloudflare", model="@cf/daily-co/phonellm-mini-alpha-2", base_url="https://cf", api_key="tok"),
            LLMTarget(provider="groq", model="openai/gpt-oss-20b", base_url="https://groq", api_key="gk"),
        ]
        svc = ResilientLLMService(
            targets=targets,
            session_id=f"s-{name}",
            session_metrics=metrics,
            health_registry=ProviderHealthRegistry(),
            client_factory=lambda t, c=clients: c[t.provider],
        )
        pushed: list[Any] = []
        svc.push_frame = AsyncMock(side_effect=lambda f, *_a: pushed.append(f))  # type: ignore[method-assign]

        ctx = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        frame = LLMContextFrame(context=ctx)
        frame.metadata = {"turn_id": 1, "generation_id": gen.generation_id}
        await svc.process_frame(frame, FrameDirection.DOWNSTREAM)

        if should_succeed:
            assert gen.effective_provider == expected_provider, name
            assert any(isinstance(f, LLMTextFrame) and "Groq" in f.text for f in pushed), name
        else:
            assert gen.state == "failed", name
            assert len(clients["groq"].calls) == 0, name


@pytest.mark.asyncio
async def test_telemetry_batch_upserts_collapse_round_trips() -> None:
    executed: list[Any] = []

    class _FakeSess:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

        def begin(self):
            return self

        async def execute(self, stmt, *_a, **_kw):
            executed.append(stmt)
            return SimpleNamespace(scalar_one_or_none=lambda: 1)

    class _FakeDB:
        is_configured = True

        def session_factory(self):
            return _FakeSess

    col = SessionTelemetryCollector(
        session_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        agent_name_snapshot="Test",
        voice_id_snapshot="aura-2-vesta-en",
        db=_FakeDB(),  # type: ignore[arg-type]
    )
    events = [
        _QueuedEvent(
            kind="turn",
            payload={
                "id": uuid.uuid4(),
                "session_id": col.session_id,
                "organization_id": col.organization_id,
                "agent_id": col.agent_id,
                "turn_id": i,
                "transcript_text": None,
                "committed_at": None,
                "status": "generated",
                "resolution_reason": None,
                "timing_metrics": {},
                "updated_at": None,
            },
        )
        for i in range(1, 6)
    ]
    # Add duplicate turn_id=5 to verify in-batch dedup prevents CardinalityViolationError
    events.append(events[-1])

    await col._persist_batch(None, events)
    # 1 set_transaction_identity + 1 batched INSERT ... ON CONFLICT for all 5 turns!
    assert len(executed) == 2


def test_adaptive_rag_context_selection_dental_and_real_estate() -> None:
    def _mk(idx: int, text: str, *, dist: float = 0.25, ctype: str = "prose", section: str = "Info", doc: str = "Guide") -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=f"c{idx}",
            document_id="d1",
            document_title=doc,
            content=text,
            page_start=idx,
            page_end=idx,
            section_title=section,
            chunk_type=ctype,
            semantic_distance=dist,
            fts_rank=0.2,
            rrf_score=round(0.03 - idx * 0.002, 4),
        )

    # Simple single-fact query -> shrinks to 1 chunk
    simple_chunks = [
        _mk(1, "SmileCare Dental Clinic is open Monday to Saturday from 9:00 AM to 7:00 PM.", dist=0.20, section="Clinic Hours"),
        _mk(2, "Teeth cleaning costs ₹1,200.", dist=0.45, section="Pricing"),
        _mk(3, "Parking is available behind the clinic.", dist=0.50, section="Access"),
        _mk(4, "Implant consultations take 30 minutes.", dist=0.55, section="Implants"),
        _mk(5, "Holiday closures are posted online.", dist=0.60, section="Hours"),
    ]
    sel, meta = select_adaptive_context(simple_chunks, query="What are your opening hours?", target_k=3, max_k=5)
    assert len(sel) == 1
    assert sel[0].source_label == "S1"
    assert meta["reason"] == "dominant_single_chunk"

    # Multi-part pricing query with exclusions -> expands to keep qualifiers
    dental_chunks = [
        _mk(1, "Root canal treatment costs ₹4,500 per tooth and excludes the crown.", dist=0.22, section="Pricing"),
        _mk(2, "A porcelain crown costs ₹6,000 extra.", dist=0.26, ctype="table", section="Pricing"),
        _mk(3, "Cancellation policy requires 24 hours notice.", dist=0.28, section="Policies"),
        _mk(4, "Evening slots carry no surcharge.", dist=0.32, section="Policies"),
        _mk(5, "Clinic accepts UPI and cards.", dist=0.35, section="Payments"),
    ]
    sel2, meta2 = select_adaptive_context(
        dental_chunks,
        query="How much is a root canal and what is the cancellation policy?",
        target_k=3,
        max_k=5,
    )
    assert len(sel2) >= 4
    assert [c.source_label for c in sel2] == [f"S{i}" for i in range(1, len(sel2) + 1)]
    assert "multi_part" in meta2["signals"]
    assert "policy" in meta2["signals"]

    # Conflicting evidence -> expands to max_k=5
    conflict_chunks = [
        _mk(1, "2 BHK maintenance fee is ₹3,500 per month at Skyline Towers.", dist=0.22),
        _mk(2, "2 BHK maintenance fee is ₹4,200 per month at Skyline Towers.", dist=0.24),
        _mk(3, "Security deposit is 2 months rent.", dist=0.30),
        _mk(4, "Covered parking is optional.", dist=0.35),
        _mk(5, "Brokerage is one month rent.", dist=0.40),
    ]
    sel3, meta3 = select_adaptive_context(conflict_chunks, query="What is the maintenance fee?", target_k=3, max_k=5)
    assert len(sel3) == 5
    assert "conflicting_evidence" in meta3["signals"]
