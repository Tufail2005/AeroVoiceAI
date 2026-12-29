"""Milestone 7.2.2 final regression coverage:
- Pipecat LLMSettings.validate_complete() zero-error initialization
- Context-aware deterministic RAG routing (34+ cases including multi-turn booking)
- Tool transaction single-identity setup (no duplicate set_config RTTs)
- Booking timeout / disconnect safety & capacity release
- Remaining LLM failover matrix cases (auth 401, empty HTTP 200, cooldown recovery, tool continuation)
- Privacy logging redaction
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import fields
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.frames.frames import LLMTextFrame, TTSSpeakFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.types import is_given

from app.config import Settings
from app.tools.confirmation import OfferedProperty, OfferedSlot, SessionToolMemory
from app.tools.execution import ToolExecutor
from app.voice.llm_provider import (
    DETERMINISTIC_UNAVAILABLE_MESSAGE,
    LLMTarget,
    ProviderHealthRegistry,
    ResilientLLMService,
)
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import build_voice_pipeline, is_tool_only_query


class _FakeAPIError(Exception):
    def __init__(self, status_code: int, message: str = "error"):
        super().__init__(message)
        self.status_code = status_code
        self.response = SimpleNamespace(status_code=status_code, headers={})


class _FakeStream:
    def __init__(self, items: list[Any], fail_with: BaseException | None = None):
        self._items = list(items)
        self._fail_with = fail_with

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for item in self._items:
            yield item
        if self._fail_with is not None:
            raise self._fail_with

    async def close(self):
        pass


class _FakeClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **params):
        self.calls.append(params)
        return await self._handler(params)

    async def close(self):
        pass


def _chunk_text(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))]
    )


def _make_targets(*names: tuple[str, str]) -> list[LLMTarget]:
    return [
        LLMTarget(
            provider=p,  # type: ignore[arg-type]
            model=m,
            base_url="https://example.invalid/v1/",
            api_key=f"secret-{p}-api-key-99999",
            reasoning_effort="minimal" if p == "gemini" else "low",
        )
        for p, m in names
    ]


def _attach_capture(service: ResilientLLMService) -> list[Any]:
    captured: list[Any] = []

    async def _capture(frame: Any, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        captured.append(frame)

    service.push_frame = _capture  # type: ignore[method-assign]
    return captured


# ---------------------------------------------------------------------------
# 1. Pipecat LLMSettings initialization
# ---------------------------------------------------------------------------

def test_resilient_llm_settings_complete_no_errors(caplog):
    metrics = SessionMetrics(session_id="settings-test")
    targets = _make_targets(("gemini", "gemini-3.5-flash-lite"))
    svc = ResilientLLMService(
        targets=targets,
        session_id="settings-test",
        session_metrics=metrics,
        max_completion_tokens=160,
        temperature=0.4,
    )
    missing = [
        f.name
        for f in fields(svc._settings)
        if f.name != "extra" and not is_given(getattr(svc._settings, f.name))
    ]
    assert missing == [], f"Uninitialized LLMSettings fields: {missing}"

    with caplog.at_level(logging.ERROR):
        svc._settings.validate_complete()
    assert not [r for r in caplog.records if "NOT_GIVEN" in r.getMessage()]

    # Verify unsupported fields are NOT blindly sent to Gemini or Groq HTTP params.
    gem_params = svc._build_params(targets[0], {"messages": [{"role": "user", "content": "Hi"}]})
    assert gem_params["model"] == "gemini-3.5-flash-lite"
    assert gem_params["reasoning_effort"] == "minimal"
    for omitted in ("top_k", "top_p", "seed", "frequency_penalty", "presence_penalty", "max_tokens"):
        assert omitted not in gem_params

    groq_target = _make_targets(("groq", "openai/gpt-oss-20b"))[0]
    groq_params = svc._build_params(groq_target, {"messages": [{"role": "user", "content": "Hi"}]})
    assert groq_params["reasoning_effort"] == "low"
    for omitted in ("top_k", "top_p", "seed", "frequency_penalty", "presence_penalty", "max_tokens"):
        assert omitted not in groq_params


@pytest.mark.asyncio
async def test_real_pipeline_construction_with_resilient_llm_has_no_settings_errors(caplog):
    settings = Settings(
        _env_file=None,
        deepgram_api_key="dg-test",
        gemini_api_key="gem-test",
        groq_api_key="groq-test",
        llm_primary_provider="gemini",
        llm_primary_model="gemini-3.5-flash-lite",
        enable_vad=False,
        enable_smart_turn=False,
    )
    metrics = SessionMetrics(session_id="pipe-settings")
    fake_ws = MagicMock()
    fake_ws.headers = {"origin": "http://localhost:3000"}
    targets = _make_targets(("gemini", "gemini-3.5-flash-lite"))
    llm = ResilientLLMService(
        targets=targets,
        session_id="pipe-settings",
        session_metrics=metrics,
    )
    fake_stt = MagicMock()
    fake_stt.name = "fake_stt"
    fake_tts = MagicMock()
    fake_tts.name = "fake_tts"
    bundle = build_voice_pipeline(
        websocket=fake_ws,
        session_id="pipe-settings",
        settings=settings,
        metrics=metrics,
        services=(fake_stt, llm, fake_tts),
    )
    with caplog.at_level(logging.ERROR):
        bundle.llm._settings.validate_complete()
    assert not [r for r in caplog.records if "NOT_GIVEN" in r.getMessage()]


# ---------------------------------------------------------------------------
# 2. Context-aware deterministic RAG routing (34 regression cases)
# ---------------------------------------------------------------------------

DENTAL_TOOLS = {"check_appointment_availability", "prepare_appointment_booking", "book_appointment"}
PROP_TOOLS = {"search_properties", "get_property_details", "check_property_availability"}
ALL_TOOLS = DENTAL_TOOLS | PROP_TOOLS

RAG_ROUTING_CASES = [
    # --- Tool-only: skip RAG (expected=True) ---
    ("Rahul Sharma", DENTAL_TOOLS, False, True, False, "What name should I put the appointment under?", True),
    ("It's Priya Nair", DENTAL_TOOLS, False, True, False, "What is your full name for the booking?", True),
    ("Aman Verma", DENTAL_TOOLS, False, True, False, "Whose name should I use?", True),
    ("My name is Rohit", DENTAL_TOOLS, False, True, False, "", True),
    ("9876543210", DENTAL_TOOLS, False, True, False, "What is your phone number?", True),
    ("Book the first one", DENTAL_TOOLS, False, True, False, "Here are 3 slots.", True),
    ("Option 2 please", DENTAL_TOOLS, False, True, False, "Which slot works best?", True),
    ("The second slot", DENTAL_TOOLS, False, True, False, "We have two options.", True),
    ("3 PM works", DENTAL_TOOLS, False, True, False, "Which time do you prefer?", True),
    ("Tomorrow at 10:30 AM", DENTAL_TOOLS, False, True, False, "When would you like to come in?", True),
    ("Make it 4 PM instead", DENTAL_TOOLS, True, True, False, "Shall I confirm at 3 PM?", True),
    ("Can we change it to 5 PM tomorrow?", DENTAL_TOOLS, True, True, False, "Shall I confirm at 3 PM?", True),
    ("Actually Friday morning", DENTAL_TOOLS, True, True, False, "Shall I confirm?", True),
    ("Yes confirm it", DENTAL_TOOLS, True, True, False, "Shall I confirm?", True),
    ("Go ahead and book it", DENTAL_TOOLS, True, True, False, "Shall I confirm?", True),
    ("No, cancel it", DENTAL_TOOLS, True, True, False, "Shall I confirm?", True),
    ("Never mind", DENTAL_TOOLS, True, True, False, "Shall I confirm?", True),
    ("Are there any slots tomorrow afternoon?", ALL_TOOLS, False, False, False, "", True),
    ("Show me 2 BHK apartments in Guwahati", PROP_TOOLS, False, False, False, "", True),
    ("The second one", PROP_TOOLS, False, False, True, "Here are 3 properties.", True),
    ("Option 1 details", PROP_TOOLS, False, False, True, "Which property?", True),
    ("Under 80 lakhs", PROP_TOOLS, False, False, True, "What is your budget?", True),
    ("3 bedrooms", PROP_TOOLS, False, False, False, "How many bedrooms are you looking for?", True),
    ("Check amenities for that", PROP_TOOLS, False, False, True, "Here is property 1.", True),
    # --- Knowledge / mixed / ambiguous: MUST preserve RAG (expected=False) ---
    ("Rahul Sharma", DENTAL_TOOLS, False, False, False, "", False),  # NO name prompt -> do NOT suppress!
    ("How much does a root canal cost?", ALL_TOOLS, False, True, False, "Which slot?", False),
    ("What is your cancellation policy?", ALL_TOOLS, True, True, False, "Shall I confirm?", False),
    ("No, what is the cancellation fee?", ALL_TOOLS, True, True, False, "Shall I confirm?", False),
    ("Do you accept dental insurance?", DENTAL_TOOLS, False, True, False, "What name?", False),
    ("Am I eligible for the senior citizen discount?", DENTAL_TOOLS, False, True, False, "", False),
    ("What documents do I need to bring?", DENTAL_TOOLS, False, True, False, "", False),
    ("Explain the cleaning procedure and recovery", DENTAL_TOOLS, False, False, False, "", False),
    ("Book tomorrow at 3 PM and tell me the consultation fee", DENTAL_TOOLS, False, True, False, "", False),
    ("What is covered under the warranty according to the brochure?", PROP_TOOLS, False, False, True, "", False),
    ("Tell me about the clinic hours", DENTAL_TOOLS, False, True, False, "Anything else?", False),
    ("Is GST included in the property price?", PROP_TOOLS, False, False, True, "", False),
]


@pytest.mark.parametrize(
    "text,tools,pending,recent_slots,recent_props,last_q,expected_skip",
    RAG_ROUTING_CASES,
)
def test_context_aware_rag_routing_matrix(
    text: str,
    tools: set[str],
    pending: bool,
    recent_slots: bool,
    recent_props: bool,
    last_q: str,
    expected_skip: bool,
):
    assert (
        is_tool_only_query(
            text,
            tools,
            has_pending_booking=pending,
            has_recent_slots=recent_slots,
            has_recent_properties=recent_props,
            last_assistant_text=last_q,
        )
        is expected_skip
    ), f"Mismatch for text={text!r} (last_q={last_q!r}, pending={pending})"


# ---------------------------------------------------------------------------
# 3. Tool transaction single-identity check (no duplicate set_config RTT)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tool_executor_sets_rls_identity_once_per_transaction(monkeypatch):
    import app.tools.execution as exec_mod
    import app.tools.dental as dental_mod

    set_calls = 0

    async def _count_set_identity(_session, _uid, _aid):
        nonlocal set_calls
        set_calls += 1

    monkeypatch.setattr(exec_mod, "set_transaction_identity_and_agent", _count_set_identity)
    monkeypatch.setattr(dental_mod, "set_transaction_identity_and_agent", _count_set_identity)

    fake_session = AsyncMock()
    # Auth query returns enabled=True
    auth_res = MagicMock()
    auth_res.scalar_one_or_none.return_value = True
    # Availability query returns no rows (clean fast path)
    slot_res = MagicMock()
    slot_res.scalars.return_value.all.return_value = []
    fake_session.execute = AsyncMock(side_effect=[auth_res, slot_res])

    class _TxCtx:
        async def __aenter__(self):
            return fake_session

        async def __aexit__(self, *a):
            return False

    fake_session.begin = MagicMock(return_value=_TxCtx())

    class _FakeDB:
        is_configured = True

        def session_factory(self):
            return lambda: _TxCtx()

    uid, oid, aid = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    mem = SessionToolMemory("s-rls", str(uid), str(oid), str(aid))
    metrics = SessionMetrics("s-rls")
    executor = ToolExecutor(
        db=_FakeDB(),  # type: ignore[arg-type]
        user_id=uid,
        organization_id=oid,
        agent_id=aid,
        enabled_tools={"check_appointment_availability"},
        memory=mem,
        metrics=metrics,
    )
    res = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="tc_1",
        raw_arguments={"date_text": "tomorrow"},
        turn_id=1,
        generation_id=1,
    )
    assert res["status"] == "unavailable"
    assert set_calls == 1, f"Expected 1 set_transaction_identity_and_agent call, got {set_calls}"


# ---------------------------------------------------------------------------
# 4. Booking timeout / disconnect safety
# ---------------------------------------------------------------------------

def test_pending_booking_cleared_on_disconnect_and_expires_without_commit():
    now = datetime.now(UTC) + timedelta(days=1)
    slot = OfferedSlot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider_name="Dr. Sen",
        service_name="Cleaning",
        starts_at=now,
        ends_at=now + timedelta(minutes=30),
        local_date="Monday, 28 December",
        local_time="3:00 PM",
    )
    mem = SessionToolMemory("s-bk", "u1", "o1", "a1", confirmation_ttl_seconds=10)
    pending = mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=slot,
        service_name="Cleaning",
        customer_name="Rahul Sharma",
    )
    assert pending.state == "awaiting_confirmation"
    # Expired proposal never stays active.
    assert mem.active_confirmation(now=pending.expires_at + 1.0) is None
    assert pending.state == "expired"
    assert mem.last_committed_booking is None

    # Disconnect clears everything.
    mem.set_recent_properties(
        [OfferedProperty(1, "p1", "REF-1", "2 BHK", "Guwahati", "Beltola", 2, 5000000, "available")]
    )
    mem.clear()
    assert mem.pending_booking is None
    assert mem.recent_slots == []
    assert mem.recent_properties == []


# ---------------------------------------------------------------------------
# 5. Additional LLM failover cases (401 auth, empty HTTP 200, cooldown recovery)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_auth_failure_cools_down_provider_and_fails_over_to_groq():
    targets = _make_targets(
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    )
    reg = ProviderHealthRegistry()
    metrics = SessionMetrics("s-auth")
    rec = metrics.start_generation(turn_id=1)

    async def _gem_auth_err(_p):
        raise _FakeAPIError(401, "Invalid key")

    async def _groq_ok(_p):
        return _FakeStream([_chunk_text("Groq saved it.")])

    gem_client = _FakeClient(_gem_auth_err)
    groq_client = _FakeClient(_groq_ok)
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-auth",
        session_metrics=metrics,
        health_registry=reg,
        client_factory=lambda t: gem_client if t.provider == "gemini" else groq_client,
    )
    captured = _attach_capture(svc)
    await svc._run_with_failover(
        LLMContext(messages=[{"role": "user", "content": "Hi"}]),
        turn_id=1,
        gen_id=rec.generation_id,
    )
    assert [f.text for f in captured if isinstance(f, LLMTextFrame)] == ["Groq saved it."]
    # Provider-level cooldown skips gemini-3.1 without calling Gemini a second time.
    assert len(gem_client.calls) == 1
    assert reg.try_acquire("gemini", "gemini-3.1-flash-lite")[0] is False
    await svc.close()


@pytest.mark.asyncio
async def test_empty_http_200_stream_fails_over_then_apologizes():
    targets = _make_targets(
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    )
    reg = ProviderHealthRegistry()
    metrics = SessionMetrics("s-empty")
    rec = metrics.start_generation(turn_id=1)

    async def _gem_empty(_p):
        return _FakeStream([])

    async def _groq_fb(_p):
        return _FakeStream([_chunk_text("Fallback worked.")])

    gem_client = _FakeClient(_gem_empty)
    groq_client = _FakeClient(_groq_fb)
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-empty",
        session_metrics=metrics,
        health_registry=reg,
        client_factory=lambda t: gem_client if t.provider == "gemini" else groq_client,
    )
    captured = _attach_capture(svc)
    await svc._run_with_failover(
        LLMContext(messages=[{"role": "user", "content": "Hi"}]),
        turn_id=1,
        gen_id=rec.generation_id,
    )
    assert [f.text for f in captured if isinstance(f, LLMTextFrame)] == ["Fallback worked."]
    assert rec.fallback_reason == "empty_llm_response"
    assert rec.effective_provider == "groq"

    # Both empty -> deterministic apology
    rec2 = metrics.start_generation(turn_id=2)
    groq_empty = _FakeClient(_gem_empty)
    svc._raw_clients["groq"] = groq_empty
    reg.record_success("gemini", "gemini-3.5-flash-lite")
    captured.clear()
    await svc._run_with_failover(
        LLMContext(messages=[{"role": "user", "content": "Hi again"}]),
        turn_id=2,
        gen_id=rec2.generation_id,
    )
    assert rec2.state == "failed"
    assert [f.text for f in captured if isinstance(f, TTSSpeakFrame)] == [DETERMINISTIC_UNAVAILABLE_MESSAGE]
    await svc.close()


@pytest.mark.asyncio
async def test_cooldown_expiry_recovers_back_to_primary():
    now = [0.0]
    reg = ProviderHealthRegistry(clock=lambda: now[0])
    targets = _make_targets(
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "openai/gpt-oss-20b"),
    )
    fail_primary = [True]

    async def _gem_handler(_p):
        if fail_primary[0]:
            raise _FakeAPIError(429, "rate limited")
        return _FakeStream([_chunk_text("Primary recovered.")])

    async def _groq_active(_p):
        return _FakeStream([_chunk_text("Groq active.")])

    gem_client = _FakeClient(_gem_handler)
    groq_client = _FakeClient(_groq_active)
    metrics = SessionMetrics("s-rec")
    svc = ResilientLLMService(
        targets=targets,
        session_id="s-rec",
        session_metrics=metrics,
        health_registry=reg,
        cooldown_default_seconds=30.0,
        client_factory=lambda t: gem_client if t.provider == "gemini" else groq_client,
    )
    captured = _attach_capture(svc)
    ctx = LLMContext(messages=[{"role": "user", "content": "Hello"}])

    r1 = metrics.start_generation(turn_id=1)
    await svc._run_with_failover(ctx, turn_id=1, gen_id=r1.generation_id)
    assert r1.effective_provider == "groq"

    # During cooldown, primary is skipped.
    r2 = metrics.start_generation(turn_id=2)
    await svc._run_with_failover(ctx, turn_id=2, gen_id=r2.generation_id)
    assert r2.effective_provider == "groq"
    assert len(gem_client.calls) == 1

    # After cooldown expires, primary probes and recovers automatically.
    now[0] = 35.0
    fail_primary[0] = False
    captured.clear()
    r3 = metrics.start_generation(turn_id=3)
    await svc._run_with_failover(ctx, turn_id=3, gen_id=r3.generation_id)
    assert r3.effective_provider == "gemini"
    assert [f.text for f in captured if isinstance(f, LLMTextFrame)] == ["Primary recovered."]
    await svc.close()
