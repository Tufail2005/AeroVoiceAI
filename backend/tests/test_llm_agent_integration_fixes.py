"""Focused integration tests for LLM-driven voice agent fixes."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContext

from app.rag.retrieval import RetrievalResult, RetrievedChunk
from app.tools.appointment_simulator import AppointmentSimulator
from app.tools.confirmation import SessionToolMemory
from app.tools.execution import ToolExecutor
from app.tools.registry import build_pipecat_tools_schema, normalize_enabled_tools
from app.tools.schemas import get_business_tz
from app.voice.agent_config import AgentConfig
from app.voice.llm_provider import LLMTarget, ResilientLLMService
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    MAX_HISTORY_MESSAGES,
    _OutboundEventProcessor,
    compose_system_prompt,
    trim_conversation_context,
)


def _make_ids() -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    return uuid.uuid4(), uuid.uuid4(), uuid.uuid4()


def test_search_knowledge_exposed_without_agent_tools_row() -> None:
    """Older agents with ready documents expose search_knowledge even with no DB tool rows."""
    effective = normalize_enabled_tools(set(), has_ready_documents=True)
    assert "search_knowledge" in effective


def test_outbound_tool_schemas_simplified_and_phone_removed() -> None:
    enabled = {
        "search_knowledge",
        "check_appointment_availability",
        "book_appointment",
        "cancel_appointment",
    }
    tools_schema = build_pipecat_tools_schema(enabled)
    assert tools_schema is not None
    by_name = {t.name: t for t in tools_schema.standard_tools}
    assert set(by_name.keys()) == enabled

    book = by_name["book_appointment"]
    assert list(book.required) == ["slot_id", "patient_name"]
    assert "patient_phone" not in book.properties

    sk = by_name["search_knowledge"]
    assert "prices" in sk.description.lower()
    assert "opening hours" in sk.description.lower()

    avail = by_name["check_appointment_availability"]
    assert "symptom" in avail.description.lower()


@pytest.mark.asyncio
async def test_outbound_request_preserves_history_tools_and_slot_ids_for_cloudflare() -> None:
    """Verify full production path: LLMContext -> trim -> OpenAILLMAdapter -> ResilientLLMService."""
    agent_cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Dental Receptionist",
        system_prompt="You help callers check availability and book appointments.",
        greeting_message="Hello!",
        voice_id="aura-2-vesta-en",
    )
    enabled = {
        "search_knowledge",
        "check_appointment_availability",
        "book_appointment",
        "cancel_appointment",
    }
    sys_prompt = compose_system_prompt(agent_cfg, enabled_tools=enabled, timezone_name="Asia/Kolkata")
    assert "phone number" in sys_prompt.lower()
    assert "search_knowledge" in sys_prompt
    assert "exact identifiers" in sys_prompt.lower()

    slot_id = "slot_20261230_1400_ar"
    context = LLMContext(
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Hi, my name is Tufail Ahmed."},
            {"role": "assistant", "content": "Hi Tufail, how can I help?"},
            {"role": "user", "content": "My younger brother has a toothache. His name is Abhishek Sharma."},
            {"role": "assistant", "content": "I'm sorry to hear that. Would you like a general consultation?"},
            {"role": "user", "content": "Yes, general consultation tomorrow afternoon."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_avail_1",
                        "type": "function",
                        "function": {
                            "name": "check_appointment_availability",
                            "arguments": json.dumps({"service": "General consultation", "period": "afternoon"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_avail_1",
                "content": json.dumps(
                    {
                        "status": "available",
                        "slots": [
                            {
                                "slot_id": slot_id,
                                "date": "2026-12-30",
                                "start_time": "2:00 PM",
                                "doctor": "Dr. Arjun Rao",
                                "service": "General consultation",
                            }
                        ],
                    }
                ),
            },
            {"role": "assistant", "content": "We have a general consultation at 2 PM with Dr. Arjun Rao."},
            {"role": "user", "content": "I'll take that appointment."},
        ],
        tools=build_pipecat_tools_schema(enabled),
    )

    assert MAX_HISTORY_MESSAGES >= 20
    trim_conversation_context(context, max_history_messages=MAX_HISTORY_MESSAGES)

    adapter = OpenAILLMAdapter()
    inv = await adapter.get_llm_invocation_params(
        context,
        system_instruction=None,
        convert_developer_to_user=False,
    )

    target = LLMTarget(
        provider="cloudflare",
        model="@cf/daily-co/phonellm-mini-alpha-2",
        base_url="https://api.cloudflare.com/client/v4/accounts/acct/ai/v1",
        api_key="test-token",
    )
    llm = ResilientLLMService(
        targets=[target],
        session_id="sess-test",
        session_metrics=SessionMetrics(session_id="sess-test"),
    )
    params = llm._build_params(target, inv)
    msgs = params["messages"]

    # System prompt, caller/patient history, tool call, tool result, and slot_id are all preserved.
    assert msgs[0]["role"] == "system"
    joined = json.dumps(msgs)
    assert "Tufail Ahmed" in joined
    assert "Abhishek Sharma" in joined
    assert "General consultation" in joined
    assert slot_id in joined
    assert "call_avail_1" in joined

    tc_msg = next(m for m in msgs if m.get("role") == "assistant" and m.get("tool_calls"))
    tr_msg = next(m for m in msgs if m.get("role") == "tool")
    assert tc_msg["tool_calls"][0]["id"] == tr_msg["tool_call_id"]

    tool_names = [t["function"]["name"] for t in params["tools"]]
    assert set(tool_names) == enabled


@pytest.mark.asyncio
async def test_search_knowledge_matches_real_retriever_signature_and_emits_frontend_card() -> None:
    """Ensure search_knowledge calls HybridRetriever.retrieve without unexpected kwargs and emits valid WS card."""
    u_id, o_id, a_id = _make_ids()
    doc_id = str(uuid.uuid4())
    chunk = RetrievedChunk(
        chunk_id=str(uuid.uuid4()),
        document_id=doc_id,
        document_title="Dental Fees",
        content="General consultation fee is 500 INR.",
        page_start=1,
        page_end=1,
        section_title="Consultation",
        chunk_type="text",
        rrf_score=0.032,
        source_label="S1",
    )

    class StrictRetriever:
        def __init__(self) -> None:
            self.called_kwargs: dict | None = None

        async def retrieve(
            self,
            *,
            user_id: uuid.UUID,
            organization_id: uuid.UUID,
            agent_id: uuid.UUID,
            query: str,
            mode: str = "hybrid",
            precomputed_query_vector: list[float] | None = None,
        ) -> RetrievalResult:
            self.called_kwargs = {
                "user_id": user_id,
                "organization_id": organization_id,
                "agent_id": agent_id,
                "query": query,
            }
            return RetrievalResult(status="sufficient", chunks=[chunk])

    retriever = StrictRetriever()
    emitted: list[dict] = []

    async def _emit(evt: dict) -> None:
        emitted.append(evt)

    mem = SessionToolMemory(
        session_id="sess-k",
        user_id=str(u_id),
        organization_id=str(o_id),
        agent_id=str(a_id),
    )
    executor = ToolExecutor(
        db=None,
        user_id=u_id,
        organization_id=o_id,
        agent_id=a_id,
        enabled_tools={"search_knowledge"},
        memory=mem,
        retriever=retriever,
        has_ready_documents=True,
        emit_event=_emit,
    )

    result = await executor.execute_llm_tool(
        tool_name="search_knowledge",
        tool_call_id="call_k1",
        raw_arguments={"query": "consultation fee"},
        turn_id=4,
        generation_id=12,
    )
    assert result["status"] == "found"
    assert result["evidence_sufficient"] is True
    assert retriever.called_kwargs is not None
    assert retriever.called_kwargs["organization_id"] == o_id
    assert retriever.called_kwargs["agent_id"] == a_id

    ks_events = [e for e in emitted if e["type"] == "knowledge_sources"]
    assert len(ks_events) == 1
    evt = ks_events[0]
    assert evt["generation_id"] == 12
    assert evt["turn_id"] == 4
    assert evt["evidence_status"] == "sufficient"
    assert evt["source_count"] == 1
    src = evt["sources"][0]
    assert src["document_id"] == doc_id
    assert src["document_title"] == "Dental Fees"
    assert src["page_start"] == 1
    assert "500 INR" in src["excerpt"]


@pytest.mark.asyncio
async def test_search_knowledge_missing_evidence_returns_honest_status() -> None:
    u_id, o_id, a_id = _make_ids()
    retriever = type(
        "EmptyRetriever",
        (),
        {"retrieve": AsyncMock(return_value=RetrievalResult(status="insufficient", chunks=[]))},
    )()
    emitted: list[dict] = []

    async def _emit(evt: dict) -> None:
        emitted.append(evt)

    mem = SessionToolMemory(
        session_id="sess-empty",
        user_id=str(u_id),
        organization_id=str(o_id),
        agent_id=str(a_id),
    )
    executor = ToolExecutor(
        db=None,
        user_id=u_id,
        organization_id=o_id,
        agent_id=a_id,
        enabled_tools={"search_knowledge"},
        memory=mem,
        retriever=retriever,
        has_ready_documents=True,
        emit_event=_emit,
    )
    res = await executor.execute_llm_tool(
        tool_name="search_knowledge",
        tool_call_id="call_k_empty",
        raw_arguments={"query": "parking fee"},
        turn_id=5,
        generation_id=14,
    )
    assert res["status"] == "no_relevant_evidence"
    assert res["evidence_sufficient"] is False
    ks = [e for e in emitted if e["type"] == "knowledge_sources"]
    assert len(ks) == 1
    assert ks[0]["evidence_status"] == "insufficient"
    assert ks[0]["generation_id"] == 14


@pytest.mark.asyncio
async def test_slot_not_found_returns_valid_offered_slots_without_fallback() -> None:
    u_id, o_id, a_id = _make_ids()
    sim = AppointmentSimulator()
    mem = SessionToolMemory(
        session_id="sess-slot",
        user_id=str(u_id),
        organization_id=str(o_id),
        agent_id=str(a_id),
    )
    executor = ToolExecutor(
        db=None,
        user_id=u_id,
        organization_id=o_id,
        agent_id=a_id,
        enabled_tools={"check_appointment_availability", "book_appointment"},
        memory=mem,
        appointment_simulator=sim,
        timezone_name="Asia/Kolkata",
    )
    avail = await executor.execute_llm_tool(
        tool_name="check_appointment_availability",
        tool_call_id="call_a1",
        raw_arguments={"service": "General consultation"},
        turn_id=1,
    )
    assert avail["status"] == "available"
    real_slot_id = avail["slots"][0]["slot_id"]

    bad = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="call_b_bad",
        raw_arguments={"slot_id": "wrong_id", "patient_name": "Abhishek Sharma"},
        turn_id=2,
    )
    assert bad["status"] == "slot_not_found"
    assert any(s["slot_id"] == real_slot_id for s in bad["valid_slots"])
    assert executor.memory.active_confirmation() is None

    # Exact returned slot_id succeeds without phone number.
    good = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="call_b_good",
        raw_arguments={"slot_id": real_slot_id, "patient_name": "Abhishek Sharma"},
        turn_id=3,
    )
    assert good["status"] == "confirmation_required"
    assert good["confirmation"]["slot_id"] == real_slot_id
    assert good["confirmation"]["patient_phone"] is None


def test_blocked_approval_replacement_is_bounded_and_not_old_loop_phrase() -> None:
    metrics = SessionMetrics(session_id="sess-guard")
    ctx = LLMContext(messages=[{"role": "system", "content": "sys"}])
    u_id, o_id, a_id = _make_ids()
    mem = SessionToolMemory(
        session_id="sess-guard",
        user_id=str(u_id),
        organization_id=str(o_id),
        agent_id=str(a_id),
    )
    mem.record_offered_slots(
        [
            {
                "slot_id": "slot_20261230_1400_ar",
                "date": "2026-12-30",
                "start_time": "2:00 PM",
                "end_time": "3:00 PM",
                "doctor": "Dr. Arjun Rao",
                "service": "General consultation",
            }
        ]
    )
    executor = ToolExecutor(
        db=None,
        user_id=u_id,
        organization_id=o_id,
        agent_id=a_id,
        enabled_tools={"check_appointment_availability", "book_appointment"},
        memory=mem,
    )
    proc = _OutboundEventProcessor(
        session_id="sess-guard",
        session_metrics=metrics,
        context=ctx,
        tool_executor=executor,
    )
    first = proc._replacement_for_blocked_approval()
    second = proc._replacement_for_blocked_approval()
    assert first == "I haven't booked that appointment yet."
    assert second == "I haven't booked that appointment yet."
