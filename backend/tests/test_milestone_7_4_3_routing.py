"""Milestone 7.4.3 — Knowledge-Intent Routing Redesign, Holdout Eval, Replay & Spoken Grouping."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.rag.retrieval import RetrievalResult, RetrievedChunk
from app.tools.confirmation import SessionToolMemory, detect_beneficiary_from_utterance
from app.tools.spoken import render_spoken_tool_result
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import _PreLLMEventProcessor
from app.voice.routing import RoutingDecision, route_utterance

FIXTURES_DIR = Path(__file__).parent / "fixtures"
DENTAL_TOOLS = {
    "check_appointment_availability",
    "prepare_appointment_booking",
    "cancel_appointment",
}
PROPERTY_TOOLS = {
    "search_properties",
    "get_property_details",
    "check_property_availability",
}


def _run_dataset(filename: str) -> dict[str, object]:
    cases = json.loads((FIXTURES_DIR / filename).read_text(encoding="utf-8"))
    tp = fp = tn = fn = 0
    latencies: list[float] = []
    errors: list[tuple[str, str, str, str]] = []
    for c in cases:
        tools = PROPERTY_TOOLS if c.get("domain") == "real_estate" else DENTAL_TOOLS
        dec = route_utterance(
            c["text"],
            is_final=True,
            has_ready_documents=True,
            enabled_tools=tools,
            has_pending_booking=bool(c.get("has_pending_booking")),
            has_committed_booking=bool(c.get("has_committed_booking")),
            has_recent_slots=bool(c.get("has_recent_slots")),
            has_recent_properties=bool(c.get("has_recent_properties")),
            awaiting_field=c.get("awaiting_field"),
            last_assistant_text=c.get("last_assistant_text", ""),
            agent_name=c.get("agent_name"),
            last_knowledge_subject=c.get("last_knowledge_subject"),
        )
        latencies.append(dec.routing_duration_ms)
        exp = bool(c["expected_rag"])
        got = bool(dec.should_retrieve)
        assert dec.acknowledgement_eligible == (
            got and dec.category in ("knowledge_request", "mixed_knowledge_and_business")
        )
        if exp and got:
            tp += 1
        elif not exp and got:
            fp += 1
            errors.append((c["id"], "FP", c["text"], dec.category))
        elif not exp and not got:
            tn += 1
        else:
            fn += 1
            errors.append((c["id"], "FN", c["text"], dec.category))
    latencies.sort()
    neg = tn + fp
    pos = tp + fn
    return {
        "n": len(cases),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / len(cases),
        "unnecessary_rag_rate": fp / neg if neg else 0.0,
        "missed_rag_rate": fn / pos if pos else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 1.0,
        "recall": tp / (tp + fn) if (tp + fn) else 1.0,
        "p50_ms": latencies[len(latencies) // 2],
        "p95_ms": latencies[int(len(latencies) * 0.95)],
        "errors": errors,
    }


def test_routing_eval_250_meets_all_targets() -> None:
    res = _run_dataset("routing_eval_250.json")
    assert res["n"] >= 250
    assert res["unnecessary_rag_rate"] <= 0.05, res["errors"]
    assert res["fn"] == 0, res["errors"]
    assert res["recall"] >= 0.98, res["errors"]
    assert res["p95_ms"] < 5.0


def test_routing_holdout_75_frozen_meets_all_targets() -> None:
    res = _run_dataset("routing_holdout_75.json")
    assert res["n"] >= 75
    assert res["unnecessary_rag_rate"] <= 0.05, res["errors"]
    assert res["fn"] == 0, res["errors"]
    assert res["recall"] >= 0.98, res["errors"]
    assert res["p95_ms"] < 5.0


def test_ambiguous_request_defaults_to_no_retrieval_and_no_ack() -> None:
    for text in (
        "Actually, one thing.",
        "I wanted to ask.",
        "My friend.",
        "Can you help?",
        "About that.",
        "Something else.",
        "I don't know.",
        "Okay, wait.",
    ):
        dec = route_utterance(text, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
        assert isinstance(dec, RoutingDecision)
        assert dec.should_retrieve is False
        assert dec.requires_retrieval is False
        assert dec.acknowledgement_eligible is False
        assert dec.decision_source == "deterministic_router"


def test_third_party_beneficiary_stt_tolerance_never_invents_name() -> None:
    b1, n1 = detect_beneficiary_from_utterance("My friend asssist is expecting tooth pain.")
    assert b1 == "other"
    assert (n1 or "").lower() != "ashish"

    b2, _ = detect_beneficiary_from_utterance("My friend Asis is expecting tooth pain.")
    assert b2 == "other"

    b3, _ = detect_beneficiary_from_utterance("One of my friends has dental problems.")
    assert b3 == "other"

    b4, _ = detect_beneficiary_from_utterance("My brother having teeth pain.")
    assert b4 == "other"

    b5, _ = detect_beneficiary_from_utterance("Hi there, I'm calling for my friend.")
    assert b5 == "other"


def test_spoken_availability_groups_adjacent_provider_preserving_order() -> None:
    result = {
        "status": "available",
        "date": "Tuesday, 29 December",
        "slots": [
            {"time": "10:00 AM", "provider": "Dr. Priya Nair", "service": "General Consultation"},
            {"time": "2:00 PM", "provider": "Dr. Priya Nair", "service": "General Consultation"},
            {"time": "3:30 PM", "provider": "Dr. Arjun Rao", "service": "General Consultation"},
        ],
    }
    spoken = render_spoken_tool_result("check_appointment_availability", result)
    assert spoken is not None
    assert spoken.count("Dr. Priya Nair") == 1
    assert spoken.count("Dr. Arjun Rao") == 1
    assert spoken.index("10 AM") < spoken.index("2 PM") < spoken.index("3:30 PM")
    assert "10 AM and 2 PM" in spoken


@pytest.mark.asyncio
async def test_replay_exact_failing_session_through_pre_llm_tap() -> None:
    """Replay the 4-turn live session through _PreLLMEventProcessor with mocked retriever."""
    events: list[tuple[str, dict[str, object]]] = []

    class _CapturingMetrics(SessionMetrics):
        def log_event(self, event: str, **kwargs: object) -> None:  # type: ignore[override]
            events.append((event, dict(kwargs)))
            super().log_event(event, **kwargs)

    metrics = _CapturingMetrics(session_id="m743-replay")

    uid = uuid.uuid4()
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    memory = SessionToolMemory(
        session_id="m743-replay",
        user_id=uid,
        organization_id=org_id,
        agent_id=agent_id,
    )
    tool_executor = SimpleNamespace(memory=memory)

    retriever = MagicMock()
    retriever.retrieve = AsyncMock(
        return_value=RetrievalResult(
            status="sufficient",
            chunks=[
                RetrievedChunk(
                    chunk_id="c1",
                    document_id="d1",
                    document_title="Pricing Sheet",
                    content="General consultation fee is INR 500.",
                    page_start=1,
                    page_end=1,
                    section_title="Fees",
                    chunk_type="text",
                    semantic_distance=0.22,
                    fts_rank=0.45,
                    rrf_score=0.03,
                    source_label="S1",
                )
            ],
            semantic_candidates=1,
            fts_candidates=1,
            retrieval_total_ms=12.5,
        )
    )

    context = LLMContext(messages=[{"role": "system", "content": "You are Sarah."}])
    agent_cfg = SimpleNamespace(
        name="Sarah",
        organization_id=str(org_id),
        agent_id=str(agent_id),
    )
    tap = _PreLLMEventProcessor(
        session_id="m743-replay",
        context=context,
        session_metrics=metrics,
        retriever=retriever,
        user_id=uid,
        agent_config=agent_cfg,
        has_ready_documents=True,
        tool_executor=tool_executor,
        enabled_tools=DENTAL_TOOLS,
        rag_ack_enabled=True,
        rag_ack_delay_seconds=0.35,
    )
    pushed: list[object] = []

    async def _fake_push(frame: object, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    tap.push_frame = _fake_push  # type: ignore[method-assign]

    async def _send_user_turn(text: str) -> LLMContextFrame:
        pushed.clear()
        context.set_messages([{"role": "system", "content": "You are Sarah."}, {"role": "user", "content": text}])
        frame = LLMContextFrame(context=context)
        await tap.process_frame(frame, FrameDirection.DOWNSTREAM)
        ctx_frames = [f for f in pushed if isinstance(f, LLMContextFrame)]
        assert len(ctx_frames) == 1
        return ctx_frames[0]

    # Turn 1: Greeting + introduction -> ZERO RAG, ZERO ack.
    await _send_user_turn("Hello Sarah, my name is Tufail Ahmed.")
    assert retriever.retrieve.await_count == 0
    assert memory.caller_name == "Tufail Ahmed"
    routing_ev1 = [e for e in events if e[0] == "routing_decision"][-1][1]
    assert routing_ev1["requires_retrieval"] is False
    assert routing_ev1["retrieval_ack_eligible"] is False
    # Sanitized telemetry must never leak raw transcript or caller name.
    assert "Tufail" not in json.dumps(routing_ev1)

    # Turn 2: Third-party STT-garbled symptom -> ZERO RAG, beneficiary=other, context injected.
    out2 = await _send_user_turn("My friend asssist is expecting tooth pain.")
    assert retriever.retrieve.await_count == 0
    assert memory.beneficiary_candidate == "other"
    assert (memory.patient_candidate or "").lower() != "ashish"
    msgs2 = " ".join(str(m.get("content", "")) for m in out2.context.get_messages())
    assert "Third-party context detected" in msgs2
    routing_ev2 = [e for e in events if e[0] == "routing_decision"][-1][1]
    assert routing_ev2["requires_retrieval"] is False
    assert routing_ev2["retrieval_ack_eligible"] is False

    # Turn 3: Appointment availability -> ZERO RAG, tool_only_query.
    await _send_user_turn("Do you have any appointment for tomorrow?")
    assert retriever.retrieve.await_count == 0
    routing_ev3 = [e for e in events if e[0] == "routing_decision"][-1][1]
    assert routing_ev3["intent_category"] == "business_tool_request"
    assert routing_ev3["retrieval_skip_reason"] == "tool_only_query"
    assert routing_ev3["requires_business_tool"] is True

    # Turn 4: Consultation price -> EXACTLY 1 RAG call, ack eligible, grounded context injected.
    out4 = await _send_user_turn("How much does the consultation cost?")
    assert retriever.retrieve.await_count == 1
    msgs4 = " ".join(str(m.get("content", "")) for m in out4.context.get_messages())
    assert "INR 500" in msgs4
    routing_ev4 = [e for e in events if e[0] == "routing_decision"][-1][1]
    assert routing_ev4["intent_category"] == "knowledge_request"
    assert routing_ev4["requires_retrieval"] is True
    assert routing_ev4["retrieval_ack_eligible"] is True
