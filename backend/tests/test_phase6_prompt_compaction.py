"""Focused offline tests for Phase 6: prompt, tool schema, and context compaction."""

from __future__ import annotations

import json

import pytest

from app.tools.registry import build_pipecat_tools_schema
from app.voice.agent_config import AgentConfig
from app.voice.llm_provider import (
    compact_historical_knowledge_results,
    describe_messages_structure,
    sanitize_messages_for_provider,
)
from app.voice.pipeline import PLATFORM_VOICE_INSTRUCTIONS, compose_system_prompt

DENTAL_TOOLS = {
    "search_knowledge",
    "check_appointment_availability",
    "book_appointment",
    "cancel_appointment",
}


def _sample_agent() -> AgentConfig:
    return AgentConfig(
        agent_id="a1",
        organization_id="o1",
        name="Dental Clinic Receptionist",
        system_prompt="You are a helpful dental clinic receptionist.",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )


def _serialize_tools(enabled: set[str]) -> str:
    schema = build_pipecat_tools_schema(enabled)
    assert schema is not None
    serialized = [
        {
            "type": "function",
            "function": {
                "name": s.name,
                "description": s.description,
                "parameters": {
                    "type": "object",
                    "properties": s.properties,
                    "required": s.required,
                },
            },
        }
        for s in schema.standard_tools
    ]
    return json.dumps(serialized)


def test_turn1_prompt_and_tool_schema_size_ceilings() -> None:
    """Compacted system prompt + 4 dental tool schemas stay well below Turn 1 baseline."""
    composed = compose_system_prompt(
        _sample_agent(),
        enabled_tools=DENTAL_TOOLS,
        timezone_name="Asia/Kolkata",
    )
    tools_json = _serialize_tools(DENTAL_TOOLS)

    # Pre-Phase-6 baselines: PLATFORM=1916, composed=4951, tools=4706, total=9657.
    assert len(PLATFORM_VOICE_INSTRUCTIONS) <= 850
    assert len(composed) <= 2600
    assert len(tools_json) <= 3000
    assert len(composed) + len(tools_json) <= 5500


def test_phase3_and_phase4_behavioral_rules_preserved() -> None:
    """Every required voice, RAG, identity, slot, and transaction rule remains present."""
    composed = compose_system_prompt(
        _sample_agent(),
        enabled_tools=DENTAL_TOOLS,
        timezone_name="Asia/Kolkata",
    )
    low = composed.lower()

    # Spoken voice & style
    assert "spoken english" in low
    assert "markdown" in low
    assert "contractions" in low

    # Exact patient name & third-party booking rules
    assert "patient_name" in low
    assert "never inherit/merge surnames" in low
    assert "someone else" in low
    assert "ask for the patient's name first" in low
    assert "never substitute the caller's name" in low

    # Multi-slot clarification & no optional phone prompt
    assert "multiple slots" in low
    assert "never pick the first" in low
    assert "exact identifiers" in low
    assert "phone number" in low

    # RAG completeness & fresh availability
    assert "search_knowledge" in low
    assert "multi-part" in low
    assert "never answer clinic hours" in low
    assert "check_appointment_availability" in low
    assert "never repeat previously listed slots" in low
    assert "cancellation" in low
    assert "never ask the caller to read it out" in low

    # No fabricated booking claims & backend approval summary
    assert "prepare" in low
    assert "approval summary" in low
    assert "summary_verified=true" in low
    assert "never claim a booking/cancellation succeeded" in low

    # Tool schema constraints
    schema = build_pipecat_tools_schema(DENTAL_TOOLS)
    assert schema is not None
    by_name = {s.name: s for s in schema.standard_tools}
    assert set(by_name.keys()) == DENTAL_TOOLS
    assert "prices" in by_name["search_knowledge"].description.lower()
    assert "opening hours" in by_name["search_knowledge"].description.lower()
    assert "symptom" in by_name["check_appointment_availability"].description.lower()
    assert list(by_name["book_appointment"].required) == ["slot_id", "patient_name"]
    assert "someone else" in by_name["book_appointment"].properties["patient_name"]["description"].lower()


@pytest.mark.parametrize("provider", ["cloudflare", "groq", "gemini"])
def test_stale_knowledge_compacted_while_current_and_booking_tools_preserved(provider: str) -> None:
    """Older search_knowledge chunks compact cleanly across all 3 providers without breaking links."""
    old_rag_payload = json.dumps(
        {
            "status": "found",
            "evidence_sufficient": True,
            "evidence_status": "sufficient",
            "evidence": [
                {"text": "Consultation fee is 500 INR. " * 40, "source": "clinic.pdf", "page": 1},
            ],
            "sources": [
                {
                    "source_id": "s1",
                    "document_id": "d1",
                    "document_title": "clinic.pdf",
                    "page_start": 1,
                    "excerpt": "Consultation fee is 500 INR. " * 8,
                }
            ],
            "summary": "1 evidence excerpt(s)",
        }
    )
    avail_payload = json.dumps(
        {
            "status": "available",
            "slots": [{"slot_id": "slot_20270102_1700_priya", "doctor": "Dr. Priya", "time": "5:00 PM"}],
        }
    )
    book_payload = json.dumps(
        {
            "status": "booked",
            "booking_reference": "BK-9012",
            "slot_id": "slot_20270102_1700_priya",
            "patient_name": "Rohan Verma",
        }
    )
    current_rag_payload = json.dumps(
        {
            "status": "found",
            "evidence_sufficient": True,
            "evidence_status": "sufficient",
            "evidence": [{"text": "Root canal starts at 6000 INR.", "source": "clinic.pdf", "page": 3}],
            "sources": [{"source_id": "s3", "document_id": "d1", "document_title": "clinic.pdf", "page_start": 3}],
            "summary": "1 evidence excerpt(s)",
        }
    )

    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "How much is a consultation?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc_rag_old", "type": "function", "function": {"name": "search_knowledge", "arguments": '{"query":"consultation fee"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc_rag_old", "name": "search_knowledge", "content": old_rag_payload},
        {"role": "assistant", "content": "A consultation is 500 rupees."},
        {"role": "user", "content": "Any slot tomorrow?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc_avail", "type": "function", "function": {"name": "check_appointment_availability", "arguments": '{"date":"tomorrow"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc_avail", "name": "check_appointment_availability", "content": avail_payload},
        {"role": "assistant", "content": "Dr. Priya is free at 5 PM tomorrow."},
        {"role": "user", "content": "Book it for Rohan Verma."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc_book", "type": "function", "function": {"name": "book_appointment", "arguments": '{"slot_id":"slot_20270102_1700_priya","patient_name":"Rohan Verma"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc_book", "name": "book_appointment", "content": book_payload},
        {"role": "assistant", "content": "Booked for Rohan Verma under BK-9012."},
        {"role": "user", "content": "How much is a root canal?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc_rag_cur", "type": "function", "function": {"name": "search_knowledge", "arguments": '{"query":"root canal cost"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc_rag_cur", "name": "search_knowledge", "content": current_rag_payload},
    ]

    sigs = {
        "tc_rag_old": "sig_1",
        "tc_avail": "sig_2",
        "tc_book": "sig_3",
        "tc_rag_cur": "sig_4",
    }
    sanitized, diag = sanitize_messages_for_provider(
        messages,
        provider=provider,
        thought_signatures=sigs,
    )

    assert diag["knowledge_results_compacted"] == 1
    struct = describe_messages_structure(sanitized)
    assert struct["tool_call_ids_matched"] is True

    by_tc_id = {m["tool_call_id"]: m for m in sanitized if m.get("role") == "tool"}

    old_rag = json.loads(by_tc_id["tc_rag_old"]["content"])
    assert old_rag["status"] == "omitted"
    assert old_rag["compacted"] is True
    assert old_rag["evidence"] == []
    assert "sources" not in old_rag
    assert "evidence cleared" in old_rag["note"].lower()
    assert "call search_knowledge again" in old_rag["note"].lower()
    assert len(by_tc_id["tc_rag_old"]["content"]) < len(old_rag_payload) // 4

    # Non-knowledge tool results stay completely intact.
    assert json.loads(by_tc_id["tc_avail"]["content"]) == json.loads(avail_payload)
    assert json.loads(by_tc_id["tc_book"]["content"]) == json.loads(book_payload)

    # Current/trailing search_knowledge turn stays completely intact.
    cur_rag = json.loads(by_tc_id["tc_rag_cur"]["content"])
    assert cur_rag.get("compacted") is not True
    assert cur_rag["evidence"][0]["text"] == "Root canal starts at 6000 INR."
    assert len(cur_rag["sources"]) == 1


def test_compact_helper_handles_sources_only_old_knowledge_payload() -> None:
    """Older search_knowledge payload with bulky sources even if evidence is empty still compacts."""
    sources_only = json.dumps(
        {
            "status": "found",
            "evidence_sufficient": True,
            "evidence_status": "sufficient",
            "evidence": [],
            "sources": [{"source_id": "s1", "excerpt": "Long excerpt " * 20}],
            "summary": "1 source",
        }
    )
    messages = [
        {"role": "user", "content": "Hours?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_knowledge", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "search_knowledge", "content": sources_only},
        {"role": "assistant", "content": "Open 9 AM to 6 PM."},
    ]
    compacted, count = compact_historical_knowledge_results(messages)
    assert count == 1
    parsed = json.loads(compacted[2]["content"])
    assert parsed["compacted"] is True
    assert "sources" not in parsed
