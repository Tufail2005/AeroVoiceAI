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


def test_session_state_block_omits_empty_fields_and_preserves_turn1_ceiling() -> None:
    """Empty/unset runtime state emits nothing so Turn 1 prompt size stays unchanged."""
    from app.tools.confirmation import SessionToolMemory
    from app.voice.pipeline import build_session_state_block

    empty_mem = SessionToolMemory(
        session_id="s-empty",
        user_id="u1",
        organization_id="o1",
        agent_id="a1",
    )
    assert build_session_state_block(empty_mem) == ""
    assert build_session_state_block(None, caller_name="   ", patient_name="") == ""

    composed = compose_system_prompt(
        _sample_agent(),
        enabled_tools=DENTAL_TOOLS,
        timezone_name="Asia/Kolkata",
    )
    tools_json = _serialize_tools(DENTAL_TOOLS)
    state_block = build_session_state_block(empty_mem)
    effective = f"{composed}\n\n{state_block}" if state_block else composed
    assert effective == composed
    assert len(effective) <= 2600
    assert len(tools_json) <= 3000
    assert len(effective) + len(tools_json) <= 5500

    # Partial state includes only set fields and keeps caller_name distinct from patient_name.
    partial = build_session_state_block(
        None,
        caller_name="Mustak",
        patient_name="Tufail",
        active_booking_ref="1001",
    )
    assert partial == (
        "[SESSION STATE]\n"
        "caller_name: Mustak\n"
        "patient_name: Tufail\n"
        "active_booking_ref: 1001"
    )
    assert "service:" not in partial
    assert "preferred_date:" not in partial
    assert "selected_slot:" not in partial


def test_rolling_window_retains_pinned_session_state_and_tool_integrity() -> None:
    """14+ message call trims to the recent window without losing names, ref, or tool pairs."""
    from types import SimpleNamespace
    from pipecat.processors.aggregators.llm_context import LLMContext
    from app.tools.confirmation import SessionToolMemory
    from app.voice.metrics import SessionMetrics
    from app.voice.pipeline import (
        MAX_HISTORY_MESSAGES,
        _PreLLMEventProcessor,
        extract_caller_name,
        trim_conversation_context,
    )

    assert 6 <= MAX_HISTORY_MESSAGES <= 8
    assert extract_caller_name("Hi, my name is Mustak calling about a visit.") == "Mustak"
    assert extract_caller_name("I'm looking for prices.") is None

    mem = SessionToolMemory(
        session_id="s-roll",
        user_id="u1",
        organization_id="o1",
        agent_id="a1",
    )
    mem.record_session_booking(
        {
            "booking_reference": "1001",
            "slot_id": "slot_20270105_1000_priya",
            "patient_name": "Tufail",
            "doctor": "Dr. Priya Nair",
            "service": "Dental cleaning",
            "date": "2027-01-05",
            "start_time": "10:00 AM",
            "end_time": "11:00 AM",
        }
    )

    # 14 non-system messages; index 6 from start (len-8) lands directly on a tool result.
    messages = [
        {"role": "system", "content": compose_system_prompt(_sample_agent(), enabled_tools=DENTAL_TOOLS)},
        {"role": "user", "content": "Hi, my name is Mustak."},
        {"role": "assistant", "content": "Hello Mustak! How can I help?"},
        {"role": "user", "content": "Book dental cleaning for Tufail."},
        {"role": "assistant", "content": "Checking slots for Tufail."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc_book_1", "type": "function", "function": {"name": "book_appointment", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc_book_1",
            "name": "book_appointment",
            "content": json.dumps({"status": "booked", "booking_reference": "1001"}),
        },
        {"role": "assistant", "content": "Booked for Tufail. Reference 1001."},
        {"role": "user", "content": "Where is the clinic?"},
        {"role": "assistant", "content": "Maple Court, Indiranagar."},
        {"role": "user", "content": "Is parking free?"},
        {"role": "assistant", "content": "Two visitor spaces are behind the building."},
        {"role": "user", "content": "Should I bring ID?"},
        {"role": "assistant", "content": "Yes, bring a photo ID."},
        {"role": "user", "content": "Thanks, what was my booking reference again?"},
    ]
    ctx = LLMContext(messages=messages)
    proc = _PreLLMEventProcessor(
        session_id="s-roll",
        session_metrics=SessionMetrics(session_id="s-roll"),
        context=ctx,
        tool_executor=SimpleNamespace(memory=mem),
    )

    # Capture caller name from Turn 1 before it rolls off, then refresh + trim on Turn 14+.
    proc._refresh_session_state_system_note(ctx, user_text="Hi, my name is Mustak.")
    proc._refresh_session_state_system_note(ctx, user_text="Thanks, what was my booking reference again?")
    trim_conversation_context(ctx)

    trimmed = list(ctx.get_messages())
    sys_content = str(trimmed[0]["content"])
    non_sys = trimmed[1:]

    # Older raw turn rolled off, but pinned [SESSION STATE] retains all key facts.
    assert not any("my name is Mustak" in str(m.get("content") or "") for m in non_sys)
    assert "[SESSION STATE]" in sys_content
    assert "caller_name: Mustak" in sys_content
    assert "patient_name: Tufail" in sys_content
    assert "service: Dental cleaning" in sys_content
    assert "preferred_date: 2027-01-05" in sys_content
    assert "selected_slot: slot_20270105_1000_priya (10:00 AM)" in sys_content
    assert "active_booking_ref: 1001" in sys_content
    assert sys_content.count("[SESSION STATE]") == 1

    # No orphan tool messages and every tool_call_id matches its assistant tool_calls entry.
    assert non_sys[0]["role"] != "tool"
    struct = describe_messages_structure(trimmed)
    assert struct["tool_call_ids_matched"] is True


def test_extract_patient_name_and_rolling_window_pinning() -> None:
    """Third-party patient names stay distinct from caller_name and pinned past the 8-msg window."""
    from pipecat.processors.aggregators.llm_context import LLMContext
    from app.voice.metrics import SessionMetrics
    from app.voice.pipeline import (
        _PreLLMEventProcessor,
        extract_caller_name,
        extract_patient_name,
        trim_conversation_context,
    )

    assert extract_caller_name("Hello Sarah, my name is Tufail Ahmed.") == "Tufail Ahmed"
    assert extract_patient_name("Hello Sarah, my name is Tufail Ahmed.") is None
    assert extract_patient_name("My friend Mustaq is experiencing toothache.") == "Mustaq"
    assert extract_patient_name("For my friend Mustaq Ahmed.") == "Mustaq Ahmed"
    assert extract_patient_name("Appointment for my sister Priya Nair tomorrow.") == "Priya Nair"
    assert extract_patient_name("Booking for Rohan Verma.") == "Rohan Verma"
    assert extract_patient_name("my friend's name is Mustaq Ahmed") == "Mustaq Ahmed"

    # Placeholders / stop words must return None.
    assert extract_patient_name("My friend is experiencing toothache.") is None
    assert extract_patient_name("Book for him.") is None
    assert extract_patient_name("Booking for myself.") is None
    assert extract_patient_name("Appointment for tomorrow.") is None
    assert extract_patient_name("For my brother who has pain.") is None
    assert extract_patient_name("Book for a friend.") is None

    # End-to-end pinning across 12 non-system messages (rolling past MAX_HISTORY_MESSAGES = 8).
    messages = [
        {"role": "system", "content": compose_system_prompt(_sample_agent(), enabled_tools=DENTAL_TOOLS)},
        {"role": "user", "content": "Hello Sarah, my name is Tufail Ahmed."},
        {"role": "assistant", "content": "Hello Tufail! How can I help?"},
        {"role": "user", "content": "My friend Mustaq is experiencing toothache."},
        {"role": "assistant", "content": "I can check slots for Mustaq."},
        {"role": "user", "content": "Where is the clinic?"},
        {"role": "assistant", "content": "Maple Court, Indiranagar."},
        {"role": "user", "content": "What are your hours?"},
        {"role": "assistant", "content": "Open 9 AM to 6 PM."},
        {"role": "user", "content": "Is parking available?"},
        {"role": "assistant", "content": "Yes, visitor spaces behind the building."},
        {"role": "user", "content": "Do you take cards?"},
        {"role": "assistant", "content": "Yes, cards and UPI."},
        {"role": "user", "content": "Can you book a slot for him?"},
    ]
    ctx = LLMContext(messages=messages)
    proc = _PreLLMEventProcessor(
        session_id="s-pat",
        session_metrics=SessionMetrics(session_id="s-pat"),
        context=ctx,
    )

    proc._refresh_session_state_system_note(ctx, user_text="Hello Sarah, my name is Tufail Ahmed.")
    proc._refresh_session_state_system_note(ctx, user_text="My friend Mustaq is experiencing toothache.")
    proc._refresh_session_state_system_note(ctx, user_text="Can you book a slot for him?")
    trim_conversation_context(ctx)

    trimmed = list(ctx.get_messages())
    sys_content = str(trimmed[0]["content"])
    non_sys = trimmed[1:]

    assert not any("Mustaq" in str(m.get("content") or "") for m in non_sys)
    assert "[SESSION STATE]" in sys_content
    assert "caller_name: Tufail Ahmed" in sys_content
    assert "patient_name: Mustaq" in sys_content

    # Explicit fuller-name update and explicit correction both overwrite the pinned value.
    proc._refresh_session_state_system_note(ctx, user_text="His booking is for Mustaq Ahmed.")
    assert proc._patient_name == "Mustaq Ahmed"
    assert "patient_name: Mustaq Ahmed" in str(ctx.get_messages()[0]["content"])
    assert "caller_name: Tufail Ahmed" in str(ctx.get_messages()[0]["content"])
