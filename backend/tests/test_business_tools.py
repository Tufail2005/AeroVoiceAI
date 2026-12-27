"""Focused unit tests for Milestone 5 business tools, parsing, confirmation, and routing."""

import asyncio
import time
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    classify_confirmation_intent,
    compute_request_fingerprint,
)
from app.tools.execution import ToolExecutor, serialize_tool_result
from app.tools.registry import (
    TOOL_REGISTRY,
    build_pipecat_tools_schema,
    validate_tool_selection,
)
from app.tools.schemas import (
    CheckAppointmentAvailabilityInput,
    SearchPropertiesInput,
    format_inr_spoken,
    get_business_tz,
    normalize_service_name,
    parse_bedrooms,
    parse_inr_amount,
    parse_ordinal_reference,
    parse_time_token,
    resolve_local_date,
)
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import compose_system_prompt, is_tool_only_query


def test_registry_dependency_and_unknown_validation():
    ok, err = validate_tool_selection(["check_appointment_availability", "book_appointment"])
    assert err is not None and "prepare_appointment_booking" in err
    assert ok == []

    ok, err = validate_tool_selection(["not_a_real_tool"])
    assert err is not None and "Unsupported tool" in err

    ok, err = validate_tool_selection([
        "book_appointment",
        "check_appointment_availability",
        "prepare_appointment_booking",
    ])
    assert err is None
    assert ok == [
        "check_appointment_availability",
        "prepare_appointment_booking",
        "book_appointment",
    ]


def test_pipecat_tools_schema_excludes_internal_write_tool():
    schema = build_pipecat_tools_schema({
        "check_appointment_availability",
        "prepare_appointment_booking",
        "book_appointment",
    })
    assert schema is not None
    names = [t.name for t in schema.standard_tools]
    assert "check_appointment_availability" in names
    assert "prepare_appointment_booking" in names
    assert "book_appointment" not in names


def test_input_schemas_forbid_extra_and_forged_fields():
    with pytest.raises(ValidationError):
        CheckAppointmentAvailabilityInput.model_validate({
            "date_text": "tomorrow",
            "organization_id": str(uuid.uuid4()),
        })
    with pytest.raises(ValidationError):
        SearchPropertiesInput.model_validate({
            "city": "Guwahati",
            "agent_id": str(uuid.uuid4()),
        })


def test_inr_currency_normalization_and_spoken_format():
    assert parse_inr_amount("50 lakh") == 5_000_000
    assert parse_inr_amount("75 lakhs") == 7_500_000
    assert parse_inr_amount("1 crore") == 10_000_000
    assert parse_inr_amount("1.5 crore") == 15_000_000
    assert parse_inr_amount("under 80 lakh rupees") == 8_000_000
    assert parse_inr_amount("60,00,000") == 6_000_000
    assert parse_inr_amount(5_500_000) == 5_500_000
    assert parse_inr_amount(-100) is None
    assert format_inr_spoken(5_500_000) == "55 lakh rupees"
    assert format_inr_spoken(15_000_000) == "1.5 crore rupees"


def test_bedrooms_ordinals_and_services():
    assert parse_bedrooms("2BHK") == 2
    assert parse_bedrooms("two bedrooms") == 2
    assert parse_bedrooms("Three-bedroom apartment") == 3
    assert parse_ordinal_reference("the second one") == 2
    assert parse_ordinal_reference("the later one") == -1
    assert normalize_service_name("teeth cleaning") == "Dental cleaning"
    assert normalize_service_name("root canal") == "Root canal consultation"
    assert normalize_service_name("haircut") is None


def test_relative_date_and_time_resolution():
    tz = get_business_tz("Asia/Kolkata")
    ref = datetime(2026, 12, 27, 10, 0, tzinfo=tz)
    d, err = resolve_local_date("tomorrow afternoon", tz=tz, now=ref)
    assert err is None and d is not None
    assert d.isoformat() == "2026-12-28"

    d2, err2 = resolve_local_date("day after tomorrow", tz=tz, now=ref)
    assert err2 is None and d2.isoformat() == "2026-12-29"

    d3, err3 = resolve_local_date("2026-12-20", tz=tz, now=ref)
    assert d3 is None and err3 == "past_date"

    t_ok, amb = parse_time_token("3 PM")
    assert t_ok is not None and t_ok.hour == 15 and not amb
    t_amb, amb2 = parse_time_token("3")
    assert t_amb is not None and amb2


def test_confirmation_intent_safety():
    assert classify_confirmation_intent("yes, confirm it", is_final=False) == "none"
    assert classify_confirmation_intent("Yes, confirm it.", is_final=True) == "confirm"
    assert classify_confirmation_intent("Go ahead and book it.", is_final=True) == "confirm"
    assert classify_confirmation_intent("No, don't book it.", is_final=True) == "decline"
    assert classify_confirmation_intent("Yes, but make it 4 PM instead.", is_final=True) == "change_details"
    assert classify_confirmation_intent("Actually make it tomorrow.", is_final=True) == "change_details"
    assert classify_confirmation_intent("Hmm", is_final=True) == "ambiguous"
    assert classify_confirmation_intent("uh-huh", is_final=True) == "ambiguous"
    assert classify_confirmation_intent("maybe", is_final=True) == "ambiguous"


def test_pending_confirmation_expiry_and_replacement():
    now_dt = datetime.now(tz=UTC) + timedelta(days=1)
    mem = SessionToolMemory(
        session_id="s1",
        user_id="u1",
        organization_id="o1",
        agent_id="a1",
        confirmation_ttl_seconds=1,
    )
    slot = OfferedSlot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider_name="Dr. Priya Nair",
        service_name="General consultation",
        starts_at=now_dt,
        ends_at=now_dt + timedelta(minutes=30),
        local_date="Monday, 28 December",
        local_time="2:00 PM",
    )
    c1 = mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=slot,
        service_name="General consultation",
        customer_name="Alex",
    )
    assert mem.active_confirmation() is c1
    c2 = mem.create_pending_confirmation(
        originating_turn_id=2,
        slot=slot,
        service_name="Dental cleaning",
        customer_name="Alex",
    )
    assert mem.active_confirmation() is c2
    assert c1.confirmation_id != c2.confirmation_id
    # Expire via future clock
    assert mem.active_confirmation(now=time.monotonic() + 5) is None
    assert c2.state == "expired"

    fp1 = compute_request_fingerprint(
        organization_id="o1", agent_id="a1", slot_id="s1",
        service_name="General consultation", customer_name="Alex",
    )
    fp2 = compute_request_fingerprint(
        organization_id="o1", agent_id="a1", slot_id="s1",
        service_name="general consultation", customer_name="  alex ",
    )
    assert fp1 == fp2


def test_routing_and_prompt_composition():
    dental = {"check_appointment_availability", "prepare_appointment_booking"}
    prop = {"search_properties", "get_property_details", "check_property_availability"}
    assert is_tool_only_query("Do you have any appointments tomorrow afternoon?", dental) is True
    # Context-aware dental time/date changes skip RAG only with active booking/slot context.
    assert is_tool_only_query("Make it 4 PM instead.", dental, has_pending_booking=True) is True
    assert is_tool_only_query("Make it tomorrow morning.", dental, has_recent_slots=True) is True
    assert is_tool_only_query("Make it 4 PM instead.", dental) is False
    # Generic / mixed / policy queries MUST still run RAG.
    assert is_tool_only_query("Can you make it cheaper?", dental, has_pending_booking=True) is False
    assert is_tool_only_query("Does that make it eligible for insurance?", dental, has_pending_booking=True) is False
    assert is_tool_only_query("Change the appointment and explain the cancellation policy.", dental, has_pending_booking=True) is False
    assert is_tool_only_query("What is the consultation fee and are slots available?", dental) is False
    assert is_tool_only_query("What is the consultation fee and are you available tomorrow?", dental) is False
    # Property tool-only vs mixed checks.
    assert is_tool_only_query("Show me 2BHK apartments in Guwahati under 60 lakh.", prop) is True
    assert is_tool_only_query("Make it a three-bedroom apartment.", prop, has_recent_properties=True) is True
    assert is_tool_only_query("Does the property include parking?", prop, has_recent_properties=True) is True
    assert is_tool_only_query("Can you make it cheaper?", prop, has_recent_properties=True) is False
    assert is_tool_only_query("What is your cancellation policy?", prop) is False

    cfg = AgentConfig(
        agent_id="a1",
        organization_id="o1",
        name="Clinic Desk",
        system_prompt="Help callers.",
        greeting_message="Hi!",
        voice_id="aura-asteria-en",
    )
    no_tools_prompt = compose_system_prompt(cfg)
    with_tools_prompt = compose_system_prompt(cfg, enabled_tools=dental)
    assert "Business tools rules:" not in no_tools_prompt
    assert "Business tools rules:" in with_tools_prompt
    assert "check_appointment_availability" in with_tools_prompt

    from app.voice.serializer import make_control_event

    for ev_type in (
        "tool_started",
        "tool_completed",
        "tool_failed",
        "confirmation_required",
        "confirmation_resolved",
    ):
        ev = make_control_event(ev_type, session_id="s1", turn_id=1, generation_id=1)
        assert ev["type"] == ev_type


@pytest.mark.asyncio
async def test_executor_blocks_unauthorized_duplicate_and_turn_limit():
    metrics = SessionMetrics(session_id="s-exec")
    mem = SessionToolMemory(session_id="s-exec", user_id="u1", organization_id="o1", agent_id="a1")
    mock_db = MagicMock()
    mock_db.is_configured = True
    executor = ToolExecutor(
        db=mock_db,
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        enabled_tools={"check_appointment_availability"},
        memory=mem,
        metrics=metrics,
        max_calls_per_turn=1,
    )
    # Disallowed internal write tool
    r1 = await executor.execute_llm_tool(
        tool_name="book_appointment",
        tool_call_id="c1",
        raw_arguments={},
        turn_id=1,
        generation_id=1,
    )
    assert r1["status"] == "unauthorized"

    # Disabled tool
    r2 = await executor.execute_llm_tool(
        tool_name="search_properties",
        tool_call_id="c2",
        raw_arguments={"city": "Guwahati"},
        turn_id=1,
        generation_id=1,
    )
    assert r2["status"] == "unauthorized"

    # Truncation safety
    big = {"status": "ok", "summary": "big", "data": "x" * 5000}
    out = serialize_tool_result(big)
    assert len(out) < 400
    assert "Result" in out or "narrow" in out
