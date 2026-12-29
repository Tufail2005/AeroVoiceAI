"""Centralized server-controlled business tool registry and Pipecat schema builder."""

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from app.tools.schemas import (
    CancelAppointmentInput,
    CheckAppointmentAvailabilityInput,
    PrepareAppointmentBookingInput,
    PropertyReferenceInput,
    SearchPropertiesInput,
    ToolClassification,
    ToolDomain,
)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Server-owned definition for one allowlisted business tool."""

    tool_name: str
    display_name: str
    description: str
    domain: ToolDomain
    classification: ToolClassification
    input_model: type[BaseModel]
    timeout_seconds: float = 6.0
    requires_tools: tuple[str, ...] = field(default_factory=tuple)
    llm_callable: bool = True
    json_properties: dict[str, Any] = field(default_factory=dict)
    required_fields: tuple[str, ...] = field(default_factory=tuple)


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "check_appointment_availability": ToolSpec(
        tool_name="check_appointment_availability",
        display_name="Check appointment availability",
        description=(
            "Check live dental appointment slots in one query. ONLY call when the user "
            "explicitly asks about appointment times, availability, scheduling, or booking "
            "(or follows up on an active booking flow). Do NOT call merely because the user "
            "mentions a symptom or dental problem such as a cavity or toothache. For exact-date "
            "requests pass date_text (e.g. 'tomorrow', 'next Monday', '2026-12-28'). For open-ended "
            "requests like 'when is your next available appointment?' or 'when do you have "
            "availability?', pass date_text='next available' with search_days=7 to find "
            "the earliest upcoming openings in a single call instead of calling repeatedly."
        ),
        domain="dental",
        classification="read_only",
        input_model=CheckAppointmentAvailabilityInput,
        timeout_seconds=6.0,
        llm_callable=True,
        json_properties={
            "date_text": {
                "type": "string",
                "description": (
                    "Requested date ('today', 'tomorrow', 'next Monday', '2026-12-28') "
                    "or 'next available' for the earliest upcoming openings."
                ),
            },
            "service_name": {
                "type": "string",
                "description": "Optional service: General consultation, Dental cleaning, or Root canal consultation.",
            },
            "period": {
                "type": "string",
                "enum": ["morning", "afternoon", "evening", "any"],
                "description": "Preferred time of day.",
            },
            "preferred_time": {
                "type": "string",
                "description": "Optional preferred time such as '3 PM' or 'around 4 PM'.",
            },
            "provider_name": {
                "type": "string",
                "description": "Optional dentist name.",
            },
            "search_days": {
                "type": "integer",
                "description": "Number of consecutive days to search (1 for exact date, up to 7 for next-available range).",
            },
        },
        required_fields=("date_text",),
    ),
    "prepare_appointment_booking": ToolSpec(
        tool_name="prepare_appointment_booking",
        display_name="Prepare appointment booking",
        description=(
            "Prepare a dental appointment booking summary for explicit user confirmation. "
            "Does NOT create the booking. Always pass the 1-based slot_option from the "
            "latest availability check when the user chooses a slot like 'the first one' or 'the second one'."
        ),
        domain="dental",
        classification="prepares_write",
        input_model=PrepareAppointmentBookingInput,
        timeout_seconds=6.0,
        requires_tools=("check_appointment_availability",),
        llm_callable=True,
        json_properties={
            "slot_option": {
                "type": "integer",
                "description": "1-based index of the slot from the most recent availability check.",
            },
            "date_text": {
                "type": "string",
                "description": "Optional date if the user specifies a new date directly.",
            },
            "preferred_time": {
                "type": "string",
                "description": "Optional time if the user specifies a new time directly.",
            },
            "service_name": {
                "type": "string",
                "description": "Optional dental service name.",
            },
            "customer_name": {
                "type": "string",
                "description": "Customer's name when provided by the user.",
            },
            "customer_phone": {
                "type": "string",
                "description": "Optional customer phone number.",
            },
        },
        required_fields=(),
    ),
    "book_appointment": ToolSpec(
        tool_name="book_appointment",
        display_name="Confirm appointment booking",
        description=(
            "Authorize server-side transactional booking after the user explicitly confirms "
            "a prepared appointment summary. Never invoked directly by the LLM."
        ),
        domain="dental",
        classification="confirmation_required",
        input_model=PrepareAppointmentBookingInput,
        timeout_seconds=8.0,
        requires_tools=("check_appointment_availability", "prepare_appointment_booking"),
        llm_callable=False,
    ),
    "cancel_appointment": ToolSpec(
        tool_name="cancel_appointment",
        display_name="Cancel appointment",
        description="Cancel an eligible confirmed appointment after explicit caller approval.",
        domain="dental",
        classification="confirmation_required",
        input_model=CancelAppointmentInput,
        timeout_seconds=8.0,
        requires_tools=(
            "check_appointment_availability",
            "prepare_appointment_booking",
            "book_appointment",
        ),
        llm_callable=True,
        json_properties={
            "booking_reference": {
                "type": "string",
                "description": (
                    "Optional booking reference (only for disambiguating appointments confirmed "
                    "during this current voice session)."
                ),
            },
            "reason": {
                "type": "string",
                "description": "Optional brief reason for the cancellation request.",
            },
        },
        required_fields=(),
    ),
    "search_properties": ToolSpec(
        tool_name="search_properties",
        display_name="Search properties",
        description=(
            "Search live real estate listings by city, location, bedroom count (BHK), "
            "minimum/maximum budget in INR (accepts '60 lakh', '1.5 crore', or integer rupees), "
            "property type, furnishing status, and availability. ONLY call when the user explicitly "
            "asks to search, view, or filter properties — never merely because they mention a city "
            "or personal background."
        ),
        domain="real_estate",
        classification="read_only",
        input_model=SearchPropertiesInput,
        timeout_seconds=6.0,
        llm_callable=True,
        json_properties={
            "city": {
                "type": "string",
                "description": "City name such as Guwahati, Bengaluru, or Hyderabad.",
            },
            "location": {
                "type": "string",
                "description": "Neighborhood or locality such as Beltola, Six Mile, or Indiranagar.",
            },
            "bedrooms": {
                "type": "string",
                "description": "Bedroom count such as '2', '2BHK', or 'three bedrooms'.",
            },
            "min_price_inr": {
                "type": "string",
                "description": "Minimum budget in INR, e.g. '40 lakh' or '4000000'.",
            },
            "max_price_inr": {
                "type": "string",
                "description": "Maximum budget in INR, e.g. '60 lakh', '1.2 crore', or '6000000'.",
            },
            "property_type": {
                "type": "string",
                "description": "Optional type such as apartment, villa, or studio.",
            },
            "furnishing_status": {
                "type": "string",
                "description": "Optional furnishing status such as furnished, semi-furnished, or unfurnished.",
            },
            "only_available": {
                "type": "boolean",
                "description": "Defaults to true to show only currently available listings.",
            },
            "sort_by": {
                "type": "string",
                "enum": ["price_asc", "price_desc", "area_desc", "default"],
            },
        },
        required_fields=(),
    ),
    "get_property_details": ToolSpec(
        tool_name="get_property_details",
        display_name="Get property details",
        description=(
            "Fetch full live details (amenities, maintenance, description, size, price, status) "
            "for a property using its listing reference or 1-based result_option from the last search."
        ),
        domain="real_estate",
        classification="read_only",
        input_model=PropertyReferenceInput,
        timeout_seconds=6.0,
        requires_tools=("search_properties",),
        llm_callable=True,
        json_properties={
            "listing_reference": {
                "type": "string",
                "description": "Listing reference code like 'GH-101'.",
            },
            "result_option": {
                "type": "integer",
                "description": "1-based index from the most recent property search results.",
            },
        },
        required_fields=(),
    ),
    "check_property_availability": ToolSpec(
        tool_name="check_property_availability",
        display_name="Check property availability",
        description=(
            "Check the current live availability status (available, reserved, sold, unavailable) "
            "of a property using its listing reference or 1-based result_option from the last search."
        ),
        domain="real_estate",
        classification="read_only",
        input_model=PropertyReferenceInput,
        timeout_seconds=6.0,
        requires_tools=("search_properties",),
        llm_callable=True,
        json_properties={
            "listing_reference": {
                "type": "string",
                "description": "Listing reference code like 'GH-101'.",
            },
            "result_option": {
                "type": "integer",
                "description": "1-based index from the most recent property search results.",
            },
        },
        required_fields=(),
    ),
}


def validate_tool_selection(enabled_tools: list[str]) -> tuple[list[str], str | None]:
    """Validate requested tool names and dependencies against ``TOOL_REGISTRY``.

    Returns ``(deduplicated_sorted_names, error_message)``.
    """
    unique: list[str] = []
    seen: set[str] = set()
    for raw in enabled_tools:
        name = raw.strip()
        if name not in TOOL_REGISTRY:
            return [], f"Unsupported tool: {name!r}."
        if name not in seen:
            seen.add(name)
            unique.append(name)

    for name in unique:
        spec = TOOL_REGISTRY[name]
        missing = [dep for dep in spec.requires_tools if dep not in seen]
        if missing:
            deps_str = ", ".join(missing)
            return [], (
                f"Tool '{name}' requires the following tool(s) to be enabled first: {deps_str}."
            )

    ordered = [name for name in TOOL_REGISTRY if name in seen]
    return ordered, None


def build_pipecat_tools_schema(enabled_tools: set[str]) -> Any:
    """Build a Pipecat ``ToolsSchema`` containing ONLY enabled LLM-callable tools."""
    from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
    from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema

    schemas: list[FunctionSchema] = []
    for name, spec in TOOL_REGISTRY.items():
        if name not in enabled_tools or not spec.llm_callable:
            continue
        schemas.append(
            FunctionSchema(
                name=spec.tool_name,
                description=spec.description,
                properties=dict(spec.json_properties),
                required=list(spec.required_fields),
            )
        )
    if not schemas:
        return None
    return ToolsSchema(standard_tools=schemas)


def list_tool_definitions() -> list[ToolSpec]:
    return list(TOOL_REGISTRY.values())
