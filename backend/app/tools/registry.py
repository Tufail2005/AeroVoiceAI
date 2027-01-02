"""Centralized server-controlled business tool registry and Pipecat schema builder."""

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from app.tools.schemas import (
    BookAppointmentInput,
    CancelAppointmentInput,
    CheckAppointmentAvailabilityInput,
    PropertyReferenceInput,
    SearchKnowledgeInput,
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
    "search_knowledge": ToolSpec(
        tool_name="search_knowledge",
        display_name="Search knowledge base",
        description=(
            "Search clinic docs for prices, costs, opening hours, address, inclusions, "
            "exclusions, policies, or insurance. Re-call if prior evidence lacks the fact; never guess."
        ),
        domain="dental",
        classification="read_only",
        input_model=SearchKnowledgeInput,
        timeout_seconds=6.0,
        llm_callable=True,
        json_properties={
            "query": {
                "type": "string",
                "description": "Concise document search query.",
            },
        },
        required_fields=("query",),
    ),
    "check_appointment_availability": ToolSpec(
        tool_name="check_appointment_availability",
        display_name="Check appointment availability",
        description=(
            "Check live open future slots (always re-call for current availability, e.g. after a "
            "cancellation). Optional filters. Pass only caller-requested service; never infer from "
            "symptoms or phone numbers. Returns exact slot_id values."
        ),
        domain="dental",
        classification="read_only",
        input_model=CheckAppointmentAvailabilityInput,
        timeout_seconds=6.0,
        llm_callable=True,
        json_properties={
            "date": {
                "type": "string",
                "description": "'YYYY-MM-DD', 'today', or 'tomorrow'. Always pass when caller names a day.",
            },
            "doctor": {
                "type": "string",
                "description": "Requested doctor name.",
            },
            "service": {
                "type": "string",
                "description": "General consultation, Dental cleaning, or Root canal.",
            },
            "period": {
                "type": "string",
                "enum": ["morning", "afternoon", "evening", "any"],
                "description": "Preferred time of day.",
            },
        },
        required_fields=(),
    ),
    "book_appointment": ToolSpec(
        tool_name="book_appointment",
        display_name="Book appointment",
        description=(
            "Prepare (do NOT commit) a booking for one exact slot_id. Call once slot and patient_name "
            "are clear. If multiple offered slots match, ask which time—never pick the first. No phone "
            "needed. Do not ask 'should I book?'; backend speaks the approval summary."
        ),
        domain="dental",
        classification="confirmation_required",
        input_model=BookAppointmentInput,
        timeout_seconds=8.0,
        requires_tools=("check_appointment_availability",),
        llm_callable=True,
        json_properties={
            "slot_id": {
                "type": "string",
                "description": "Exact slot_id for the one chosen slot; never guess or default to first.",
            },
            "patient_name": {
                "type": "string",
                "description": (
                    "Real person's name only — never a relationship word like 'friend' or 'mother'. "
                    "Never inherit/combine surnames. For someone else without a name, ask first—never "
                    "use caller's name. Single first name is valid."
                ),
            },
            "decision": {
                "type": "string",
                "enum": ["propose", "approve", "decline"],
                "description": "Default 'propose'; 'approve'/'decline' only on clear reply to verified pending booking.",
            },
        },
        required_fields=("slot_id", "patient_name"),
    ),
    "cancel_appointment": ToolSpec(
        tool_name="cancel_appointment",
        display_name="Cancel appointment",
        description=(
            "Prepare (do NOT commit) a cancellation. If booked this call, call immediately with that "
            "booking_reference (or omit if single session booking)—do NOT ask caller to read it out. "
            "Do not ask your own confirmation; backend speaks the approval summary."
        ),
        domain="dental",
        classification="confirmation_required",
        input_model=CancelAppointmentInput,
        timeout_seconds=8.0,
        requires_tools=("check_appointment_availability", "book_appointment"),
        llm_callable=True,
        json_properties={
            "booking_reference": {
                "type": "string",
                "description": "Session booking_reference; omit if only one appointment was booked this call.",
            },
            "reason": {
                "type": "string",
                "description": "Optional reason.",
            },
            "decision": {
                "type": "string",
                "enum": ["propose", "approve", "decline"],
                "description": "Default 'propose'; 'approve'/'decline' only on clear reply to verified pending cancel.",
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
            "property type, furnishing status, and availability."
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


def normalize_enabled_tools(
    raw_tools: set[str] | list[str] | None,
    *,
    has_ready_documents: bool = False,
) -> set[str]:
    """Preserve compatibility with legacy DB tool rows without migrations."""
    normalized: set[str] = set()
    for name in raw_tools or ():
        if name in TOOL_REGISTRY:
            normalized.add(name)
        elif name == "prepare_appointment_booking":
            # Legacy DB configs used prepare_appointment_booking before consolidation.
            normalized.add("book_appointment")
    if has_ready_documents and "search_knowledge" in (raw_tools or ()) or (
        has_ready_documents and "search_knowledge" in TOOL_REGISTRY and not raw_tools
    ):
        normalized.add("search_knowledge")
    if has_ready_documents:
        normalized.add("search_knowledge")
    return normalized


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
