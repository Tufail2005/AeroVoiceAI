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
            "Search authorized clinic documents for business-specific facts: consultation "
            "prices, treatment costs, opening hours, address, inclusions, exclusions, "
            "cancellation policies, or insurance. Call this tool again whenever a factual "
            "question is not already answered by prior retrieved evidence. Never guess facts."
        ),
        domain="dental",
        classification="read_only",
        input_model=SearchKnowledgeInput,
        timeout_seconds=6.0,
        llm_callable=True,
        json_properties={
            "query": {
                "type": "string",
                "description": "Concise search query for the clinic knowledge documents.",
            },
        },
        required_fields=("query",),
    ),
    "check_appointment_availability": ToolSpec(
        tool_name="check_appointment_availability",
        display_name="Check appointment availability",
        description=(
            "Check live available future appointment slots. Always call this tool for explicit "
            "questions about current inventory (including whether a cancelled slot is available "
            "again). All filters are optional. Only pass a service requested by the caller; never "
            "infer a treatment from symptoms or phone numbers. Preserve existing service preferences "
            "unless corrected. Returns exact slot_id values."
        ),
        domain="dental",
        classification="read_only",
        input_model=CheckAppointmentAvailabilityInput,
        timeout_seconds=6.0,
        llm_callable=True,
        json_properties={
            "date": {
                "type": "string",
                "description": (
                    "Optional date filter such as 'YYYY-MM-DD', 'today', or 'tomorrow'. "
                    "Always pass this when the caller specifies a day (for example, 'tomorrow' "
                    "or a weekday); omitting it returns the earliest upcoming slots starting today."
                ),
            },
            "doctor": {
                "type": "string",
                "description": "Optional doctor name requested by the caller.",
            },
            "service": {
                "type": "string",
                "description": (
                    "Optional service explicitly requested by the caller: "
                    "General consultation, Dental cleaning, or Root canal."
                ),
            },
            "period": {
                "type": "string",
                "enum": ["morning", "afternoon", "evening", "any"],
                "description": "Optional preferred time of day.",
            },
        },
        required_fields=(),
    ),
    "book_appointment": ToolSpec(
        tool_name="book_appointment",
        display_name="Book appointment",
        description=(
            "Prepare a booking proposal (does NOT commit the booking) for an exact slot_id "
            "returned by check_appointment_availability. Call immediately once the caller has "
            "selected ONE unambiguous verified slot and patient_name is known. If multiple offered "
            "slots match the caller's partial request (e.g., multiple times for the same doctor), "
            "do NOT pick the first slot—ask a brief clarification question listing the matching times. "
            "Never construct or guess slot_id. Phone number is not needed. Do NOT ask your own "
            "'should I book?' approval question; the backend speaks the single authoritative approval summary."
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
                "description": (
                    "Exact slot_id returned by check_appointment_availability for the ONE "
                    "unambiguously selected slot. Never default to the first slot when multiple "
                    "offered slots match the caller's description."
                ),
            },
            "patient_name": {
                "type": "string",
                "description": (
                    "Exact patient name supplied by the caller. Preserve the exact latest "
                    "spelling and explicit corrections. Never transfer the caller's surname "
                    "to another person or combine names from different people. If the booking "
                    "is for someone else (e.g., friend, parent, child) and their name was not "
                    "given, do NOT use the caller's name—ask for the patient's name first. "
                    "Only use the caller's name when booking for themselves. A single supplied "
                    "first name is valid when no surname was given; if a required name is "
                    "missing or unclear, ask once to clarify."
                ),
            },
            "decision": {
                "type": "string",
                "enum": ["propose", "approve", "decline"],
                "description": (
                    "Defaults to 'propose'. Pass 'approve' only when the caller clearly approves "
                    "an existing delivery-verified pending booking in their latest utterance, or "
                    "'decline' when they clearly refuse it. Backend independently verifies consent."
                ),
            },
        },
        required_fields=("slot_id", "patient_name"),
    ),
    "cancel_appointment": ToolSpec(
        tool_name="cancel_appointment",
        display_name="Cancel appointment",
        description=(
            "Prepare a cancellation proposal (does NOT commit the cancellation) for a verified "
            "booking_reference created in this session. Call immediately once cancellation intent "
            "and target appointment are clear. Do NOT ask your own confirmation question; the "
            "backend speaks the single authoritative approval summary."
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
                "description": "Verified booking reference created in this session.",
            },
            "reason": {
                "type": "string",
                "description": "Optional brief reason for cancellation.",
            },
            "decision": {
                "type": "string",
                "enum": ["propose", "approve", "decline"],
                "description": (
                    "Defaults to 'propose'. Pass 'approve' only when the caller clearly approves "
                    "an existing delivery-verified pending cancellation in their latest utterance, or "
                    "'decline' when they clearly refuse it. Backend independently verifies consent."
                ),
            },
        },
        required_fields=("booking_reference",),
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
