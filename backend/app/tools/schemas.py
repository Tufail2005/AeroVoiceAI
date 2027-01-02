"""Strict Pydantic schemas and deterministic parsers for business tools."""

import re
import uuid
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator


def get_business_tz(timezone_name: str = "Asia/Kolkata") -> tzinfo:
    """Resolve an IANA timezone, falling back to fixed UTC+05:30 ONLY for Asia/Kolkata."""
    try:
        return ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        if timezone_name == "Asia/Kolkata":
            return timezone(timedelta(hours=5, minutes=30), name="IST")
        raise ValueError(
            f"Timezone {timezone_name!r} is not available in the local timezone database."
        ) from exc

ToolDomain = Literal["dental", "real_estate"]
ToolClassification = Literal["read_only", "prepares_write", "confirmation_required"]

_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

_NUMBER_WORDS = {
    "one": 1,
    "a": 1,
    "an": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

ALLOWED_SERVICES = (
    "General consultation",
    "Dental cleaning",
    "Root canal consultation",
)

SERVICE_ALIASES = {
    "general": "General consultation",
    "consultation": "General consultation",
    "general consultation": "General consultation",
    "checkup": "General consultation",
    "dental checkup": "General consultation",
    "cleaning": "Dental cleaning",
    "dental cleaning": "Dental cleaning",
    "teeth cleaning": "Dental cleaning",
    "scaling": "Dental cleaning",
    "root canal": "Root canal consultation",
    "root canal consultation": "Root canal consultation",
    "rct": "Root canal consultation",
}

ORDINAL_MAP = {
    "1": 1,
    "first": 1,
    "one": 1,
    "earliest": 1,
    "2": 2,
    "second": 2,
    "two": 2,
    "3": 3,
    "third": 3,
    "three": 3,
    "last": -1,
    "later": -1,
    "latest": -1,
}


def normalize_service_name(raw: str | None) -> str | None:
    """Map spoken service phrases to canonical clinic service names."""
    if not raw or not raw.strip():
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    if cleaned in SERVICE_ALIASES:
        return SERVICE_ALIASES[cleaned]
    for alias, canonical in SERVICE_ALIASES.items():
        if alias in cleaned:
            return canonical
    return None


def parse_ordinal_reference(raw: str | int | None) -> int | None:
    """Parse 1-based ordinal index (or -1 for last) from natural spoken phrases."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw if raw >= 1 or raw == -1 else None
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if cleaned in ORDINAL_MAP:
        return ORDINAL_MAP[cleaned]
    m = re.search(r"\b(first|second|third|last|later|latest|1st|2nd|3rd|1|2|3)\b", cleaned)
    if not m:
        return None
    tok = m.group(1)
    if tok in ("1st", "1"):
        return 1
    if tok in ("2nd", "2"):
        return 2
    if tok in ("3rd", "3"):
        return 3
    return ORDINAL_MAP.get(tok)


def resolve_local_date(
    raw: str,
    *,
    tz: tzinfo,
    now: datetime | None = None,
) -> tuple[date | None, str | None]:
    """Deterministically resolve a spoken or ISO date in ``tz``.

    Returns ``(resolved_date, error_code)``. Rejects past dates and invalid text.
    """
    ref_now = (now or datetime.now(tz=tz)).astimezone(tz)
    today = ref_now.date()
    text = re.sub(r"\s+", " ", (raw or "").strip().lower())
    if not text:
        return None, "missing_date"

    # Check "day after tomorrow" before stripping trailing "after <time>" qualifiers.
    if "day after tomorrow" in text:
        return today + timedelta(days=2), None

    # Strip trailing period/time qualifiers like "tomorrow afternoon".
    text = re.sub(r"\b(morning|afternoon|evening|night|around|after|before|between)\b.*$", "", text).strip()
    if not text:
        return None, "missing_date"

    if text in ("today", "tonight", "now", "this"):
        return today, None
    if "tomorrow" in text:
        return today + timedelta(days=1), None

    # Strip leading weekday name when accompanied by an explicit date
    # (e.g., "Tuesday, December 29" or "Wednesday 30 December 2026").
    stripped_wd = re.sub(
        r"^(?:monday|mon|tuesday|tue|tues|wednesday|wed|thursday|thu|thur|thurs|friday|fri|saturday|sat|sunday|sun)[,\s]+",
        "",
        text,
    ).strip()
    parse_candidates = [text] if stripped_wd == text else [stripped_wd, text]

    # ISO YYYY-MM-DD
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if iso_match:
        try:
            parsed = date.fromisoformat(iso_match.group(1))
        except ValueError:
            return None, "invalid_date"
        if parsed < today:
            return None, "past_date"
        return parsed, None

    # "28 December" / "December 28" / "28 Dec" / "Tuesday, December 29"
    for cand_text in parse_candidates:
        cleaned = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", cand_text).replace(",", " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        for fmt in ("%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y", "%d %B", "%d %b", "%B %d", "%b %d"):
            try:
                parsed_dt = datetime.strptime(cleaned, fmt)
                if "%Y" not in fmt:
                    candidate = parsed_dt.date().replace(year=today.year)
                    if candidate < today:
                        candidate = candidate.replace(year=today.year + 1)
                    return candidate, None
                candidate = parsed_dt.date()
                if candidate < today:
                    return None, "past_date"
                return candidate, None
            except ValueError:
                continue

    # "next monday" / "this friday" / bare weekday
    for word, target_wd in _WEEKDAYS.items():
        if re.search(rf"\b{word}\b", text):
            delta = (target_wd - today.weekday()) % 7
            if "next" in text and delta == 0:
                delta = 7
            if delta == 0 and ("this" not in text and "today" not in text):
                delta = 7
            return today + timedelta(days=delta), None

    return None, "invalid_date"


def parse_time_token(raw: str) -> tuple[time | None, bool]:
    """Parse a single time phrase into ``(time, is_ambiguous_ampm)``."""
    text = raw.strip().lower()
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\b", text)
    if not m:
        return None, False
    hour = int(m.group(1))
    minute = int(m.group(2) or "0")
    ampm = (m.group(3) or "").replace(".", "")
    if minute >= 60 or hour > 23:
        return None, False
    if ampm:
        if hour < 1 or hour > 12:
            return None, False
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        return time(hour, minute), False
    # No AM/PM specified: hours 1..7 could be AM or PM for general queries.
    if 1 <= hour <= 7:
        return time(hour + 12, minute), True
    if 8 <= hour <= 23:
        return time(hour, minute), False
    return None, False


def parse_inr_amount(raw: int | float | str | None) -> int | None:
    """Normalize Indian rupee expressions (e.g. '60 lakh', '1.5 crore') to exact integer INR.

    Rejects negative, zero, non-finite, malformed, and unsupported currency inputs.
    """
    import math
    from decimal import Decimal, InvalidOperation

    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, float):
        if not math.isfinite(raw) or raw <= 0:
            return None
        return int(Decimal(str(raw)).to_integral_value())

    text = raw.strip().lower()
    if not text:
        return None
    if re.search(r"\b(usd|dollar|dollars|eur|euro|euros|gbp|pound|pounds|aud|cad|sgd|aed|jpy|yen)\b", text) or any(
        sym in text for sym in ("$", "€", "£")
    ):
        return None
    text = text.replace(",", "")
    text = re.sub(r"\b(under|below|upto|up to|max|maximum|min|minimum|above|over|around)\s+", "", text, count=1).strip()
    if text.startswith("-"):
        return None
    text = text.replace("₹", "")
    text = re.sub(r"\b(rs\.?|inr|rupees?)\b", "", text).strip()
    text = re.sub(r"\s+", " ", text)

    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(crore|crores|cr|lakh|lakhs|lac|lacs|k|thousand)?", text)
    if not match:
        return None
    num_str = match.group(1)
    unit = match.group(2) or ""

    try:
        dec = Decimal(num_str)
    except InvalidOperation:
        return None
    if dec <= 0:
        return None

    multiplier = Decimal(1)
    if unit in ("crore", "crores", "cr"):
        multiplier = Decimal(10_000_000)
    elif unit in ("lakh", "lakhs", "lac", "lacs"):
        multiplier = Decimal(100_000)
    elif unit in ("k", "thousand"):
        multiplier = Decimal(1_000)

    amount = int((dec * multiplier).to_integral_value())
    return amount if amount > 0 else None


def format_inr_spoken(amount_inr: int) -> str:
    """Format exact integer INR into concise spoken English (lakh/crore)."""
    if amount_inr >= 10_000_000:
        crores = amount_inr / 10_000_000
        return f"{crores:.2f}".rstrip("0").rstrip(".") + " crore rupees"
    if amount_inr >= 100_000:
        lakhs = amount_inr / 100_000
        return f"{lakhs:.2f}".rstrip("0").rstrip(".") + " lakh rupees"
    return f"{amount_inr:,} rupees"


def parse_bedrooms(raw: int | str | None) -> int | None:
    """Parse bedroom count from integers or phrases like '2BHK' or 'two bedrooms'."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if 0 <= raw <= 20 else None
    text = raw.strip().lower()
    m = re.search(r"\b(\d+)[-\s]*(?:bhk|bed|bedroom|bedrooms|br)?\b", text)
    if m:
        val = int(m.group(1))
        return val if 0 <= val <= 20 else None
    for word, val in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}[-\s]*(?:bhk|bed|bedroom|bedrooms|br)\b", text) or text == word:
            return val
    return None


# --- Tool input schemas (strict, extra="forbid") ---


class SearchKnowledgeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=300)


class CheckAppointmentAvailabilityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str | None = Field(default=None, max_length=80)
    doctor: str | None = Field(default=None, max_length=120)
    service: str | None = Field(default=None, max_length=120)
    period: Literal["morning", "afternoon", "evening", "any"] = "any"


class BookAppointmentInput(BaseModel):
    """LLM-callable input to propose, approve, or decline a verified booking.

    Never accepts arbitrary confirmation booleans or tenant authority fields.
    """

    model_config = ConfigDict(extra="forbid")

    slot_id: str = Field(..., min_length=1, max_length=80)
    patient_name: str = Field(..., min_length=1, max_length=120)
    patient_phone: str | None = Field(default=None, max_length=32)
    decision: Literal["propose", "approve", "decline"] | None = Field(default=None)


class PrepareAppointmentBookingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slot_option: int | None = Field(default=None, ge=1, le=5)
    date_text: str | None = Field(default=None, max_length=80)
    preferred_time: str | None = Field(default=None, max_length=40)
    service_name: str | None = Field(default=None, max_length=120)
    customer_name: str | None = Field(default=None, max_length=120)
    customer_phone: str | None = Field(default=None, max_length=32)


class CancelAppointmentInput(BaseModel):
    """LLM-callable input to propose, approve, or decline a current-session cancellation.

    Never accepts arbitrary confirmation booleans as execution authority.
    """

    model_config = ConfigDict(extra="forbid")

    booking_reference: str | None = Field(default=None, max_length=40)
    reason: str | None = Field(default=None, max_length=200)
    decision: Literal["propose", "approve", "decline"] | None = Field(default=None)


class SearchPropertiesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: str | None = Field(default=None, max_length=80)
    location: str | None = Field(default=None, max_length=120)
    bedrooms: int | str | None = None
    min_price_inr: int | str | None = None
    max_price_inr: int | str | None = None
    property_type: str | None = Field(default=None, max_length=60)
    furnishing_status: str | None = Field(default=None, max_length=40)
    only_available: bool = True
    sort_by: Literal["price_asc", "price_desc", "area_desc", "default"] = "default"

    @field_validator("bedrooms", mode="before")
    @classmethod
    def _v_bedrooms(cls, v: object) -> object:
        if isinstance(v, (int, str)):
            return v
        return None


class PropertyReferenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    listing_reference: str | None = Field(default=None, max_length=40)
    result_option: int | None = Field(default=None, ge=1, le=10)


# --- Tool configuration REST API schemas ---


class ToolDefinitionResponse(BaseModel):
    tool_name: str
    display_name: str
    description: str
    domain: ToolDomain
    classification: ToolClassification
    requires_tools: list[str]
    llm_callable: bool


class AgentToolStateResponse(ToolDefinitionResponse):
    enabled: bool


class AgentToolsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled_tools: list[str] = Field(..., max_length=20)


class DemoSeedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: Literal["dental", "real_estate", "both"] = "both"


class DemoSeedResponse(BaseModel):
    agent_id: uuid.UUID
    domain: str
    slots_created: int
    slots_existing: int
    properties_created: int
    properties_existing: int


class BusinessSlotSummary(BaseModel):
    id: uuid.UUID
    provider_name: str
    service_name: str
    starts_at: datetime
    ends_at: datetime
    local_date: str
    local_time: str
    status: Literal["available", "booked", "inactive"]
    booking_reference: str | None = None


class BusinessPropertySummary(BaseModel):
    id: uuid.UUID
    listing_reference: str
    title: str
    property_type: str
    location: str
    city: str
    bedrooms: int
    bathrooms: int
    area_sqft: int
    price_inr: int
    price_spoken: str
    furnishing_status: str
    amenities: list[str]
    availability_status: str


class AgentBusinessDataResponse(BaseModel):
    agent_id: uuid.UUID
    timezone: str
    slots: list[BusinessSlotSummary]
    properties: list[BusinessPropertySummary]
