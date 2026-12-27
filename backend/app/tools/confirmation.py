"""Server-owned booking confirmation state machine and session tool memory."""

import hashlib
import json
import re
import secrets
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

ConfirmationState = Literal[
    "collecting_details",
    "awaiting_confirmation",
    "confirmed",
    "executing",
    "completed",
    "declined",
    "expired",
    "failed",
    "outcome_unknown",
]

UserConfirmationIntent = Literal["confirm", "decline", "change_details", "ambiguous", "none"]

_DECLINE_PATTERNS = (
    re.compile(r"\b(no|nope|nah|don't book|do not book|cancel|never mind|nevermind|not now|forget it)\b"),
)

_QUESTION_OR_REPORTED_PATTERNS = (
    re.compile(r"\?$"),
    re.compile(r"^(what|how|why|when|where|who|would|could|should|does|do|is|are|can|will|if)\b"),
    re.compile(r"\b(i said|said yes|said no|told you|yesterday|earlier|last time|if i say|what happens if|hypothetically)\b"),
)

_CHANGE_PATTERNS = (
    re.compile(
        r"\b(but|instead|actually|make it|change|move|reschedule|different|earlier|later|not today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|am|pm)\b"
    ),
    re.compile(r"\b(cleaning|root canal|consultation|name is|my name)\b"),
)

_AMBIGUOUS_PATTERNS = (
    re.compile(r"^(hmm+|uh[- ]?huh|mm[- ]?hmm|maybe|perhaps|let me think|i suppose|i guess|possibly|not sure|wait|hold on|pause|okay|ok|alright|uh|um)[.!?,\s]*$"),
)

_CONFIRM_PATTERNS = (
    re.compile(
        r"^(?:yes|yeah|yep|sure|okay|ok|alright)?[,\s]*(?:please\s+)?(?:confirm(?:\s+it|\s+the\s+appointment|\s+that)?|go\s+ahead(?:\s+and\s+book(?:\s+it)?)?|book\s+it|yes\s*,?\s*please|that\s+works\s*,?\s*book(?:\s+it)?)[.!,\s]*$"
    ),
    re.compile(r"^(?:yes|yeah|yep)[.!,\s]*$"),
)


def classify_confirmation_intent(text: str, *, is_final: bool = True) -> UserConfirmationIntent:
    """Conservatively classify user intent while a booking confirmation is pending.

    Never authorizes writes from interim transcripts, backchannels, questions,
    quoted/past statements, or modified requests.
    """
    if not is_final:
        return "none"
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not cleaned:
        return "none"
    stripped = re.sub(r"[.!?,;:]+", "", cleaned).strip()

    for pat in _AMBIGUOUS_PATTERNS:
        if pat.match(cleaned) or pat.match(stripped):
            return "ambiguous"

    for pat in _DECLINE_PATTERNS:
        if pat.search(cleaned):
            return "decline"

    # A phrase like "yes, but make it 4 PM instead" MUST invalidate the old summary.
    for pat in _CHANGE_PATTERNS:
        if pat.search(cleaned):
            return "change_details"

    # Questions and reported/past statements (e.g. "I said yes yesterday",
    # "What happens if I say yes?") must NEVER authorize a write.
    for pat in _QUESTION_OR_REPORTED_PATTERNS:
        if pat.search(cleaned):
            return "ambiguous"

    for pat in _CONFIRM_PATTERNS:
        if pat.match(cleaned) or pat.match(stripped):
            return "confirm"

    return "ambiguous"


def compute_request_fingerprint(
    *,
    organization_id: str,
    agent_id: str,
    slot_id: str,
    service_name: str,
    customer_name: str,
) -> str:
    """SHA-256 fingerprint of the canonical booking payload for idempotency checks."""
    canonical = json.dumps(
        {
            "organization_id": organization_id,
            "agent_id": agent_id,
            "slot_id": slot_id,
            "service_name": service_name.strip().lower(),
            "customer_name": re.sub(r"\s+", " ", customer_name.strip().lower()),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def generate_booking_reference() -> str:
    """Generate a compact human-readable unique booking reference (e.g. AV-7K3M9P)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    suffix = "".join(secrets.choice(alphabet) for _ in range(6))
    return f"AV-{suffix}"


@dataclass(slots=True)
class OfferedSlot:
    option: int
    slot_id: str
    provider_name: str
    service_name: str
    starts_at: datetime
    ends_at: datetime
    local_date: str
    local_time: str


@dataclass(slots=True)
class OfferedProperty:
    option: int
    property_id: str
    listing_reference: str
    title: str
    city: str
    location: str
    bedrooms: int
    price_inr: int
    availability_status: str


@dataclass(slots=True)
class PendingBookingConfirmation:
    confirmation_id: str
    session_id: str
    user_id: str
    organization_id: str
    agent_id: str
    originating_turn_id: int
    selected_slot_id: str
    provider_name: str
    service_name: str
    customer_name: str
    customer_phone: str | None
    local_date: str
    local_time: str
    starts_at_iso: str
    idempotency_key: str
    request_fingerprint: str
    created_at: float
    expires_at: float
    summary_delivered: bool = False
    summary_generation_id: int | None = None
    state: ConfirmationState = "awaiting_confirmation"
    booking_reference: str | None = None
    last_error: str | None = None

    def is_expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.monotonic()) >= self.expires_at

    def summary_sentence(self) -> str:
        return (
            f"Shall I confirm a {self.service_name.lower()} for {self.customer_name} "
            f"with {self.provider_name} on {self.local_date} at {self.local_time}?"
        )

    def to_event_payload(self) -> dict[str, Any]:
        return {
            "confirmation_id": self.confirmation_id,
            "confirmation_state": self.state,
            "service_name": self.service_name,
            "provider_name": self.provider_name,
            "local_date": self.local_date,
            "local_time": self.local_time,
            "booking_reference": self.booking_reference,
        }


@dataclass(slots=True)
class SessionToolMemory:
    """Bounded per-session state for offered slots, properties, and one pending booking."""

    session_id: str
    user_id: str
    organization_id: str
    agent_id: str
    confirmation_ttl_seconds: int = 120
    recent_slots: list[OfferedSlot] = field(default_factory=list)
    recent_properties: list[OfferedProperty] = field(default_factory=list)
    pending_booking: PendingBookingConfirmation | None = None
    last_committed_booking: dict[str, Any] | None = None

    def set_recent_slots(self, slots: list[OfferedSlot]) -> None:
        self.recent_slots = slots[:5]

    def resolve_slot_option(self, option: int) -> OfferedSlot | None:
        if not self.recent_slots:
            return None
        if option == -1:
            return self.recent_slots[-1]
        for slot in self.recent_slots:
            if slot.option == option:
                return slot
        return None

    def set_recent_properties(self, properties: list[OfferedProperty]) -> None:
        self.recent_properties = properties[:5]

    def resolve_property_option(self, option: int) -> OfferedProperty | None:
        if not self.recent_properties:
            return None
        if option == -1:
            return self.recent_properties[-1]
        for prop in self.recent_properties:
            if prop.option == option:
                return prop
        return None

    def active_confirmation(self, now: float | None = None) -> PendingBookingConfirmation | None:
        pending = self.pending_booking
        if pending is None:
            return None
        if pending.state in ("awaiting_confirmation", "confirmed") and pending.is_expired(now):
            pending.state = "expired"
            return None
        if pending.state not in ("awaiting_confirmation", "confirmed", "executing"):
            return None
        return pending

    def create_pending_confirmation(
        self,
        *,
        originating_turn_id: int,
        slot: OfferedSlot,
        service_name: str,
        customer_name: str,
        customer_phone: str | None = None,
    ) -> PendingBookingConfirmation:
        """Replace any prior pending confirmation with a fresh server-owned intent."""
        now = time.monotonic()
        fingerprint = compute_request_fingerprint(
            organization_id=self.organization_id,
            agent_id=self.agent_id,
            slot_id=slot.slot_id,
            service_name=service_name,
            customer_name=customer_name,
        )
        confirmation = PendingBookingConfirmation(
            confirmation_id=f"cfm_{secrets.token_urlsafe(12)}",
            session_id=self.session_id,
            user_id=self.user_id,
            organization_id=self.organization_id,
            agent_id=self.agent_id,
            originating_turn_id=originating_turn_id,
            selected_slot_id=slot.slot_id,
            provider_name=slot.provider_name,
            service_name=service_name,
            customer_name=customer_name.strip(),
            customer_phone=customer_phone.strip() if customer_phone else None,
            local_date=slot.local_date,
            local_time=slot.local_time,
            starts_at_iso=slot.starts_at.isoformat(),
            idempotency_key=f"bk_{uuid.uuid4().hex}",
            request_fingerprint=fingerprint,
            created_at=now,
            expires_at=now + self.confirmation_ttl_seconds,
            summary_delivered=False,
            state="awaiting_confirmation",
        )
        self.pending_booking = confirmation
        return confirmation

    def invalidate_pending(self, new_state: ConfirmationState = "declined") -> PendingBookingConfirmation | None:
        pending = self.pending_booking
        if pending is None:
            return None
        if pending.state in ("awaiting_confirmation", "confirmed", "collecting_details"):
            pending.state = new_state
        return pending

    def clear(self) -> None:
        """Release all session-local references and pending confirmation state."""
        self.recent_slots.clear()
        self.recent_properties.clear()
        self.pending_booking = None
        self.last_committed_booking = None
