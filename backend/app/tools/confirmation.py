"""Minimal authoritative session state and two-phase approval tracking."""

from __future__ import annotations

import hashlib
import json
import time
import unicodedata
import uuid

from app.tools.spoken import (
    format_booking_approval_prompt,
    format_cancellation_approval_prompt,
)
from dataclasses import dataclass, field
from typing import Literal

ConfirmationState = Literal[
    "awaiting_confirmation",
    "executing",
    "confirmed",
    "cancelled",
    "expired",
    "failed",
]

_AFFIRMATIVE_EXACT = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "ok",
        "okay",
        "confirm",
        "confirmed",
        "please do",
        "go ahead",
        "yes please",
        "yes go ahead",
        "yes confirm",
        "yes confirm it",
        "yes book it",
        "book it",
        "please book it",
        "yes cancel it",
        "cancel it",
        "please cancel it",
        "confirm cancellation",
        "confirm booking",
        "sounds good",
        "that works",
        "correct",
        "right",
    }
)

_NEGATIVE_EXACT = frozenset(
    {
        "no",
        "nope",
        "nah",
        "no thanks",
        "no thank you",
        "do not",
        "don't",
        "dont",
        "never mind",
        "nevermind",
        "cancel that",
        "stop",
        "don't book",
        "dont book",
        "don't book it",
        "do not book",
        "do not book it",
        "don't cancel",
        "dont cancel",
        "don't cancel it",
        "do not cancel",
        "do not cancel it",
        "keep it",
        "keep the appointment",
    }
)


def _norm_approval_text(text: str) -> str:
    raw = (text or "").lower()
    stripped = raw.translate(str.maketrans({ch: " " for ch in ".,!?;:\"'" }))
    tokens = stripped.split()
    # Collapse consecutive identical tokens (e.g. "yes yes" -> "yes") as general normalization.
    deduped = [tok for idx, tok in enumerate(tokens) if idx == 0 or tok != tokens[idx - 1]]
    return " ".join(deduped)


def normalize_name_for_match(raw: str) -> str:
    """Unicode-safe name normalization that also collapses spelled single letters."""
    decomposed = unicodedata.normalize("NFKD", (raw or "").strip())
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = " ".join(
        no_marks.translate(str.maketrans({ch: " " for ch in "-.,!?;:\"'"})).casefold().split()
    )
    if not cleaned:
        return ""
    tokens = cleaned.split()
    if len(tokens) >= 2 and all(len(t) == 1 and t.isalpha() for t in tokens):
        return "".join(tokens)
    return cleaned


def is_explicit_approval(text: str) -> bool:
    """Return True only for short, unambiguous explicit approval phrases."""
    return _norm_approval_text(text) in _AFFIRMATIVE_EXACT


def is_explicit_decline(text: str) -> bool:
    """Return True only for short, unambiguous explicit decline phrases."""
    return _norm_approval_text(text) in _NEGATIVE_EXACT


def compute_request_fingerprint(
    *,
    action: str,
    organization_id: str,
    agent_id: str,
    slot_id: str,
    patient_name: str,
    patient_phone: str | None = None,
) -> str:
    payload = json.dumps(
        {
            "action": action,
            "org": organization_id,
            "agent": agent_id,
            "slot": slot_id,
            "patient": patient_name.strip().lower(),
            "phone": (patient_phone or "").strip(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def generate_booking_reference() -> str:
    return f"AV-{uuid.uuid4().hex[:6].upper()}"


@dataclass(frozen=True, slots=True)
class OfferedSlot:
    slot_id: str
    date: str
    start_time: str
    end_time: str
    doctor: str
    service: str
    option: int = 0


@dataclass(frozen=True, slots=True)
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
class SessionBookingRecord:
    booking_reference: str
    slot_id: str
    session_id: str
    patient_name: str
    doctor: str
    service: str
    date: str
    start_time: str
    end_time: str
    status: Literal["confirmed", "cancelled"] = "confirmed"


@dataclass(slots=True)
class PendingBookingConfirmation:
    confirmation_id: str
    proposal_revision: int
    session_id: str
    user_id: str
    organization_id: str
    agent_id: str
    slot_id: str
    patient_name: str
    doctor: str
    service: str
    date: str
    start_time: str
    end_time: str
    request_fingerprint: str
    idempotency_key: str
    expires_at: float
    patient_phone: str | None = None
    state: ConfirmationState = "awaiting_confirmation"
    summary_generation_id: int | None = None
    summary_turn_id: str | None = None
    summary_delivered: bool = False
    summary_delivery_verified: bool = False
    delivery_status: str = "pending"
    approved_turn_id: str | None = None

    def is_expired(self, now: float | None = None) -> bool:
        return (time.monotonic() if now is None else now) >= self.expires_at

    def is_after_summary_turn(self, turn_id: int | str | None) -> bool:
        if turn_id is None:
            return False
        if self.summary_turn_id is None:
            return True
        cur = str(turn_id)
        if cur.isdigit() and self.summary_turn_id.isdigit():
            return int(cur) > int(self.summary_turn_id)
        return cur != self.summary_turn_id

    def mark_summary_queued(self, generation_id: int, *, turn_id: int | str | None = None) -> None:
        self.summary_generation_id = generation_id
        if turn_id is not None:
            self.summary_turn_id = str(turn_id)
        self.summary_delivered = False
        self.summary_delivery_verified = False
        self.delivery_status = "queued"

    def mark_summary_delivered(self, generation_id: int | None = None) -> bool:
        if generation_id is not None and self.summary_generation_id is not None:
            if generation_id != self.summary_generation_id:
                return False
        self.summary_delivered = True
        self.summary_delivery_verified = True
        self.delivery_status = "delivered"
        return True

    def mark_summary_tx_completed(self, generation_id: int) -> None:
        if self.summary_generation_id == generation_id:
            self.delivery_status = "tx_completed"

    def mark_summary_interrupted(self, generation_id: int) -> None:
        if self.summary_generation_id == generation_id:
            self.summary_delivered = False
            self.summary_delivery_verified = False
            self.delivery_status = "interrupted"

    def mark_summary_playback_verified(
        self,
        generation_id: int,
        *,
        session_id: str | None = None,
    ) -> tuple[bool, str | None]:
        if session_id is not None and session_id != self.session_id:
            return False, "session_mismatch"
        if self.summary_generation_id != generation_id:
            return False, "generation_mismatch"
        if self.delivery_status == "interrupted":
            return False, "summary_interrupted"
        self.mark_summary_delivered(generation_id)
        return True, None

    def is_delivery_verified(self) -> bool:
        return self.summary_delivered and self.summary_delivery_verified

    def summary_prompt(self) -> str:
        return format_booking_approval_prompt(
            service=self.service,
            doctor=self.doctor,
            patient_name=self.patient_name,
            iso_date=self.date,
            start_time=self.start_time,
        )

    def to_public_dict(self) -> dict[str, str | int | None]:
        return {
            "confirmation_id": self.confirmation_id,
            "proposal_revision": self.proposal_revision,
            "slot_id": self.slot_id,
            "patient_name": self.patient_name,
            "doctor": self.doctor,
            "service": self.service,
            "date": self.date,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "patient_phone": self.patient_phone,
        }


@dataclass(slots=True)
class PendingCancellationConfirmation:
    confirmation_id: str
    proposal_revision: int
    session_id: str
    user_id: str
    organization_id: str
    agent_id: str
    booking_reference: str
    slot_id: str
    patient_name: str
    doctor: str
    service: str
    date: str
    start_time: str
    end_time: str
    expires_at: float
    reason: str | None = None
    state: ConfirmationState = "awaiting_confirmation"
    summary_generation_id: int | None = None
    summary_turn_id: str | None = None
    summary_delivered: bool = False
    summary_delivery_verified: bool = False
    delivery_status: str = "pending"
    approved_turn_id: str | None = None

    def is_expired(self, now: float | None = None) -> bool:
        return (time.monotonic() if now is None else now) >= self.expires_at

    def is_after_summary_turn(self, turn_id: int | str | None) -> bool:
        if turn_id is None:
            return False
        if self.summary_turn_id is None:
            return True
        cur = str(turn_id)
        if cur.isdigit() and self.summary_turn_id.isdigit():
            return int(cur) > int(self.summary_turn_id)
        return cur != self.summary_turn_id

    def mark_summary_queued(self, generation_id: int, *, turn_id: int | str | None = None) -> None:
        self.summary_generation_id = generation_id
        if turn_id is not None:
            self.summary_turn_id = str(turn_id)
        self.summary_delivered = False
        self.summary_delivery_verified = False
        self.delivery_status = "queued"

    def mark_summary_delivered(self, generation_id: int | None = None) -> bool:
        if generation_id is not None and self.summary_generation_id is not None:
            if generation_id != self.summary_generation_id:
                return False
        self.summary_delivered = True
        self.summary_delivery_verified = True
        self.delivery_status = "delivered"
        return True

    def mark_summary_tx_completed(self, generation_id: int) -> None:
        if self.summary_generation_id == generation_id:
            self.delivery_status = "tx_completed"

    def mark_summary_interrupted(self, generation_id: int) -> None:
        if self.summary_generation_id == generation_id:
            self.summary_delivered = False
            self.summary_delivery_verified = False
            self.delivery_status = "interrupted"

    def mark_summary_playback_verified(
        self,
        generation_id: int,
        *,
        session_id: str | None = None,
    ) -> tuple[bool, str | None]:
        if session_id is not None and session_id != self.session_id:
            return False, "session_mismatch"
        if self.summary_generation_id != generation_id:
            return False, "generation_mismatch"
        if self.delivery_status == "interrupted":
            return False, "summary_interrupted"
        self.mark_summary_delivered(generation_id)
        return True, None

    def is_delivery_verified(self) -> bool:
        return self.summary_delivered and self.summary_delivery_verified

    def summary_prompt(self, *, include_reference: bool = False) -> str:
        return format_cancellation_approval_prompt(
            booking_reference=self.booking_reference,
            service=self.service,
            doctor=self.doctor,
            patient_name=self.patient_name,
            iso_date=self.date,
            start_time=self.start_time,
            include_reference=include_reference,
        )

    def to_public_dict(self) -> dict[str, str | int | None]:
        return {
            "confirmation_id": self.confirmation_id,
            "proposal_revision": self.proposal_revision,
            "booking_reference": self.booking_reference,
            "slot_id": self.slot_id,
            "patient_name": self.patient_name,
            "doctor": self.doctor,
            "service": self.service,
            "date": self.date,
            "start_time": self.start_time,
            "end_time": self.end_time,
        }


@dataclass(slots=True)
class SessionToolMemory:
    """Minimal authoritative state required for safe tool execution and approvals."""

    session_id: str
    user_id: str
    organization_id: str
    agent_id: str
    confirmation_ttl_seconds: float = 120.0
    offered_slots: dict[str, OfferedSlot] = field(default_factory=dict)
    pending_confirmation: PendingBookingConfirmation | None = None
    pending_cancellation: PendingCancellationConfirmation | None = None
    session_bookings: dict[str, SessionBookingRecord] = field(default_factory=dict)
    # Minimal real-estate lookup state (kept isolated for real-estate tools).
    recent_properties: list[OfferedProperty] = field(default_factory=list)
    _proposal_revision: int = 0
    _cancel_revision: int = 0
    last_proposal_reused: bool = False
    last_cancel_reused: bool = False
    executed_tool_calls: set[str] = field(default_factory=set)
    # VAD / final-transcript timing guards so a resumed speech segment cannot
    # be mistaken for an already-finalized confirmation utterance.
    confirmation_pending_speech_segment: bool = False
    last_vad_start_at: float | None = None
    last_final_transcript_at: float | None = None

    def record_offered_slots(self, slots: list[dict[str, str]]) -> None:
        for idx, s in enumerate(slots, start=1):
            sid = str(s.get("slot_id") or "").strip()
            if not sid:
                continue
            self.offered_slots[sid] = OfferedSlot(
                slot_id=sid,
                date=str(s.get("date") or ""),
                start_time=str(s.get("start_time") or ""),
                end_time=str(s.get("end_time") or ""),
                doctor=str(s.get("doctor") or ""),
                service=str(s.get("service") or ""),
                option=idx,
            )

    def get_offered_slot(self, slot_id: str) -> OfferedSlot | None:
        return self.offered_slots.get(slot_id.strip())

    def set_pending_booking(
        self,
        *,
        slot: OfferedSlot,
        patient_name: str,
        patient_phone: str | None = None,
    ) -> PendingBookingConfirmation:
        fingerprint = compute_request_fingerprint(
            action="book_appointment",
            organization_id=self.organization_id,
            agent_id=self.agent_id,
            slot_id=slot.slot_id,
            patient_name=patient_name,
            patient_phone=patient_phone,
        )
        # Reuse the active proposal if material booking details are identical.
        existing = self.active_confirmation()
        if (
            existing is not None
            and existing.state == "awaiting_confirmation"
            and existing.request_fingerprint == fingerprint
        ):
            self.last_proposal_reused = True
            return existing
        # Material details changed: invalidate previous pending booking proposal.
        if existing is not None and existing.state == "awaiting_confirmation":
            existing.state = "cancelled"
        self.last_proposal_reused = False
        self._proposal_revision += 1
        conf_id = uuid.uuid4().hex[:12]
        pending = PendingBookingConfirmation(
            confirmation_id=conf_id,
            proposal_revision=self._proposal_revision,
            session_id=self.session_id,
            user_id=self.user_id,
            organization_id=self.organization_id,
            agent_id=self.agent_id,
            slot_id=slot.slot_id,
            patient_name=patient_name.strip(),
            patient_phone=patient_phone.strip() if patient_phone and patient_phone.strip() else None,
            doctor=slot.doctor,
            service=slot.service,
            date=slot.date,
            start_time=slot.start_time,
            end_time=slot.end_time,
            request_fingerprint=fingerprint,
            idempotency_key=f"{self.session_id}:{conf_id}",
            expires_at=time.monotonic() + self.confirmation_ttl_seconds,
        )
        self.pending_confirmation = pending
        return pending

    def active_confirmation(self, now: float | None = None) -> PendingBookingConfirmation | None:
        p = self.pending_confirmation
        if p is None:
            return None
        if p.state == "awaiting_confirmation" and p.is_expired(now):
            p.state = "expired"
            return None
        if p.state in ("awaiting_confirmation", "executing"):
            return p
        return None

    def clear_pending_booking(self, new_state: ConfirmationState = "cancelled") -> None:
        if self.pending_confirmation is not None and self.pending_confirmation.state == "awaiting_confirmation":
            self.pending_confirmation.state = new_state
        self.confirmation_pending_speech_segment = False

    def set_pending_cancellation(
        self,
        *,
        booking: SessionBookingRecord,
        reason: str | None = None,
    ) -> PendingCancellationConfirmation:
        existing = self.active_cancellation()
        if (
            existing is not None
            and existing.state == "awaiting_confirmation"
            and existing.booking_reference == booking.booking_reference
        ):
            self.last_cancel_reused = True
            return existing
        if existing is not None and existing.state == "awaiting_confirmation":
            existing.state = "cancelled"
        self.last_cancel_reused = False
        self._cancel_revision += 1
        conf_id = uuid.uuid4().hex[:12]
        pending = PendingCancellationConfirmation(
            confirmation_id=conf_id,
            proposal_revision=self._cancel_revision,
            session_id=self.session_id,
            user_id=self.user_id,
            organization_id=self.organization_id,
            agent_id=self.agent_id,
            booking_reference=booking.booking_reference,
            slot_id=booking.slot_id,
            patient_name=booking.patient_name,
            doctor=booking.doctor,
            service=booking.service,
            date=booking.date,
            start_time=booking.start_time,
            end_time=booking.end_time,
            reason=reason.strip() if reason and reason.strip() else None,
            expires_at=time.monotonic() + self.confirmation_ttl_seconds,
        )
        self.pending_cancellation = pending
        return pending

    def active_cancellation(self, now: float | None = None) -> PendingCancellationConfirmation | None:
        p = self.pending_cancellation
        if p is None:
            return None
        if p.state == "awaiting_confirmation" and p.is_expired(now):
            p.state = "expired"
            return None
        if p.state in ("awaiting_confirmation", "executing"):
            return p
        return None

    def clear_pending_cancellation(self, new_state: ConfirmationState = "cancelled") -> None:
        if self.pending_cancellation is not None and self.pending_cancellation.state == "awaiting_confirmation":
            self.pending_cancellation.state = new_state

    def record_session_booking(self, booking_dict: dict[str, str]) -> SessionBookingRecord:
        rec = SessionBookingRecord(
            booking_reference=str(booking_dict["booking_reference"]).upper(),
            slot_id=str(booking_dict["slot_id"]),
            session_id=self.session_id,
            patient_name=str(booking_dict["patient_name"]),
            doctor=str(booking_dict["doctor"]),
            service=str(booking_dict["service"]),
            date=str(booking_dict["date"]),
            start_time=str(booking_dict["start_time"]),
            end_time=str(booking_dict["end_time"]),
            status="confirmed",
        )
        self.session_bookings[rec.booking_reference] = rec
        return rec

    def get_session_booking(self, booking_reference: str) -> SessionBookingRecord | None:
        return self.session_bookings.get(booking_reference.strip().upper())

    def mark_summary_delivered_for_generation(self, generation_id: int) -> None:
        if self.pending_confirmation is not None:
            self.pending_confirmation.mark_summary_delivered(generation_id)
        if self.pending_cancellation is not None:
            self.pending_cancellation.mark_summary_delivered(generation_id)

    # Real-estate compatibility helpers.
    def set_recent_properties(self, props: list[OfferedProperty]) -> None:
        self.recent_properties = list(props)

    @property
    def presented_properties(self) -> list[OfferedProperty]:
        return self.recent_properties

    @property
    def property_presentation_complete(self) -> bool:
        return True

    def resolve_property_option(self, option: int) -> OfferedProperty | None:
        for prop in self.recent_properties:
            if prop.option == option:
                return prop
        return None

    def clear(self) -> None:
        """Release all session-local state and pending approvals on cleanup."""
        self.offered_slots.clear()
        self.session_bookings.clear()
        self.recent_properties.clear()
        self.executed_tool_calls.clear()
        self.pending_confirmation = None
        self.pending_cancellation = None
        self.confirmation_pending_speech_segment = False
        self.last_vad_start_at = None
        self.last_final_transcript_at = None


def format_session_state_note(memory: SessionToolMemory | None) -> str:
    """Render a compact, authoritative snapshot of current-session facts for the LLM."""
    if memory is None:
        return ""
    lines: list[str] = []
    if memory.session_bookings:
        lines.append("Verified bookings created in this call:")
        for rec in memory.session_bookings.values():
            lines.append(
                f"- Reference {rec.booking_reference}: status={rec.status}, "
                f"patient={rec.patient_name}, service={rec.service}, "
                f"doctor={rec.doctor}, date={rec.date}, time={rec.start_time}"
            )
    pending_b = memory.active_confirmation()
    if pending_b is not None:
        lines.append(
            f"Pending booking awaiting caller approval (NOT yet booked): "
            f"confirmation_id={pending_b.confirmation_id}, proposal_revision={pending_b.proposal_revision}, "
            f"slot_id={pending_b.slot_id}, patient={pending_b.patient_name}, "
            f"service={pending_b.service}, doctor={pending_b.doctor}, "
            f"date={pending_b.date}, time={pending_b.start_time}, "
            f"state={pending_b.state}, summary_verified={str(pending_b.is_delivery_verified()).lower()}."
        )
    pending_c = memory.active_cancellation()
    if pending_c is not None:
        lines.append(
            f"Pending cancellation awaiting caller approval (NOT yet cancelled): "
            f"confirmation_id={pending_c.confirmation_id}, proposal_revision={pending_c.proposal_revision}, "
            f"reference={pending_c.booking_reference}, patient={pending_c.patient_name}, "
            f"doctor={pending_c.doctor}, date={pending_c.date}, time={pending_c.start_time}, "
            f"state={pending_c.state}, summary_verified={str(pending_c.is_delivery_verified()).lower()}."
        )
    if memory.offered_slots and not lines:
        slot_summaries = [
            f"{s.slot_id} ({s.service} with {s.doctor} on {s.date} at {s.start_time})"
            for s in list(memory.offered_slots.values())[:3]
        ]
        lines.append("Recently offered slots: " + "; ".join(slot_summaries))
    if not lines:
        return ""
    return "Current session state (authoritative server record):\n" + "\n".join(lines)
