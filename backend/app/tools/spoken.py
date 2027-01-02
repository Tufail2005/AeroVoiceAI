"""Minimal deterministic spoken rendering for approval prompts and transaction outcomes."""

from __future__ import annotations

from datetime import date, time
from typing import Any


def format_spoken_date(raw_date: str | None) -> str:
    """Convert an ISO date ('YYYY-MM-DD') to natural spoken form ('Wednesday, 30 December')."""
    text = (raw_date or "").strip()
    if not text:
        return ""
    try:
        d = date.fromisoformat(text)
    except ValueError:
        return text
    return f"{d.strftime('%A')}, {d.day} {d.strftime('%B')}"


def format_spoken_doctor(doctor: str | None) -> str:
    """Expand 'Dr.' abbreviation to 'Doctor' for natural TTS pronunciation."""
    text = (doctor or "").strip()
    if not text:
        return ""
    for prefix in ("Dr. ", "dr. ", "Dr ", "dr "):
        if text.startswith(prefix):
            return "Doctor " + text[len(prefix) :].strip()
    return text


def format_spoken_time(raw_time: str | None) -> str:
    """Normalize 12-hour or 24-hour times for natural speech (e.g. '5:00 PM' -> '5 PM')."""
    text = " ".join((raw_time or "").strip().split())
    if not text:
        return ""
    upper = text.upper()
    if upper in ("12:00 PM", "12:00PM", "12 PM"):
        return "12 noon"
    if upper in ("12:00 AM", "12:00AM", "12 AM", "00:00", "0:00"):
        return "12 midnight"
    # Strip ':00' minutes on sharp hours for natural speech ('5:00 PM' -> '5 PM').
    if ":00 " in upper:
        return upper.replace(":00 ", " ")
    # Parse HH:MM 24-hour format if no AM/PM suffix is present.
    if "AM" not in upper and "PM" not in upper and ":" in upper:
        parts = upper.split(":", 1)
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            t = time(int(parts[0]) % 24, int(parts[1]) % 60)
            if t.hour == 12 and t.minute == 0:
                return "12 noon"
            if t.hour == 0 and t.minute == 0:
                return "12 midnight"
            h12 = t.hour % 12 or 12
            ampm = "AM" if t.hour < 12 else "PM"
            return f"{h12} {ampm}" if t.minute == 0 else f"{h12}:{t.minute:02d} {ampm}"
    return text


def format_spoken_reference(ref: str | None) -> str:
    """Format a booking reference clearly for speech while preserving exact characters."""
    text = (ref or "").strip().upper()
    if not text:
        return ""
    return text


def format_booking_approval_prompt(
    *,
    service: str,
    doctor: str,
    patient_name: str,
    iso_date: str,
    start_time: str,
) -> str:
    svc = (service or "consultation").strip().lower()
    doc = format_spoken_doctor(doctor)
    spoken_date = format_spoken_date(iso_date)
    spoken_time = format_spoken_time(start_time)
    patient = (patient_name or "").strip()
    return f"Shall I book a {svc} for {patient} with {doc} on {spoken_date} at {spoken_time}?"


def format_cancellation_approval_prompt(
    *,
    booking_reference: str,
    service: str,
    doctor: str,
    patient_name: str,
    iso_date: str,
    start_time: str,
    include_reference: bool = False,
) -> str:
    ref = format_spoken_reference(booking_reference)
    svc = (service or "consultation").strip().lower()
    doc = format_spoken_doctor(doctor)
    spoken_date = format_spoken_date(iso_date)
    spoken_time = format_spoken_time(start_time)
    patient = (patient_name or "").strip()
    subject = f"{patient}'s {svc}" if patient else f"the {svc}"
    if include_reference and ref:
        return (
            f"Shall I cancel appointment {ref}, {subject} with {doc} "
            f"on {spoken_date} at {spoken_time}?"
        )
    return f"Shall I cancel {subject} with {doc} on {spoken_date} at {spoken_time}?"


def format_booking_confirmed_message(
    *,
    booking_reference: str,
    service: str,
    doctor: str,
    patient_name: str,
    iso_date: str,
    start_time: str,
) -> str:
    ref = format_spoken_reference(booking_reference)
    svc = (service or "consultation").strip().lower()
    doc = format_spoken_doctor(doctor)
    spoken_date = format_spoken_date(iso_date)
    spoken_time = format_spoken_time(start_time)
    patient = (patient_name or "").strip()
    return (
        f"Your {svc} for {patient} with {doc} on {spoken_date} at {spoken_time} "
        f"is confirmed. Your booking reference is {ref}."
    )


def format_cancellation_confirmed_message(*, booking_reference: str) -> str:
    ref = format_spoken_reference(booking_reference)
    return f"Your appointment {ref} has been cancelled and the slot is now available again."


def _format_relative_spoken_date(
    raw_date: str | None,
    *,
    timezone_name: str = "Asia/Kolkata",
    now_date: date | None = None,
) -> str:
    """Return 'Today', 'Tomorrow', or natural spoken date in the business timezone."""
    text = (raw_date or "").strip()
    if not text:
        return ""
    try:
        d = date.fromisoformat(text)
    except ValueError:
        return text
    if now_date is None:
        from datetime import datetime
        from app.tools.schemas import get_business_tz

        now_date = datetime.now(tz=get_business_tz(timezone_name)).date()
    if d == now_date:
        return "Today"
    delta = (d - now_date).days
    if delta == 1:
        return "Tomorrow"
    return f"{d.strftime('%A')}, {d.day} {d.strftime('%B')}"


def _format_spoken_service_short(service: str | None) -> str:
    svc = (service or "consultation").strip().lower()
    if svc == "general consultation":
        return "consultation"
    return svc


def _join_spoken_list(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def format_availability_message(
    result: dict[str, Any],
    *,
    timezone_name: str = "Asia/Kolkata",
    now_date: date | None = None,
) -> str | None:
    """Render live appointment availability slots directly in chronological order."""
    status = str(result.get("status") or "")
    if status == "invalid_date":
        return str(result.get("message") or "").strip() or None
    slots = result.get("slots")
    if not isinstance(slots, list) or not slots:
        req_date = result.get("requested_date")
        if isinstance(req_date, str) and req_date.strip():
            day_label = _format_relative_spoken_date(
                req_date, timezone_name=timezone_name, now_date=now_date
            )
            return (
                f"I don't see any available appointments for {day_label}. "
                "Would you like me to check another day?"
            )
        return (
            "I don't see any available appointments for that request. "
            "Would you like me to check another day or doctor?"
        )

    # Group consecutive slots sharing (date, doctor, service) while preserving order.
    groups: list[tuple[str, str, str, list[str]]] = []
    for raw_slot in slots:
        if not isinstance(raw_slot, dict):
            continue
        iso_date = str(raw_slot.get("date") or "").strip()
        doctor = format_spoken_doctor(str(raw_slot.get("doctor") or "").strip())
        service = _format_spoken_service_short(str(raw_slot.get("service") or ""))
        t_label = format_spoken_time(str(raw_slot.get("start_time") or "").strip())
        if not t_label:
            continue
        if groups and groups[-1][0] == iso_date and groups[-1][1] == doctor and groups[-1][2] == service:
            groups[-1][3].append(t_label)
        else:
            groups.append((iso_date, doctor, service, [t_label]))

    if not groups:
        return None

    sentences: list[str] = []
    seen_service: str | None = None
    for iso_date, doctor, service, times in groups:
        day_label = _format_relative_spoken_date(
            iso_date, timezone_name=timezone_name, now_date=now_date
        )
        times_str = _join_spoken_list(times)
        prefix = f"{day_label}, {doctor} has" if day_label else f"{doctor} has"
        if len(times) == 1:
            sentences.append(f"{prefix} a {service} at {times_str}.")
        elif service == seen_service:
            sentences.append(f"{prefix} {times_str}.")
        else:
            sentences.append(f"{prefix} a {service} at {times_str}.")
        seen_service = service

    if len(groups) == 1 and len(groups[0][3]) == 1:
        sentences.append("Would you like to book it?")
    else:
        sentences.append("Which works best?")
    return " ".join(sentences)


def render_spoken_tool_result(
    tool_name: str,
    result: dict[str, Any] | None,
    *,
    timezone_name: str = "Asia/Kolkata",
) -> str | None:
    """Return exact spoken text for transaction approvals/outcomes and availability lookups.

    Returns ``None`` for ``search_knowledge`` and real-estate reads so native LLM
    tool-result continuation synthesizes natural language from retrieved evidence.
    """
    if not isinstance(result, dict):
        return None
    status = str(result.get("status") or "")

    if status in ("unauthorized", "limit_exceeded", "duplicate_suppressed", "policy_blocked"):
        msg = str(result.get("message") or "").strip()
        return msg or None

    if tool_name == "check_appointment_availability":
        if status in ("available", "unavailable", "invalid_date"):
            return format_availability_message(result, timezone_name=timezone_name)
        return None

    if tool_name == "book_appointment":
        if status == "confirmation_required":
            if result.get("reused") and result.get("already_delivered") and not result.get("replayed"):
                msg = str(result.get("message") or "").strip()
                if msg:
                    return msg
            return str(result.get("confirmation_prompt") or "").strip() or None
        if status == "booked":
            ref = str(result.get("booking_reference") or "").strip()
            msg = str(result.get("message") or "").strip()
            if msg and ref and ref in msg:
                return msg
            if ref:
                return f"Your appointment is confirmed. Your booking reference is {ref}."
        if status in (
            "slot_conflict",
            "slot_expired",
            "slot_not_found",
            "confirmation_not_delivered",
            "already_executing",
            "no_pending_confirmation",
            "consent_unverified",
            "booking_declined",
            "awaiting_confirmation",
            "invalid_patient_name",
        ):
            return str(result.get("message") or "").strip() or None

    if tool_name == "cancel_appointment":
        if status == "cancellation_confirmation_required":
            if result.get("reused") and result.get("already_delivered") and not result.get("replayed"):
                msg = str(result.get("message") or "").strip()
                if msg:
                    return msg
            return str(result.get("confirmation_prompt") or "").strip() or None
        if status == "cancelled":
            ref = str(result.get("booking_reference") or "").strip()
            if ref:
                return format_cancellation_confirmed_message(booking_reference=ref)
            return "Your appointment has been cancelled."
        if status in (
            "unauthorized_target",
            "already_cancelled",
            "booking_not_found",
            "booking_expired",
            "confirmation_not_delivered",
            "already_executing",
            "no_pending_cancellation",
            "consent_unverified",
            "cancellation_declined",
            "awaiting_confirmation",
        ):
            return str(result.get("message") or "").strip() or None

    return None
