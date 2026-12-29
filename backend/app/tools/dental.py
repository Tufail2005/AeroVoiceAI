"""Dental appointment availability, booking preparation, and transactional booking."""

import logging
import uuid
from datetime import UTC, datetime, time, timedelta
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Agent, AgentTool, Appointment, AppointmentSlot
from app.db.session import set_transaction_identity_and_agent
from app.tools.confirmation import (
    OfferedSlot,
    PendingBookingConfirmation,
    PendingCancellationConfirmation,
    SessionToolMemory,
    generate_booking_reference,
)
from app.tools.schemas import (
    ALLOWED_SERVICES,
    CancelAppointmentInput,
    CheckAppointmentAvailabilityInput,
    PrepareAppointmentBookingInput,
    get_business_tz,
    normalize_service_name,
    parse_time_token,
    resolve_local_date,
)

logger = logging.getLogger(__name__)

MAX_SPOKEN_SLOTS = 3


def _format_local_date(dt: datetime, tz: Any) -> str:
    local = dt.astimezone(tz)
    return local.strftime("%A, %d %B")


def _format_local_time(dt: datetime, tz: Any) -> str:
    local = dt.astimezone(tz)
    hour_12 = local.hour % 12 or 12
    ampm = "AM" if local.hour < 12 else "PM"
    return f"{hour_12}:{local.minute:02d} {ampm}"


def _slot_matches_period(local_hour: int, period: str) -> bool:
    if period == "morning":
        return 6 <= local_hour < 12
    if period == "afternoon":
        return 12 <= local_hour < 17
    if period == "evening":
        return 17 <= local_hour <= 22
    return True


_RANGE_AVAILABILITY_KEYWORDS = (
    "next available",
    "next opening",
    "soonest",
    "earliest",
    "any day",
    "any available",
    "upcoming",
    "availability",
    "first available",
)


def _is_range_availability_request(date_text: str) -> bool:
    norm = " ".join((date_text or "").strip().lower().split())
    if norm in ("next", "any", "soon"):
        return True
    return any(kw in norm for kw in _RANGE_AVAILABILITY_KEYWORDS)


def format_spoken_slot_choices(slots: list[dict[str, Any]]) -> str:
    """Deterministically format appointment choices in numbered spoken order.

    Includes each slot's service when offered options have distinct services so
    callers are never surprised by a treatment-specific appointment (F-12).
    """
    if not slots:
        return ""
    distinct_services = {
        str(s.get("service") or "").strip().lower()
        for s in slots
        if str(s.get("service") or "").strip()
    }
    show_service = len(distinct_services) > 1
    lines: list[str] = []
    for s in slots:
        svc = str(s.get("service") or "").strip()
        if show_service and svc:
            lines.append(f"{s['option']}. {s['time']} with {s['provider']} for {svc.lower()}")
        else:
            lines.append(f"{s['option']}. {s['time']} with {s['provider']}")
    return " ".join(lines) + "."


async def check_appointment_availability(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    args: CheckAppointmentAvailabilityInput,
    memory: SessionToolMemory,
    timezone_name: str = "Asia/Kolkata",
    now: datetime | None = None,
    set_identity: bool = True,
) -> dict[str, Any]:
    """Query live available dental slots for an exact date or a bounded upcoming range."""
    tz = get_business_tz(timezone_name)
    ref_now = (now or datetime.now(tz=tz)).astimezone(tz)

    is_range_query = _is_range_availability_request(args.date_text)
    date_source: str = "user_explicit"
    if is_range_query:
        target_date = ref_now.date()
        effective_search_days = max(args.search_days, 7)
    else:
        target_date, date_err = resolve_local_date(args.date_text, tz=tz, now=ref_now)
        if date_err == "past_date":
            return {
                "status": "invalid_date",
                "message": "That date is in the past. Please choose today or a future date.",
                "slots": [],
                "summary": "Past date rejected",
            }
        if date_err or target_date is None:
            return {
                "status": "invalid_date",
                "message": "I couldn't understand that date. Which day would you like to check?",
                "slots": [],
                "summary": "Date unclear",
            }
        effective_search_days = max(1, min(args.search_days, 7))
        if (
            memory.requested_date
            and args.date_text.strip() == memory.requested_date
            and memory.requested_date_source in ("user_explicit", "slot_derived", "session_preserved")
        ):
            date_source = "session_preserved"

    # Normalize service if provided.
    canonical_service: str | None = None
    if args.service_name and args.service_name.strip():
        canonical_service = normalize_service_name(args.service_name)
        if canonical_service is None:
            return {
                "status": "invalid_service",
                "message": (
                    f"We offer {', '.join(ALLOWED_SERVICES)}. Which service would you like?"
                ),
                "slots": [],
                "summary": "Unsupported service",
            }

    preferred_t: time | None = None
    if args.preferred_time and args.preferred_time.strip():
        preferred_t, is_ambiguous = parse_time_token(args.preferred_time)
        if preferred_t is None:
            return {
                "status": "clarification_needed",
                "message": "What time would you prefer? For example, 10 AM or 3 PM.",
                "slots": [],
                "summary": "Time unclear",
            }
        # Ambiguous hours like "3" with no AM/PM outside clear clinic hours: ask briefly.
        if is_ambiguous and args.period == "any":
            raw_lower = args.preferred_time.lower()
            if "am" not in raw_lower and "pm" not in raw_lower:
                h = preferred_t.hour - 12
                return {
                    "status": "clarification_needed",
                    "message": f"Would you prefer {h} AM or {h} PM?",
                    "slots": [],
                    "summary": "AM/PM clarification needed",
                }

    # Infer period from date_text if caller didn't split it cleanly.
    period = args.period
    if period == "any":
        dt_lower = args.date_text.lower()
        for candidate in ("morning", "afternoon", "evening"):
            if candidate in dt_lower:
                period = candidate
                break

    day_start_local = datetime.combine(target_date, time.min, tzinfo=tz)
    range_end_local = day_start_local + timedelta(days=effective_search_days)
    # Never offer slots in the past.
    effective_start_utc = max(day_start_local, ref_now).astimezone(UTC)
    range_end_utc = range_end_local.astimezone(UTC)

    if set_identity:
        await set_transaction_identity_and_agent(session, user_id, agent_id)

    # Fetch active slots without a confirmed appointment using LEFT OUTER JOIN.
    stmt = (
        select(AppointmentSlot)
        .outerjoin(
            Appointment,
            and_(
                Appointment.slot_id == AppointmentSlot.id,
                Appointment.status == "confirmed",
            ),
        )
        .where(
            AppointmentSlot.organization_id == organization_id,
            AppointmentSlot.agent_id == agent_id,
            AppointmentSlot.is_active.is_(True),
            AppointmentSlot.starts_at >= effective_start_utc,
            AppointmentSlot.starts_at < range_end_utc,
            Appointment.id.is_(None),
        )
        .order_by(AppointmentSlot.starts_at.asc())
        .limit(20)
    )
    if canonical_service is not None:
        stmt = stmt.where(AppointmentSlot.service_name == canonical_service)
    if args.provider_name and args.provider_name.strip():
        stmt = stmt.where(
            AppointmentSlot.provider_name.ilike(f"%{args.provider_name.strip()}%")
        )

    # Persist authoritative field-level constraints (never silently reset unrelated fields).
    if not is_range_query:
        changed_fields, _ = memory.update_constraints(
            requested_date=target_date.isoformat(),
            requested_date_source=date_source,  # type: ignore[arg-type]
            requested_date_text=target_date.strftime("%A, %d %B"),
            requested_period=period,
            requested_service=canonical_service,
            preferred_provider=(args.provider_name.strip() if args.provider_name and args.provider_name.strip() else None),
            preferred_time=(args.preferred_time.strip() if args.preferred_time and args.preferred_time.strip() else None),
            invalidate_approval=True,
        )
        if "requested_date" in changed_fields:
            memory.invalidate_incompatible_selection(reason="requested_date_changed")
    memory.clear_pending_availability_offer()

    rows = list((await session.execute(stmt)).scalars().all())
    if not rows:
        # Clear any stale incompatible snapshot so prior-date slots can NEVER be reused.
        memory.set_recent_slots(
            [],
            requested_date=None if is_range_query else target_date.isoformat(),
            search_days=effective_search_days,
            timezone_name=timezone_name,
            service_name=canonical_service,
            provider_name=(args.provider_name.strip() if args.provider_name and args.provider_name.strip() else None),
            period=period,
            searched_at=ref_now.isoformat(),
        )
        if effective_search_days > 1:
            return {
                "status": "unavailable",
                "date": f"next {effective_search_days} days",
                "search_days": effective_search_days,
                "slots": [],
                "message": (
                    f"There are no available slots in the next {effective_search_days} days. "
                    "Would you like to check a later date?"
                ),
                "summary": "0 available slots",
            }
        conflict_bits = []
        if canonical_service:
            conflict_bits.append(canonical_service.lower())
        if args.provider_name and args.provider_name.strip():
            conflict_bits.append(f"with {args.provider_name.strip()}")
        qualifier = f" for {' '.join(conflict_bits)}" if conflict_bits else ""
        return {
            "status": "unavailable",
            "date": target_date.strftime("%A, %d %B"),
            "requested_date": target_date.isoformat(),
            "search_days": 1,
            "slots": [],
            "message": f"I don't have an available slot{qualifier} on {target_date.strftime('%A, %d %B')}. Would you like another doctor or date?",
            "summary": "0 available slots",
        }

    # Filter by period and sort by proximity to preferred_time when supplied.
    filtered = [
        r for r in rows if _slot_matches_period(r.starts_at.astimezone(tz).hour, period)
    ]
    period_unavailable = period != "any" and not filtered
    exact_requested_unavailable = False
    if preferred_t is not None:
        target_minutes = preferred_t.hour * 60 + preferred_t.minute
        pool = filtered if filtered else rows
        pool_sorted = sorted(
            pool,
            key=lambda r: abs(
                (r.starts_at.astimezone(tz).hour * 60 + r.starts_at.astimezone(tz).minute)
                - target_minutes
            ),
        )
        closest_diff = abs(
            (
                pool_sorted[0].starts_at.astimezone(tz).hour * 60
                + pool_sorted[0].starts_at.astimezone(tz).minute
            )
            - target_minutes
        )
        if closest_diff > 15:
            exact_requested_unavailable = True
        selected = pool_sorted[:MAX_SPOKEN_SLOTS]
    else:
        selected = (filtered if filtered else rows)[:MAX_SPOKEN_SLOTS]

    offered: list[OfferedSlot] = []
    spoken_slots: list[dict[str, Any]] = []
    for idx, slot in enumerate(selected, start=1):
        local_date = _format_local_date(slot.starts_at, tz)
        local_time = _format_local_time(slot.starts_at, tz)
        business_local_date = slot.starts_at.astimezone(tz).date().isoformat()
        offered.append(
            OfferedSlot(
                option=idx,
                slot_id=str(slot.id),
                provider_name=slot.provider_name,
                service_name=slot.service_name,
                starts_at=slot.starts_at,
                ends_at=slot.ends_at,
                local_date=local_date,
                local_time=local_time,
                business_local_date=business_local_date,
                timezone_name=timezone_name,
            )
        )
        spoken_slots.append(
            {
                "option": idx,
                "date": local_date,
                "iso_date": business_local_date,
                "time": local_time,
                "provider": slot.provider_name,
                "service": slot.service_name,
            }
        )

    memory.set_recent_slots(
        offered,
        requested_date=None if is_range_query else target_date.isoformat(),
        search_days=effective_search_days,
        timezone_name=timezone_name,
        service_name=canonical_service,
        provider_name=(args.provider_name.strip() if args.provider_name and args.provider_name.strip() else None),
        period=period,
        searched_at=ref_now.isoformat(),
    )
    count = len(spoken_slots)
    spoken_options = format_spoken_slot_choices(spoken_slots)
    if period_unavailable:
        first = spoken_slots[0]
        return {
            "status": "period_unavailable",
            "requested_period": period,
            "period_available": False,
            "timezone": timezone_name,
            "date": target_date.strftime("%A, %d %B"),
            "requested_time_available": False,
            "slots": spoken_slots,
            "spoken_options": spoken_options,
            "message": (
                f"There are no {period} slots available on {target_date.strftime('%A, %d %B')}. "
                f"The nearest available slot is {first['time']} with {first['provider']} on {first['date']}. "
                "Would you like that or another day?"
            ),
            "summary": f"0 {period} slots; {count} nearest alternative{'s' if count != 1 else ''}",
        }
    return {
        "status": "nearby_alternatives" if exact_requested_unavailable else "available",
        "timezone": timezone_name,
        "date": target_date.strftime("%A, %d %B"),
        "requested_time_available": not exact_requested_unavailable if preferred_t else None,
        "slots": spoken_slots,
        "spoken_options": spoken_options,
        "presentation_instruction": (
            f"Present these options in this exact numbered order: {spoken_options}"
        ),
        "summary": f"{count} available {'slot' if count == 1 else 'slots'}",
    }


def _build_slot_clarification_response(
    memory: SessionToolMemory,
    *,
    reason: str,
    candidate: OfferedSlot | None = None,
) -> dict[str, Any]:
    """Build a concise, non-looping slot clarification response."""
    attempt = memory.record_clarification(reason, candidate=candidate)
    pool = memory.presented_slots if memory.presented_slots else memory.recent_slots
    short_times = ", ".join(s.local_time for s in pool[:3])
    if attempt >= 3:
        return {
            "status": "clarification_needed",
            "clarification_reason": reason,
            "clarification_attempts": attempt,
            "message": "I couldn't match that slot. Would you like me to check availability again?",
            "summary": "Slot clarification exhausted",
        }
    if attempt == 2 and short_times:
        return {
            "status": "clarification_needed",
            "clarification_reason": reason,
            "clarification_attempts": attempt,
            "message": f"Would you prefer {short_times}?",
            "summary": "Slot clarification retry",
        }
    if candidate is not None:
        return {
            "status": "clarification_needed",
            "clarification_reason": reason,
            "clarification_attempts": attempt,
            "message": f"Did you mean the {candidate.local_time} {candidate.service_name.lower()}?",
            "summary": "Slot candidate clarification",
        }
    if short_times:
        return {
            "status": "clarification_needed",
            "clarification_reason": reason,
            "clarification_attempts": attempt,
            "message": f"Which time works best: {short_times}?",
            "summary": "Slot clarification needed",
        }
    return {
        "status": "clarification_needed",
        "clarification_reason": reason,
        "clarification_attempts": attempt,
        "message": "Which available slot would you like to book?",
        "summary": "Slot selection required",
    }


def resolve_local_prepare_booking(
    args: PrepareAppointmentBookingInput,
    memory: SessionToolMemory,
) -> tuple[OfferedSlot | None, dict[str, Any] | None]:
    """Validate slot selection purely against session-local authorized state.

    Returns ``(chosen_slot, None)`` when ready for server-authorized DB verification,
    or ``(None, local_response)`` when a clarification can be answered locally without
    paying a remote authorization/DB round trip.
    """
    chosen: OfferedSlot | None = None
    retained = memory.get_selected_slot()
    if retained is not None and args.slot_option is not None:
        # Never silently replace an authoritative selected slot with a conflicting LLM ordinal.
        arg_slot = memory.resolve_slot_option(args.slot_option)
        if arg_slot is not None and arg_slot.slot_id != retained.slot_id:
            chosen = retained
        else:
            chosen = retained
    elif retained is not None and not (args.date_text and args.preferred_time):
        chosen = retained
    elif args.slot_option is not None:
        chosen = memory.resolve_slot_option(args.slot_option)
        if chosen is not None:
            pass
        elif (single := memory.get_single_candidate_slot()) is not None and args.slot_option == 1:
            chosen = single
        # Never ask "Which one would you prefer?" when there is only one validated candidate.
        elif single is not None and len(memory.presented_slots) == 1:
            return None, _build_slot_clarification_response(
                memory, reason="single_candidate_mismatch", candidate=single
            )
        else:
            reason = (
                "interrupted_presentation"
                if (memory.presented_slots and not memory.slot_presentation_complete)
                else "slot_option_out_of_range"
            )
            return None, _build_slot_clarification_response(memory, reason=reason)
    elif args.date_text and args.preferred_time:
        return None, None
    elif (single := memory.get_single_candidate_slot()) is not None:
        chosen = single
    else:
        return None, _build_slot_clarification_response(memory, reason="slot_selection_required")

    # M7.4.3.6: Verify exact-date compatibility before preparing a proposal.
    chosen_local_date = chosen.business_local_date or (
        chosen.starts_at.astimezone(get_business_tz(chosen.timezone_name or memory.default_timezone)).date().isoformat()
        if chosen.starts_at is not None
        else None
    )
    if (
        memory.requested_date
        and memory.snapshot_search_days == 1
        and chosen_local_date
        and chosen_local_date != memory.requested_date
    ):
        memory.invalidate_incompatible_selection(reason="slot_date_mismatch")
        return None, {
            "status": "slot_date_mismatch",
            "mismatch_reason": "slot_date_mismatch",
            "requested_date": memory.requested_date,
            "slot_date": chosen_local_date,
            "message": "That appointment option is not for the date you requested. Let me check the right date for you.",
            "summary": "Slot date mismatch",
        }

    # Fast local structural check for obviously missing patient name / beneficiary
    # before spending a remote authorization + DB round trip (~1.9s on cross-region DB).
    # Skip if a service mismatch clarification must run first.
    req_svc = normalize_service_name(args.service_name) if (args.service_name and args.service_name.strip()) else None
    needs_service_clarification = (
        (req_svc is not None and req_svc.lower() != chosen.service_name.lower() and not memory.service_clarification_accepted)
        or (
            memory.caller_mentioned_symptom
            and "cleaning" in chosen.service_name.lower()
            and not memory.service_clarification_accepted
            and not (req_svc and "cleaning" in req_svc.lower())
            and memory.awaiting_field != "service_clarification"
        )
    )
    if needs_service_clarification:
        return chosen, None
    auth_name, auth_source, auth_verified, rej_reason = (
        memory.resolve_authoritative_patient_name(args.customer_name)
    )
    if memory.beneficiary == "other" and not auth_verified:
        memory.select_slot(chosen)
        memory.patient_unresolved = True
        memory.transition_workflow("awaiting_customer_name", reason="missing_patient_name")
        return None, {
            "status": "missing_customer_name",
            "rejected_unverified_identity": bool(rej_reason in ("unverified_llm_customer_name", "generic_affirmative")),
            "identity_rejection_reason": rej_reason,
            "patient_identity_source": auth_source,
            "patient_identity_verified": False,
            "selected_slot": {
                "date": chosen.local_date,
                "time": chosen.local_time,
                "provider": chosen.provider_name,
                "service": chosen.service_name,
            },
            "message": memory.missing_patient_name_prompt(),
            "summary": "Patient name required",
        }
    if (
        memory.beneficiary == "unknown"
        and memory.beneficiary_candidate == "other"
        and (
            not auth_verified
            or (memory.caller_name and auth_name and auth_name.lower() == memory.caller_name.lower())
        )
    ):
        memory.select_slot(chosen)
        memory.patient_unresolved = True
        memory.transition_workflow("awaiting_beneficiary", reason="missing_beneficiary")
        cand = memory.patient_candidate
        if cand:
            prompt = f"Is this appointment for {cand} or for you?"
        else:
            rel_label = getattr(memory, "patient_relationship", None)
            prompt = f"What is your {rel_label}'s full name?" if rel_label else "Is this appointment for you or someone else?"
        return None, {
            "status": "missing_customer_name",
            "rejected_unverified_identity": bool(rej_reason in ("unverified_llm_customer_name", "generic_affirmative")),
            "identity_rejection_reason": rej_reason,
            "patient_identity_source": auth_source,
            "patient_identity_verified": False,
            "selected_slot": {
                "date": chosen.local_date,
                "time": chosen.local_time,
                "provider": chosen.provider_name,
                "service": chosen.service_name,
            },
            "message": prompt,
            "summary": "Beneficiary clarification required",
        }
    if not auth_verified or not auth_name:
        memory.select_slot(chosen)
        if memory.beneficiary == "unknown" and memory.caller_name and memory.caller_name_source != "unknown":
            memory.transition_workflow("awaiting_beneficiary", reason="missing_beneficiary")
            prompt = "Is this appointment for you or someone else?"
        else:
            memory.transition_workflow("awaiting_customer_name", reason="missing_customer_name")
            prompt = memory.missing_patient_name_prompt()
        return None, {
            "status": "missing_customer_name",
            "rejected_unverified_identity": bool(rej_reason in ("unverified_llm_customer_name", "generic_affirmative")),
            "identity_rejection_reason": rej_reason,
            "patient_identity_source": auth_source,
            "patient_identity_verified": False,
            "selected_slot": {
                "date": chosen.local_date,
                "time": chosen.local_time,
                "provider": chosen.provider_name,
                "service": chosen.service_name,
            },
            "message": prompt,
            "summary": "Patient name required",
        }
    return chosen, None


async def prepare_appointment_booking(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    turn_id: int,
    args: PrepareAppointmentBookingInput,
    memory: SessionToolMemory,
    timezone_name: str = "Asia/Kolkata",
    set_identity: bool = True,
) -> dict[str, Any]:
    """Validate slot & details and create server-owned pending confirmation state.

    NEVER writes to ``appointments``. Only verifies live slot availability and
    produces an explicit confirmation summary.
    """
    tz = get_business_tz(timezone_name)
    chosen: OfferedSlot | None = None

    if args.date_text and args.preferred_time and args.slot_option is None:
        # Resolve directly from live DB if caller gave date + time without a prior option index.
        avail = await check_appointment_availability(
            session,
            user_id=user_id,
            organization_id=organization_id,
            agent_id=agent_id,
            args=CheckAppointmentAvailabilityInput(
                date_text=args.date_text,
                preferred_time=args.preferred_time,
                service_name=args.service_name,
            ),
            memory=memory,
            timezone_name=timezone_name,
            set_identity=set_identity,
        )
        if avail["status"] not in ("available", "nearby_alternatives") or not memory.recent_slots:
            return avail
        chosen = memory.recent_slots[0]
        set_identity = False
    else:
        chosen, local_err = resolve_local_prepare_booking(args, memory)
        if local_err is not None:
            return local_err
        assert chosen is not None

    # Verify the selected slot is STILL available in the database.
    if set_identity:
        await set_transaction_identity_and_agent(session, user_id, agent_id)
    slot_uuid = uuid.UUID(chosen.slot_id)
    slot_row = (
        await session.execute(
            select(AppointmentSlot)
            .outerjoin(
                Appointment,
                and_(
                    Appointment.slot_id == AppointmentSlot.id,
                    Appointment.status == "confirmed",
                ),
            )
            .where(
                AppointmentSlot.id == slot_uuid,
                AppointmentSlot.organization_id == organization_id,
                AppointmentSlot.agent_id == agent_id,
                AppointmentSlot.is_active.is_(True),
                Appointment.id.is_(None),
            )
        )
    ).scalar_one_or_none()

    if slot_row is None:
        memory.clear_selected_slot()
        return {
            "status": "slot_unavailable",
            "message": "That slot is no longer available. Would you like to check another time?",
            "summary": "Slot no longer available",
        }

    # Authoritative DB slot determines service, provider, start/end time, and timezone.
    # Never let an LLM-supplied service_name silently overwrite the selected slot's service.
    service_name = slot_row.service_name
    slot_business_date = slot_row.starts_at.astimezone(tz).date().isoformat()
    refreshed_slot = OfferedSlot(
        option=chosen.option,
        slot_id=str(slot_row.id),
        provider_name=slot_row.provider_name,
        service_name=service_name,
        starts_at=slot_row.starts_at,
        ends_at=slot_row.ends_at,
        local_date=_format_local_date(slot_row.starts_at, tz),
        local_time=_format_local_time(slot_row.starts_at, tz),
        business_local_date=slot_business_date,
        snapshot_revision=memory.availability_snapshot_revision,
        timezone_name=timezone_name,
    )

    # M7.4.3.6 defense-in-depth exact-date guard against DB slot row.
    if (
        memory.requested_date
        and memory.snapshot_search_days == 1
        and slot_business_date != memory.requested_date
    ):
        memory.invalidate_incompatible_selection(reason="slot_date_mismatch")
        return {
            "status": "slot_date_mismatch",
            "mismatch_reason": "slot_date_mismatch",
            "requested_date": memory.requested_date,
            "slot_date": slot_business_date,
            "message": "That appointment option is not for the date you requested. Would you like me to check the right date?",
            "summary": "Slot date mismatch",
        }

    requested_service: str | None = None
    if args.service_name and args.service_name.strip():
        requested_service = normalize_service_name(args.service_name)
        if requested_service is None:
            return {
                "status": "invalid_service",
                "message": f"We offer {', '.join(ALLOWED_SERVICES)}. Which service would you like?",
                "summary": "Unsupported service",
            }
        # Reject silent mismatch between LLM-requested service and the authoritative DB slot.
        if (
            requested_service.lower() != service_name.lower()
            and not memory.service_clarification_accepted
        ):
            memory.select_slot(refreshed_slot, service_name=service_name, timezone_name=timezone_name)
            memory.transition_workflow("awaiting_service_clarification", reason="requested_service_conflict")
            memory.set_pending_availability_offer(
                service_name=requested_service,
                date_text=memory.requested_date or memory.requested_date_text,
                subject=requested_service.lower(),
            )
            return {
                "status": "service_clarification",
                "mismatch_reason": "requested_service_conflict",
                "requested_service": requested_service,
                "selected_slot": {
                    "date": refreshed_slot.local_date,
                    "time": refreshed_slot.local_time,
                    "provider": refreshed_slot.provider_name,
                    "service": service_name,
                },
                "message": (
                    f"The {refreshed_slot.local_time} slot is for {service_name.lower()}. "
                    "Would you like that service?"
                ),
                "summary": "Service mismatch clarification",
            }

    # If the caller mentioned pain/symptoms and selected a cleaning slot without
    # explicitly accepting cleaning, clarify neutrally instead of substituting services.
    if (
        memory.caller_mentioned_symptom
        and "cleaning" in service_name.lower()
        and not memory.service_clarification_accepted
        and not (requested_service and "cleaning" in requested_service.lower())
        and memory.awaiting_field != "service_clarification"
    ):
        memory.select_slot(refreshed_slot, service_name=service_name, timezone_name=timezone_name)
        memory.awaiting_field = "service_clarification"
        return {
            "status": "service_clarification",
            "mismatch_reason": "symptom_cleaning_slot",
            "selected_slot": {
                "date": refreshed_slot.local_date,
                "time": refreshed_slot.local_time,
                "provider": refreshed_slot.provider_name,
                "service": service_name,
            },
            "message": (
                f"The {refreshed_slot.local_time} slot is for {service_name.lower()}. "
                "Would you like that service?"
            ),
            "summary": "Service mismatch clarification",
        }

    auth_name, auth_source, auth_verified, rej_reason = (
        memory.resolve_authoritative_patient_name(args.customer_name)
    )
    # Authoritative caller vs patient separation:
    # 1. If beneficiary is explicitly 'other' and no verified patient name exists, never substitute caller_name or LLM guess.
    if memory.beneficiary == "other" and not auth_verified:
        memory.select_slot(refreshed_slot, service_name=service_name)
        memory.patient_unresolved = True
        memory.transition_workflow("awaiting_customer_name", reason="missing_patient_name")
        return {
            "status": "missing_customer_name",
            "rejected_unverified_identity": bool(rej_reason in ("unverified_llm_customer_name", "generic_affirmative")),
            "identity_rejection_reason": rej_reason,
            "patient_identity_source": auth_source,
            "patient_identity_verified": False,
            "selected_slot": {
                "date": refreshed_slot.local_date,
                "time": refreshed_slot.local_time,
                "provider": refreshed_slot.provider_name,
                "service": service_name,
            },
            "message": memory.missing_patient_name_prompt(),
            "summary": "Patient name required",
        }
    # 2. If a third-party patient candidate was mentioned earlier, confirm beneficiary BEFORE
    #    creating a proposal under the caller's name.
    if (
        memory.beneficiary == "unknown"
        and memory.beneficiary_candidate == "other"
        and (
            not auth_verified
            or (memory.caller_name and auth_name and auth_name.lower() == memory.caller_name.lower())
        )
    ):
        memory.select_slot(refreshed_slot, service_name=service_name)
        memory.patient_unresolved = True
        memory.transition_workflow("awaiting_beneficiary", reason="missing_beneficiary")
        cand = memory.patient_candidate
        if cand:
            prompt = f"Is this appointment for {cand} or for you?"
        else:
            rel_label = getattr(memory, "patient_relationship", None)
            prompt = f"What is your {rel_label}'s full name?" if rel_label else "Is this appointment for you or someone else?"
        return {
            "status": "missing_customer_name",
            "rejected_unverified_identity": bool(rej_reason in ("unverified_llm_customer_name", "generic_affirmative")),
            "identity_rejection_reason": rej_reason,
            "patient_identity_source": auth_source,
            "patient_identity_verified": False,
            "selected_slot": {
                "date": refreshed_slot.local_date,
                "time": refreshed_slot.local_time,
                "provider": refreshed_slot.provider_name,
                "service": service_name,
            },
            "message": prompt,
            "summary": "Beneficiary clarification required",
        }
    if not auth_verified or not auth_name:
        # Persist stable selected slot immediately so repeated name turns never lose it (F-03).
        memory.select_slot(refreshed_slot, service_name=service_name)
        if memory.beneficiary == "unknown" and memory.caller_name and memory.caller_name_source != "unknown":
            memory.transition_workflow("awaiting_beneficiary", reason="missing_beneficiary")
            return {
                "status": "missing_customer_name",
                "rejected_unverified_identity": bool(rej_reason in ("unverified_llm_customer_name", "generic_affirmative")),
                "identity_rejection_reason": rej_reason,
                "patient_identity_source": auth_source,
                "patient_identity_verified": False,
                "selected_slot": {
                    "date": refreshed_slot.local_date,
                    "time": refreshed_slot.local_time,
                    "provider": refreshed_slot.provider_name,
                    "service": service_name,
                },
                "message": "Is the appointment for you or someone else?",
                "summary": "Beneficiary clarification required",
            }
        memory.transition_workflow("awaiting_customer_name", reason="missing_customer_name")
        ask_spelling = memory.should_request_name_spelling()
        prompt = "Could you spell your first name for me?" if ask_spelling else memory.missing_patient_name_prompt()
        return {
            "status": "missing_customer_name",
            "rejected_unverified_identity": bool(rej_reason in ("unverified_llm_customer_name", "generic_affirmative")),
            "identity_rejection_reason": rej_reason,
            "patient_identity_source": auth_source,
            "patient_identity_verified": False,
            "selected_slot": {
                "date": refreshed_slot.local_date,
                "time": refreshed_slot.local_time,
                "provider": refreshed_slot.provider_name,
                "service": service_name,
            },
            "ask_spelling": ask_spelling,
            "message": prompt,
            "summary": "Customer name required",
        }

    customer_name = auth_name
    memory.reset_name_attempts()
    memory.patient_unresolved = False

    # If the business explicitly requires a phone number, collect it before approval.
    effective_phone = (args.customer_phone or "").strip() or memory.validated_phone
    if memory.phone_required and not effective_phone:
        memory.select_slot(refreshed_slot, service_name=service_name, timezone_name=timezone_name)
        memory.transition_workflow("awaiting_phone", reason="missing_required_phone")
        return {
            "status": "missing_phone",
            "selected_slot": {
                "date": refreshed_slot.local_date,
                "time": refreshed_slot.local_time,
                "provider": refreshed_slot.provider_name,
                "service": service_name,
            },
            "message": "What phone number should I use for this appointment?",
            "summary": "Phone number required",
        }

    confirmation = memory.create_pending_confirmation(
        originating_turn_id=turn_id,
        slot=refreshed_slot,
        service_name=service_name,
        customer_name=customer_name,
        customer_phone=effective_phone or None,
        timezone_name=timezone_name,
    )
    return {
        "status": "confirmation_required",
        "patient_identity_source": confirmation.patient_identity_source,
        "patient_identity_verified": confirmation.patient_identity_verified,
        "confirmation": confirmation.to_event_payload(),
        "confirmation_prompt": confirmation.summary_sentence(),
        "message": (
            f"Do NOT claim this is booked yet. Ask the user to confirm: "
            f"{confirmation.summary_sentence()}"
        ),
        "summary": f"{service_name} · {refreshed_slot.local_date} at {refreshed_slot.local_time}",
    }


async def book_appointment_transactional(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    confirmation: PendingBookingConfirmation,
) -> dict[str, Any]:
    """Atomically commit a confirmed appointment inside a single DB transaction.

    Enforces:
    1. Transaction-local user & agent identity (fail-closed RLS).
    2. Live DB check that ``book_appointment`` is still enabled for this agent.
    3. Idempotency check (same key + same payload returns original booking;
       same key + different payload is rejected).
    4. ``SELECT ... FOR UPDATE`` row lock on ``appointment_slots``.
    5. Partial unique index ``uq_appointments_active_slot`` conflict safety.
    """
    await set_transaction_identity_and_agent(session, user_id, agent_id)

    # Verify agent is still active AND booking permission is still enabled in ONE query.
    auth_row = (
        await session.execute(
            select(Agent.is_active, AgentTool.enabled)
            .outerjoin(
                AgentTool,
                and_(
                    AgentTool.agent_id == Agent.id,
                    AgentTool.organization_id == organization_id,
                    AgentTool.tool_name == "book_appointment",
                ),
            )
            .where(
                Agent.id == agent_id,
                Agent.organization_id == organization_id,
            )
        )
    ).one_or_none()
    if auth_row is None or auth_row[0] is not True:
        confirmation.state = "failed"
        return {
            "status": "authorization_failed",
            "message": "This assistant is no longer active.",
            "summary": "Agent inactive",
        }
    if auth_row[1] is not True:
        confirmation.state = "failed"
        return {
            "status": "authorization_failed",
            "message": "Appointment booking is not currently enabled for this agent.",
            "summary": "Booking disabled",
        }

    # Check durable idempotency key first.
    existing_idem = (
        await session.execute(
            select(Appointment).where(
                Appointment.agent_id == agent_id,
                Appointment.idempotency_key == confirmation.idempotency_key,
            )
        )
    ).scalar_one_or_none()
    if existing_idem is not None:
        if existing_idem.request_fingerprint != confirmation.request_fingerprint:
            confirmation.state = "failed"
            return {
                "status": "idempotency_conflict",
                "message": "This booking request conflicted with a previous request.",
                "summary": "Idempotency mismatch",
            }
        confirmation.state = "completed"
        confirmation.booking_reference = existing_idem.booking_reference
        return {
            "status": "booked",
            "reused_idempotent": True,
            "booking_reference": existing_idem.booking_reference,
            "service_name": confirmation.service_name,
            "provider_name": confirmation.provider_name,
            "local_date": confirmation.local_date,
            "local_time": confirmation.local_time,
            "message": (
                f"Your appointment is already confirmed. Your booking reference is "
                f"{existing_idem.booking_reference}."
            ),
            "summary": f"Reference: {existing_idem.booking_reference}",
        }

    slot_uuid = uuid.UUID(confirmation.selected_slot_id)
    # Lock the target slot row to serialize concurrent bookings for the same slot.
    slot_row = (
        await session.execute(
            select(AppointmentSlot)
            .where(
                AppointmentSlot.id == slot_uuid,
                AppointmentSlot.organization_id == organization_id,
                AppointmentSlot.agent_id == agent_id,
                AppointmentSlot.is_active.is_(True),
            )
            .with_for_update()
        )
    ).scalar_one_or_none()
    if slot_row is None:
        confirmation.state = "failed"
        return {
            "status": "slot_unavailable",
            "message": "I'm sorry, that slot is no longer available. Would you like another time?",
            "summary": "Slot unavailable",
        }

    # Revalidate material slot details against the approved proposal before committing.
    # Never silently book a slot whose service, provider, date, or time changed after approval.
    try:
        approved_starts_at = datetime.fromisoformat(confirmation.starts_at_iso)
    except ValueError:
        approved_starts_at = slot_row.starts_at
    tz = get_business_tz(confirmation.timezone_name or "Asia/Kolkata")
    slot_local_date_iso = slot_row.starts_at.astimezone(tz).date().isoformat()
    approved_local_date_iso = approved_starts_at.astimezone(tz).date().isoformat()
    if slot_local_date_iso != approved_local_date_iso:
        confirmation.state = "failed"
        confirmation.summary_delivered = False
        return {
            "status": "slot_date_mismatch",
            "mismatch_reason": "slot_date_mismatch",
            "expected_date": approved_local_date_iso,
            "actual_date": slot_local_date_iso,
            "message": (
                "The appointment date no longer matches what you approved. "
                "Please confirm the updated date first."
            ),
            "summary": "Slot date mismatch",
        }
    if (
        slot_row.service_name.strip().lower() != confirmation.service_name.strip().lower()
        or slot_row.provider_name.strip().lower() != confirmation.provider_name.strip().lower()
        or slot_row.starts_at != approved_starts_at
    ):
        confirmation.state = "failed"
        confirmation.summary_delivered = False
        return {
            "status": "slot_details_changed",
            "message": (
                "Those appointment details changed before booking. "
                "Please confirm the updated details first."
            ),
            "summary": "Slot details changed",
        }

    active_appt = (
        await session.execute(
            select(Appointment.id).where(
                Appointment.slot_id == slot_uuid,
                Appointment.status == "confirmed",
            )
        )
    ).scalar_one_or_none()
    if active_appt is not None:
        confirmation.state = "failed"
        return {
            "status": "slot_conflict",
            "message": "I'm sorry, that slot was just booked by someone else. Would you like another time?",
            "summary": "Slot already booked",
        }

    now_utc = datetime.now(tz=UTC)
    booking_ref = generate_booking_reference()
    appt = Appointment(
        id=uuid.uuid4(),
        organization_id=organization_id,
        agent_id=agent_id,
        slot_id=slot_uuid,
        customer_name=confirmation.customer_name,
        customer_phone=confirmation.customer_phone,
        booking_reference=booking_ref,
        status="confirmed",
        idempotency_key=confirmation.idempotency_key,
        request_fingerprint=confirmation.request_fingerprint,
        created_at=now_utc,
        updated_at=now_utc,
    )
    session.add(appt)
    try:
        await session.flush()
    except IntegrityError as exc:
        logger.warning(
            "appointment_booking_integrity_conflict",
            extra={"exception_type": type(exc).__name__},
        )
        confirmation.state = "failed"
        return {
            "status": "slot_conflict",
            "message": "I'm sorry, that slot was just booked. Would you like to check another time?",
            "summary": "Booking conflict",
        }

    confirmation.state = "completed"
    confirmation.booking_reference = booking_ref
    return {
        "status": "booked",
        "reused_idempotent": False,
        "appointment_id": str(appt.id),
        "slot_id": str(slot_uuid),
        "booking_reference": booking_ref,
        "customer_name": confirmation.customer_name,
        "service_name": slot_row.service_name,
        "provider_name": slot_row.provider_name,
        "local_date": confirmation.local_date,
        "local_time": confirmation.local_time,
        "starts_at_iso": slot_row.starts_at.isoformat(),
        "timezone_name": confirmation.timezone_name,
        "message": (
            f"{confirmation.customer_name}'s {slot_row.service_name.lower()} is confirmed "
            f"for {confirmation.local_date} at {confirmation.local_time}. "
            f"Reference {booking_ref}."
        ),
        "summary": f"Reference: {booking_ref}",
    }


async def prepare_appointment_cancellation(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    turn_id: int,
    args: CancelAppointmentInput,
    memory: SessionToolMemory,
    timezone_name: str = "Asia/Kolkata",
    set_identity: bool = True,
) -> dict[str, Any]:
    """Prepare a capability-bound cancellation proposal for a session-authorized booking.

    NEVER looks up arbitrary appointments by guessed ID or booking reference.
    ONLY appointments confirmed and retained in ``memory.committed_bookings`` are eligible.
    """
    target, err = memory.resolve_committed_booking_target(
        booking_reference=args.booking_reference
    )
    if err == "already_cancelled":
        return {
            "status": "already_cancelled",
            "booking_reference": target.get("booking_reference") if target else None,
            "message": "That appointment has already been cancelled.",
            "summary": "Already cancelled",
        }
    if err == "not_in_session":
        return {
            "status": "unauthorized_target",
            "message": (
                "I can't verify that appointment here. "
                "Please contact the clinic reception team."
            ),
            "summary": "Appointment not verified in session",
        }
    if err == "no_committed_booking":
        return {
            "status": "no_eligible_booking",
            "message": "Which appointment would you like to cancel?",
            "summary": "No confirmed appointment in session",
        }
    if err == "ambiguous_target":
        active = memory.active_committed_bookings()
        options = [
            f"{b.get('service_name', 'appointment')} at {b.get('local_time', '')} ({b.get('booking_reference', '')})"
            for b in active[:3]
        ]
        return {
            "status": "clarification_needed",
            "message": f"Which appointment should I cancel: {', or '.join(options)}?",
            "summary": "Multiple confirmed appointments",
        }

    assert target is not None
    raw_appt_id = target.get("appointment_id")
    if not raw_appt_id:
        return {
            "status": "unauthorized_target",
            "message": (
                "I can't verify that appointment here. "
                "Please contact the clinic reception team."
            ),
            "summary": "Missing verified appointment ID",
        }

    tz = get_business_tz(timezone_name)
    if set_identity:
        await set_transaction_identity_and_agent(session, user_id, agent_id)

    appt_uuid = uuid.UUID(str(raw_appt_id))
    row = (
        await session.execute(
            select(Appointment, AppointmentSlot)
            .join(
                AppointmentSlot,
                and_(
                    AppointmentSlot.id == Appointment.slot_id,
                    AppointmentSlot.organization_id == organization_id,
                    AppointmentSlot.agent_id == agent_id,
                ),
            )
            .where(
                Appointment.id == appt_uuid,
                Appointment.organization_id == organization_id,
                Appointment.agent_id == agent_id,
            )
        )
    ).one_or_none()
    if row is None:
        return {
            "status": "unauthorized_target",
            "message": (
                "I can't verify that appointment here. "
                "Please contact the clinic reception team."
            ),
            "summary": "Appointment not found",
        }

    appt, slot_row = row
    if appt.status == "cancelled":
        memory.mark_committed_booking_cancelled(appt.booking_reference)
        return {
            "status": "already_cancelled",
            "booking_reference": appt.booking_reference,
            "message": "That appointment has already been cancelled.",
            "summary": "Already cancelled",
        }
    if appt.status != "confirmed":
        return {
            "status": "not_cancellable",
            "booking_reference": appt.booking_reference,
            "message": "That appointment can no longer be cancelled here.",
            "summary": f"Appointment status: {appt.status}",
        }

    local_date = _format_local_date(slot_row.starts_at, tz)
    local_time = _format_local_time(slot_row.starts_at, tz)
    proposal = memory.create_pending_cancellation(
        originating_turn_id=turn_id,
        appointment_id=str(appt.id),
        booking_reference=appt.booking_reference,
        slot_id=str(slot_row.id),
        provider_name=slot_row.provider_name,
        service_name=slot_row.service_name,
        customer_name=appt.customer_name,
        local_date=local_date,
        local_time=local_time,
        starts_at_iso=slot_row.starts_at.isoformat(),
        timezone_name=timezone_name,
        reason=args.reason,
    )
    return {
        "status": "cancellation_confirmation_required",
        "confirmation": proposal.to_event_payload(),
        "confirmation_prompt": proposal.summary_sentence(),
        "message": (
            f"Do NOT claim this is cancelled yet. Ask the user to confirm: "
            f"{proposal.summary_sentence()}"
        ),
        "summary": f"Cancel {slot_row.service_name} · {local_date} at {local_time}",
    }


async def cancel_appointment_transactional(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    agent_id: uuid.UUID,
    cancellation: PendingCancellationConfirmation,
) -> dict[str, Any]:
    """Atomically cancel an authorized confirmed appointment inside a single DB transaction.

    Enforces:
    1. Transaction-local user & agent identity (fail-closed RLS).
    2. Live DB check that Agent is active and ``cancel_appointment`` is still enabled.
    3. Consistent row lock order: ``appointment_slots`` then ``appointments`` (matches booking).
    4. Idempotency via ``cancellation_idempotency_key``.
    5. Status transition (never hard-deletes) preserving audit fields & booking reference.
    6. Does NOT reactivate administratively blocked/inactive slots.
    """
    await set_transaction_identity_and_agent(session, user_id, agent_id)

    auth_row = (
        await session.execute(
            select(Agent.is_active, AgentTool.enabled)
            .outerjoin(
                AgentTool,
                and_(
                    AgentTool.agent_id == Agent.id,
                    AgentTool.organization_id == organization_id,
                    AgentTool.tool_name == "cancel_appointment",
                ),
            )
            .where(
                Agent.id == agent_id,
                Agent.organization_id == organization_id,
            )
        )
    ).one_or_none()
    if auth_row is None or auth_row[0] is not True:
        cancellation.state = "failed"
        return {
            "status": "authorization_failed",
            "message": "This assistant is no longer active.",
            "summary": "Agent inactive",
        }
    if auth_row[1] is not True:
        cancellation.state = "authorization_failed"
        return {
            "status": "authorization_failed",
            "message": (
                "I can't cancel appointments here. "
                "Please contact the clinic reception team."
            ),
            "summary": "Cancellation disabled",
        }

    slot_uuid = uuid.UUID(cancellation.slot_id)
    appt_uuid = uuid.UUID(cancellation.appointment_id)

    # Lock slot first to preserve consistent lock ordering with book_appointment_transactional.
    slot_row = (
        await session.execute(
            select(AppointmentSlot)
            .where(
                AppointmentSlot.id == slot_uuid,
                AppointmentSlot.organization_id == organization_id,
                AppointmentSlot.agent_id == agent_id,
            )
            .with_for_update()
        )
    ).scalar_one_or_none()
    if slot_row is None:
        cancellation.state = "failed"
        return {
            "status": "not_found",
            "message": "I couldn't verify that appointment here. Please contact reception.",
            "summary": "Slot not found",
        }

    appt = (
        await session.execute(
            select(Appointment)
            .where(
                Appointment.id == appt_uuid,
                Appointment.organization_id == organization_id,
                Appointment.agent_id == agent_id,
            )
            .with_for_update()
        )
    ).scalar_one_or_none()
    if appt is None:
        cancellation.state = "failed"
        return {
            "status": "not_found",
            "message": "I couldn't verify that appointment here. Please contact reception.",
            "summary": "Appointment not found",
        }

    # Idempotent replay check: already cancelled with this exact key.
    if appt.status == "cancelled":
        if appt.cancellation_idempotency_key == cancellation.idempotency_key:
            cancellation.state = "completed"
            return {
                "status": "cancelled",
                "reused_idempotent": True,
                "appointment_id": str(appt.id),
                "booking_reference": appt.booking_reference,
                "service_name": slot_row.service_name,
                "provider_name": slot_row.provider_name,
                "local_date": cancellation.local_date,
                "local_time": cancellation.local_time,
                "message": (
                    f"Your appointment has been cancelled. "
                    f"The reference was {appt.booking_reference}."
                ),
                "summary": f"Cancelled: {appt.booking_reference}",
            }
        cancellation.state = "already_cancelled"
        return {
            "status": "already_cancelled",
            "appointment_id": str(appt.id),
            "booking_reference": appt.booking_reference,
            "service_name": slot_row.service_name,
            "provider_name": slot_row.provider_name,
            "local_date": cancellation.local_date,
            "local_time": cancellation.local_time,
            "message": "That appointment has already been cancelled.",
            "summary": f"Already cancelled: {appt.booking_reference}",
        }

    if appt.status != "confirmed":
        cancellation.state = "failed"
        return {
            "status": "not_cancellable",
            "booking_reference": appt.booking_reference,
            "message": "That appointment can no longer be cancelled here.",
            "summary": f"Status: {appt.status}",
        }

    # Revalidate material target details match the approved cancellation proposal.
    if (
        appt.booking_reference != cancellation.booking_reference
        or str(appt.slot_id) != cancellation.slot_id
        or slot_row.service_name.strip().lower() != cancellation.service_name.strip().lower()
        or slot_row.provider_name.strip().lower() != cancellation.provider_name.strip().lower()
    ):
        cancellation.state = "failed"
        return {
            "status": "target_details_changed",
            "message": (
                "Those appointment details changed. "
                "Please confirm the updated details before cancelling."
            ),
            "summary": "Appointment details changed",
        }

    now_utc = datetime.now(tz=UTC)
    appt.status = "cancelled"
    appt.cancelled_at = now_utc
    appt.cancelled_reason = cancellation.reason or "caller_requested"
    appt.cancelled_by = user_id
    appt.cancellation_idempotency_key = cancellation.idempotency_key
    appt.updated_at = now_utc
    await session.flush()

    cancellation.state = "completed"
    return {
        "status": "cancelled",
        "reused_idempotent": False,
        "appointment_id": str(appt.id),
        "booking_reference": appt.booking_reference,
        "service_name": slot_row.service_name,
        "provider_name": slot_row.provider_name,
        "local_date": cancellation.local_date,
        "local_time": cancellation.local_time,
        "message": (
            f"Your appointment has been cancelled. "
            f"The reference was {appt.booking_reference}."
        ),
        "summary": f"Cancelled: {appt.booking_reference}",
    }


async def lookup_booking_by_idempotency_key(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    agent_id: uuid.UUID,
    idempotency_key: str,
) -> Appointment | None:
    """Resolve an ambiguous booking commit outcome via durable idempotency lookup."""
    await set_transaction_identity_and_agent(session, user_id, agent_id)
    return (
        await session.execute(
            select(Appointment).where(
                Appointment.agent_id == agent_id,
                Appointment.idempotency_key == idempotency_key,
            )
        )
    ).scalar_one_or_none()


async def lookup_appointment_by_id(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    agent_id: uuid.UUID,
    appointment_id: str,
) -> Appointment | None:
    """Resolve an ambiguous cancellation commit outcome via durable DB lookup."""
    await set_transaction_identity_and_agent(session, user_id, agent_id)
    return (
        await session.execute(
            select(Appointment).where(
                Appointment.agent_id == agent_id,
                Appointment.id == uuid.UUID(appointment_id),
            )
        )
    ).scalar_one_or_none()
