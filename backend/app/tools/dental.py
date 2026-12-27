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
    SessionToolMemory,
    generate_booking_reference,
)
from app.tools.schemas import (
    ALLOWED_SERVICES,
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
) -> dict[str, Any]:
    """Query live available dental slots for the requested date/filters."""
    tz = get_business_tz(timezone_name)
    ref_now = (now or datetime.now(tz=tz)).astimezone(tz)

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
    day_end_local = day_start_local + timedelta(days=1)
    # Never offer slots in the past.
    effective_start_utc = max(day_start_local, ref_now).astimezone(UTC)
    day_end_utc = day_end_local.astimezone(UTC)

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
            AppointmentSlot.starts_at < day_end_utc,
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

    rows = list((await session.execute(stmt)).scalars().all())
    if not rows:
        return {
            "status": "unavailable",
            "date": target_date.strftime("%A, %d %B"),
            "slots": [],
            "message": f"There are no available slots on {target_date.strftime('%A, %d %B')}. Would you like to check another day?",
            "summary": "0 available slots",
        }

    # Filter by period and sort by proximity to preferred_time when supplied.
    filtered = [
        r for r in rows if _slot_matches_period(r.starts_at.astimezone(tz).hour, period)
    ]
    exact_requested_unavailable = False
    if preferred_t is not None:
        target_minutes = preferred_t.hour * 60 + preferred_t.minute
        pool = filtered or rows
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
        selected = (filtered or rows)[:MAX_SPOKEN_SLOTS]

    offered: list[OfferedSlot] = []
    spoken_slots: list[dict[str, Any]] = []
    for idx, slot in enumerate(selected, start=1):
        local_date = _format_local_date(slot.starts_at, tz)
        local_time = _format_local_time(slot.starts_at, tz)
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
            )
        )
        spoken_slots.append(
            {
                "option": idx,
                "date": local_date,
                "time": local_time,
                "provider": slot.provider_name,
                "service": slot.service_name,
            }
        )

    memory.set_recent_slots(offered)
    count = len(spoken_slots)
    return {
        "status": "nearby_alternatives" if exact_requested_unavailable else "available",
        "timezone": timezone_name,
        "date": target_date.strftime("%A, %d %B"),
        "requested_time_available": not exact_requested_unavailable if preferred_t else None,
        "slots": spoken_slots,
        "summary": f"{count} available {'slot' if count == 1 else 'slots'}",
    }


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
) -> dict[str, Any]:
    """Validate slot & details and create server-owned pending confirmation state.

    NEVER writes to ``appointments``. Only verifies live slot availability and
    produces an explicit confirmation summary.
    """
    tz = get_business_tz(timezone_name)
    chosen: OfferedSlot | None = None

    if args.slot_option is not None:
        chosen = memory.resolve_slot_option(args.slot_option)
        if chosen is None:
            return {
                "status": "slot_not_found",
                "message": "I couldn't match that slot option. Which available time would you like?",
                "summary": "Slot option not found",
            }
    elif args.date_text and args.preferred_time:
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
        )
        if avail["status"] not in ("available", "nearby_alternatives") or not memory.recent_slots:
            return avail
        chosen = memory.recent_slots[0]
    elif len(memory.recent_slots) == 1:
        chosen = memory.recent_slots[0]
    else:
        return {
            "status": "clarification_needed",
            "message": "Which available slot would you like to book?",
            "summary": "Slot selection required",
        }

    # Verify the selected slot is STILL available in the database.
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
        return {
            "status": "slot_unavailable",
            "message": "That slot is no longer available. Would you like to check another time?",
            "summary": "Slot no longer available",
        }

    # Keep exact service name from slot unless user explicitly chose another valid one.
    service_name = slot_row.service_name
    if args.service_name and args.service_name.strip():
        normalized = normalize_service_name(args.service_name)
        if normalized is None:
            return {
                "status": "invalid_service",
                "message": f"We offer {', '.join(ALLOWED_SERVICES)}. Which service would you like?",
                "summary": "Unsupported service",
            }
        service_name = normalized

    customer_name = (args.customer_name or "").strip()
    if not customer_name:
        return {
            "status": "missing_customer_name",
            "selected_slot": {
                "date": _format_local_date(slot_row.starts_at, tz),
                "time": _format_local_time(slot_row.starts_at, tz),
                "provider": slot_row.provider_name,
                "service": service_name,
            },
            "message": "What name should I put the appointment under?",
            "summary": "Customer name required",
        }

    refreshed_slot = OfferedSlot(
        option=chosen.option,
        slot_id=str(slot_row.id),
        provider_name=slot_row.provider_name,
        service_name=service_name,
        starts_at=slot_row.starts_at,
        ends_at=slot_row.ends_at,
        local_date=_format_local_date(slot_row.starts_at, tz),
        local_time=_format_local_time(slot_row.starts_at, tz),
    )

    confirmation = memory.create_pending_confirmation(
        originating_turn_id=turn_id,
        slot=refreshed_slot,
        service_name=service_name,
        customer_name=customer_name,
        customer_phone=args.customer_phone,
    )
    return {
        "status": "confirmation_required",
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
        "booking_reference": booking_ref,
        "service_name": confirmation.service_name,
        "provider_name": confirmation.provider_name,
        "local_date": confirmation.local_date,
        "local_time": confirmation.local_time,
        "message": (
            f"Your {confirmation.service_name.lower()} with {confirmation.provider_name} "
            f"on {confirmation.local_date} at {confirmation.local_time} is confirmed. "
            f"Your reference is {booking_ref}."
        ),
        "summary": f"Reference: {booking_ref}",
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
