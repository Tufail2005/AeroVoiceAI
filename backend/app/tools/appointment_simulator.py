"""In-memory rolling 7-day dental appointment simulator for demo sessions."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, tzinfo
from typing import Any

from app.tools.schemas import get_business_tz

# Centralized demo schedule configuration.
SIMULATOR_ROLLING_DAYS = 7
SIMULATOR_SLOT_MINUTES = 60

SIMULATOR_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("Dr. Priya Nair", "pn"),
    ("Dr. Arjun Rao", "ar"),
)

SIMULATOR_SERVICES: tuple[str, ...] = (
    "General consultation",
    "Dental cleaning",
    "Root canal",
)

# Working hours by weekday (0=Monday .. 6=Sunday). Sunday is closed.
SIMULATOR_WORKING_HOURS: dict[int, tuple[int, int] | None] = {
    0: (9, 19),
    1: (9, 19),
    2: (9, 19),
    3: (9, 19),
    4: (9, 19),
    5: (9, 15),
    6: None,
}

# Slot rotation keeps General consultation well represented for demonstration.
_SERVICE_ROTATION: tuple[str, ...] = (
    "General consultation",
    "General consultation",
    "Dental cleaning",
    "General consultation",
    "Root canal",
)


def _canonical_service(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in ("general", "consultation", "general consultation", "checkup", "dental checkup"):
        return "General consultation"
    if val in ("cleaning", "dental cleaning", "teeth cleaning", "scaling"):
        return "Dental cleaning"
    if val in ("root canal", "root canal consultation", "rct"):
        return "Root canal"
    for svc in SIMULATOR_SERVICES:
        if val in svc.lower():
            return svc
    return None


def _canonical_doctor(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    val = raw.strip().lower().replace("dr.", "").replace("doctor", "").strip()
    if not val:
        return None
    for name, _ in SIMULATOR_PROVIDERS:
        clean = name.lower().replace("dr.", "").strip()
        if val in clean or clean in val or any(tok in clean.split() for tok in val.split() if len(tok) > 2):
            return name
    return None


def _format_time_12h(t: time) -> str:
    hour_12 = t.hour % 12 or 12
    ampm = "AM" if t.hour < 12 else "PM"
    return f"{hour_12}:{t.minute:02d} {ampm}"


def _slot_matches_period(start_time: time, period: str | None) -> bool:
    if not period or period == "any":
        return True
    h = start_time.hour
    if period == "morning":
        return 6 <= h < 12
    if period == "afternoon":
        return 12 <= h < 17
    if period == "evening":
        return 17 <= h <= 21
    return True


@dataclass(slots=True)
class SimulatedSlot:
    slot_id: str
    local_date: date
    start_time: time
    end_time: time
    starts_at: datetime
    ends_at: datetime
    doctor: str
    service: str
    occupied: bool = False
    booking_reference: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "date": self.local_date.isoformat(),
            "start_time": _format_time_12h(self.start_time),
            "end_time": _format_time_12h(self.end_time),
            "doctor": self.doctor,
            "service": self.service,
        }


@dataclass(slots=True)
class SimulatedBooking:
    booking_reference: str
    slot_id: str
    session_id: str
    patient_name: str
    doctor: str
    service: str
    local_date: date
    start_time: time
    end_time: time
    starts_at: datetime
    ends_at: datetime
    patient_phone: str | None = None
    status: str = "confirmed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "booking_reference": self.booking_reference,
            "slot_id": self.slot_id,
            "patient_name": self.patient_name,
            "doctor": self.doctor,
            "service": self.service,
            "date": self.local_date.isoformat(),
            "start_time": _format_time_12h(self.start_time),
            "end_time": _format_time_12h(self.end_time),
            "status": self.status,
        }


@dataclass(slots=True)
class _TenantInventory:
    slots: dict[str, SimulatedSlot] = field(default_factory=dict)
    bookings: dict[str, SimulatedBooking] = field(default_factory=dict)
    generated_dates: set[date] = field(default_factory=set)


class AppointmentSimulator:
    """Thread/task-safe in-memory appointment simulator isolated per (org_id, agent_id)."""

    def __init__(self) -> None:
        self._inventories: dict[tuple[str, str], _TenantInventory] = {}
        self._lock = asyncio.Lock()
        self._next_ref_number = 1001

    def _next_booking_reference(self) -> str:
        ref = str(self._next_ref_number)
        self._next_ref_number += 1
        return ref

    def _get_inventory(self, organization_id: str, agent_id: str) -> _TenantInventory:
        key = (str(organization_id), str(agent_id))
        inv = self._inventories.get(key)
        if inv is None:
            inv = _TenantInventory()
            self._inventories[key] = inv
        return inv

    def _refresh_inventory_locked(
        self,
        inv: _TenantInventory,
        *,
        tz: tzinfo,
        now: datetime,
    ) -> None:
        """Remove expired slots/bookings and generate missing rolling 7-day dates."""
        local_now = now.astimezone(tz)
        today = local_now.date()
        horizon_end = today + timedelta(days=SIMULATOR_ROLLING_DAYS - 1)

        # Remove expired slots and bookings while preserving all future bookings.
        expired_slot_ids = [
            sid for sid, slot in inv.slots.items() if slot.starts_at <= local_now
        ]
        for sid in expired_slot_ids:
            inv.slots.pop(sid, None)

        expired_refs = [
            ref for ref, bk in inv.bookings.items() if bk.starts_at <= local_now
        ]
        for ref in expired_refs:
            inv.bookings.pop(ref, None)

        # Prune generated_dates older than today so rolling midnight advances cleanly.
        inv.generated_dates = {d for d in inv.generated_dates if today <= d <= horizon_end}

        # Generate any missing future schedule dates.
        for offset in range(SIMULATOR_ROLLING_DAYS):
            target_date = today + timedelta(days=offset)
            if target_date in inv.generated_dates:
                continue
            hours = SIMULATOR_WORKING_HOURS.get(target_date.weekday())
            if hours is None:
                inv.generated_dates.add(target_date)
                continue
            open_h, close_h = hours
            for idx_h, hour in enumerate(range(open_h, close_h)):
                start_t = time(hour, 0)
                end_t = time(hour + 1, 0)
                starts_at = datetime.combine(target_date, start_t, tzinfo=tz)
                if starts_at <= local_now:
                    continue
                ends_at = datetime.combine(target_date, end_t, tzinfo=tz)
                # Alternate providers across hours, with both getting plenty of slots.
                prov_idx = (offset + idx_h) % len(SIMULATOR_PROVIDERS)
                doctor_name, prov_code = SIMULATOR_PROVIDERS[prov_idx]
                service_name = _SERVICE_ROTATION[(offset + idx_h) % len(_SERVICE_ROTATION)]
                slot_id = f"slot_{target_date.strftime('%Y%m%d')}_{hour:02d}00_{prov_code}"
                if slot_id not in inv.slots:
                    inv.slots[slot_id] = SimulatedSlot(
                        slot_id=slot_id,
                        local_date=target_date,
                        start_time=start_t,
                        end_time=end_t,
                        starts_at=starts_at,
                        ends_at=ends_at,
                        doctor=doctor_name,
                        service=service_name,
                    )
            inv.generated_dates.add(target_date)

    async def check_availability(
        self,
        *,
        organization_id: str,
        agent_id: str,
        target_date: date | None = None,
        doctor: str | None = None,
        service: str | None = None,
        period: str | None = "any",
        tz_name: str = "Asia/Kolkata",
        now: datetime | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        tz = get_business_tz(tz_name)
        ref_now = (now or datetime.now(tz=tz)).astimezone(tz)
        canon_doctor = _canonical_doctor(doctor) if doctor else None
        canon_service = _canonical_service(service) if service else None
        if doctor and canon_doctor is None:
            return []
        if service and canon_service is None:
            return []

        async with self._lock:
            inv = self._get_inventory(organization_id, agent_id)
            self._refresh_inventory_locked(inv, tz=tz, now=ref_now)
            candidates = sorted(inv.slots.values(), key=lambda s: s.starts_at)
            results: list[dict[str, Any]] = []
            for slot in candidates:
                if slot.occupied or slot.starts_at <= ref_now:
                    continue
                if target_date is not None and slot.local_date != target_date:
                    continue
                if canon_doctor and slot.doctor != canon_doctor:
                    continue
                if canon_service and slot.service != canon_service:
                    continue
                if not _slot_matches_period(slot.start_time, period):
                    continue
                results.append(slot.to_dict())
                if len(results) >= limit:
                    break
            return results

    async def get_slot(
        self,
        *,
        organization_id: str,
        agent_id: str,
        slot_id: str,
        tz_name: str = "Asia/Kolkata",
        now: datetime | None = None,
    ) -> SimulatedSlot | None:
        tz = get_business_tz(tz_name)
        ref_now = (now or datetime.now(tz=tz)).astimezone(tz)
        async with self._lock:
            inv = self._get_inventory(organization_id, agent_id)
            self._refresh_inventory_locked(inv, tz=tz, now=ref_now)
            return inv.slots.get(slot_id)

    async def book_slot(
        self,
        *,
        organization_id: str,
        agent_id: str,
        slot_id: str,
        patient_name: str,
        session_id: str,
        patient_phone: str | None = None,
        booking_reference: str | None = None,
        tz_name: str = "Asia/Kolkata",
        now: datetime | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Atomically book an available future slot. Returns ``(booking_dict, error_code)``."""
        tz = get_business_tz(tz_name)
        ref_now = (now or datetime.now(tz=tz)).astimezone(tz)
        async with self._lock:
            inv = self._get_inventory(organization_id, agent_id)
            self._refresh_inventory_locked(inv, tz=tz, now=ref_now)
            slot = inv.slots.get(slot_id)
            if slot is None:
                return None, "slot_not_found"
            if slot.starts_at <= ref_now:
                return None, "slot_expired"
            if slot.occupied:
                return None, "slot_conflict"

            ref = booking_reference or self._next_booking_reference()
            while ref in inv.bookings:
                ref = self._next_booking_reference()

            slot.occupied = True
            slot.booking_reference = ref
            booking = SimulatedBooking(
                booking_reference=ref,
                slot_id=slot.slot_id,
                session_id=session_id,
                patient_name=patient_name.strip(),
                doctor=slot.doctor,
                service=slot.service,
                local_date=slot.local_date,
                start_time=slot.start_time,
                end_time=slot.end_time,
                starts_at=slot.starts_at,
                ends_at=slot.ends_at,
                patient_phone=patient_phone.strip() if patient_phone and patient_phone.strip() else None,
            )
            inv.bookings[ref] = booking
            return booking.to_dict(), None

    async def cancel_booking(
        self,
        *,
        organization_id: str,
        agent_id: str,
        booking_reference: str,
        session_id: str,
        tz_name: str = "Asia/Kolkata",
        now: datetime | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Atomically cancel a session-owned booking and release its future slot."""
        tz = get_business_tz(tz_name)
        ref_now = (now or datetime.now(tz=tz)).astimezone(tz)
        ref = booking_reference.strip().upper()
        async with self._lock:
            inv = self._get_inventory(organization_id, agent_id)
            self._refresh_inventory_locked(inv, tz=tz, now=ref_now)
            booking = inv.bookings.get(ref)
            if booking is None:
                return None, "booking_not_found"
            if booking.session_id != session_id:
                return None, "unauthorized_target"
            if booking.status == "cancelled":
                return None, "already_cancelled"
            if booking.starts_at <= ref_now:
                return None, "booking_expired"

            booking.status = "cancelled"
            slot = inv.slots.get(booking.slot_id)
            if slot is not None and slot.starts_at > ref_now:
                slot.occupied = False
                slot.booking_reference = None
            return booking.to_dict(), None

    def reset_for_tests(self) -> None:
        self._inventories.clear()
        self._next_ref_number = 1001


_SIMULATOR_SINGLETON = AppointmentSimulator()


def get_appointment_simulator() -> AppointmentSimulator:
    return _SIMULATOR_SINGLETON
