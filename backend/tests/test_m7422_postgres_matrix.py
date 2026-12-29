"""M7.4.2.2 — Complete 35-case PostgreSQL booking & cancellation integrity matrix.

Runs against an isolated disposable PostgreSQL 16 + pgvector database created by
``scripts/run_disposable_pg_tests.py`` using the least-privileged ``aerovoice_runtime``
role (NOSUPERUSER, NOBYPASSRLS) with full Alembic migrations (0001 -> 0005) and RLS.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.db.models import Agent, AgentTool, Appointment, AppointmentSlot, Organization
from app.db.session import normalize_asyncpg_url, set_transaction_identity, set_transaction_identity_and_agent
from app.tools.confirmation import OfferedSlot, SessionToolMemory
from app.tools.dental import (
    book_appointment_transactional,
    cancel_appointment_transactional,
    check_appointment_availability,
    lookup_appointment_by_id,
    lookup_booking_by_idempotency_key,
    prepare_appointment_booking,
    prepare_appointment_cancellation,
)
from app.tools.schemas import (
    CancelAppointmentInput,
    CheckAppointmentAvailabilityInput,
    PrepareAppointmentBookingInput,
)

_RUNTIME_URL = os.environ.get("M7422_TEST_RUNTIME_URL", "").strip()
_ADMIN_URL = os.environ.get("M7422_TEST_ADMIN_URL", "").strip()

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        not (_RUNTIME_URL and _ADMIN_URL),
        reason="M7422_TEST_RUNTIME_URL / M7422_TEST_ADMIN_URL not set (use scripts/run_disposable_pg_tests.py).",
    ),
]


@dataclass
class FixtureTenant:
    user_id: uuid.UUID
    org_id: uuid.UUID
    agent_id: uuid.UUID
    slot_id: uuid.UUID
    starts_at: datetime
    ends_at: datetime
    service_name: str
    provider_name: str

    def make_memory(self, session_id: str | None = None, *, ttl: int = 120) -> SessionToolMemory:
        return SessionToolMemory(
            session_id=session_id or f"sess-{uuid.uuid4().hex[:8]}",
            user_id=str(self.user_id),
            organization_id=str(self.org_id),
            agent_id=str(self.agent_id),
            confirmation_ttl_seconds=ttl,
        )

    def make_offered_slot(self, *, option: int = 1) -> OfferedSlot:
        return OfferedSlot(
            option=option,
            slot_id=str(self.slot_id),
            provider_name=self.provider_name,
            service_name=self.service_name,
            starts_at=self.starts_at,
            ends_at=self.ends_at,
            local_date="Tuesday, 29 December",
            local_time="11:00 AM",
        )


def _make_engine(raw_url: str, *, pool_size: int = 5) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    url, connect_args = normalize_asyncpg_url(raw_url)
    engine = create_async_engine(url, pool_size=pool_size, max_overflow=5, connect_args=connect_args)
    return engine, async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


@pytest.fixture
async def db() -> Any:
    rt_engine, rt_factory = _make_engine(_RUNTIME_URL)
    ad_engine, ad_factory = _make_engine(_ADMIN_URL)
    try:
        yield rt_factory, ad_factory
    finally:
        await rt_engine.dispose()
        await ad_engine.dispose()


async def _seed_tenant(
    ad_factory: async_sessionmaker[AsyncSession],
    *,
    service_name: str = "Dental cleaning",
    provider_name: str = "Dr. Priya Nair",
    cancel_enabled: bool = True,
    book_enabled: bool = True,
    slot_active: bool = True,
    extra_slots: int = 0,
    hour_offset: int = 0,
) -> FixtureTenant:
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    slot_id = uuid.uuid4()
    starts = datetime(2026, 12, 29, 5, 30, tzinfo=UTC) + timedelta(hours=hour_offset)
    ends = starts + timedelta(minutes=30)

    async with ad_factory() as s:
        async with s.begin():
            s.add(Organization(id=org_id, owner_id=user_id, name=f"Clinic {org_id.hex[:6]}"))
            await s.flush()
            s.add(
                Agent(
                    id=agent_id,
                    organization_id=org_id,
                    name=f"Agent {agent_id.hex[:6]}",
                    system_prompt="Help callers.",
                    voice_id="aura-2-vesta-en",
                    is_active=True,
                )
            )
            await s.flush()
            for name, enabled in (
                ("check_appointment_availability", True),
                ("prepare_appointment_booking", True),
                ("book_appointment", book_enabled),
                ("cancel_appointment", cancel_enabled),
            ):
                s.add(
                    AgentTool(
                        organization_id=org_id,
                        agent_id=agent_id,
                        tool_name=name,
                        enabled=enabled,
                    )
                )
            s.add(
                AppointmentSlot(
                    id=slot_id,
                    organization_id=org_id,
                    agent_id=agent_id,
                    provider_name=provider_name,
                    service_name=service_name,
                    starts_at=starts,
                    ends_at=ends,
                    is_active=slot_active,
                )
            )
            for i in range(extra_slots):
                s.add(
                    AppointmentSlot(
                        id=uuid.uuid4(),
                        organization_id=org_id,
                        agent_id=agent_id,
                        provider_name=provider_name,
                        service_name="General consultation" if i % 2 == 0 else "Dental cleaning",
                        starts_at=starts + timedelta(minutes=30 * (i + 1)),
                        ends_at=starts + timedelta(minutes=30 * (i + 2)),
                        is_active=True,
                    )
                )
    return FixtureTenant(
        user_id=user_id,
        org_id=org_id,
        agent_id=agent_id,
        slot_id=slot_id,
        starts_at=starts,
        ends_at=ends,
        service_name=service_name,
        provider_name=provider_name,
    )


async def _book_verified(
    rt_factory: async_sessionmaker[AsyncSession],
    t: FixtureTenant,
    mem: SessionToolMemory,
    *,
    customer_name: str = "Asis",
    slot: OfferedSlot | None = None,
    gen_id: int = 10,
) -> dict[str, Any]:
    chosen = slot or t.make_offered_slot()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=chosen,
        service_name=chosen.service_name,
        customer_name=customer_name,
    )
    cfm.mark_summary_queued(gen_id)
    cfm.mark_summary_tx_completed(gen_id)
    cfm.mark_summary_playback_verified(gen_id, session_id=mem.session_id)
    async with rt_factory() as s:
        async with s.begin():
            res = await book_appointment_transactional(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                confirmation=cfm,
            )
    if res["status"] == "booked":
        mem.record_committed_booking(res)
    return res


async def _prepare_and_verify_cancel(
    rt_factory: async_sessionmaker[AsyncSession],
    t: FixtureTenant,
    mem: SessionToolMemory,
    *,
    booking_reference: str | None = None,
    gen_id: int = 20,
    turn_id: int = 2,
) -> tuple[dict[str, Any], Any]:
    async with rt_factory() as s:
        async with s.begin():
            prep = await prepare_appointment_cancellation(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                turn_id=turn_id,
                args=CancelAppointmentInput(booking_reference=booking_reference),
                memory=mem,
            )
    cxl = mem.active_cancellation()
    if cxl is not None:
        cxl.mark_summary_queued(gen_id)
        cxl.mark_summary_tx_completed(gen_id)
        cxl.mark_summary_playback_verified(gen_id, session_id=mem.session_id)
    return prep, cxl


# ---------------------------------------------------------------------------
# 35-Case PostgreSQL Cancellation & Booking Integrity Matrix
# ---------------------------------------------------------------------------


async def test_01_runtime_role_is_least_privileged(db: Any) -> None:
    rt_factory, _ = db
    async with rt_factory() as s:
        row = (
            await s.execute(
                text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
            )
        ).one()
        assert row.rolsuper is False
        assert row.rolbypassrls is False


async def test_02_booking_requires_explicit_approval_playback(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=t.make_offered_slot(),
        service_name=t.service_name,
        customer_name="Asis",
    )
    ok, reason = cfm.can_confirm()
    assert not ok and reason == "summary_generation_missing"
    async with ad_factory() as s:
        cnt = (await s.execute(select(func.count(Appointment.id)).where(Appointment.agent_id == t.agent_id))).scalar_one()
    assert cnt == 0


async def test_03_cleaning_slot_remains_cleaning_after_booking(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, service_name="Dental cleaning")
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    assert booked["status"] == "booked"
    assert booked["service_name"] == "Dental cleaning"
    async with ad_factory() as s:
        slot = (await s.execute(select(AppointmentSlot).where(AppointmentSlot.id == t.slot_id))).scalar_one()
        assert slot.service_name == "Dental cleaning"


async def test_04_llm_service_override_is_rejected(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, service_name="Dental cleaning")
    mem = t.make_memory()
    slot = t.make_offered_slot()
    mem.set_recent_slots([slot])
    mem.set_presented_slots([slot], complete=True, intended=True)
    async with rt_factory() as s:
        async with s.begin():
            res = await prepare_appointment_booking(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                turn_id=1,
                args=PrepareAppointmentBookingInput(
                    slot_option=1,
                    service_name="General consultation",
                    customer_name="Asis",
                ),
                memory=mem,
            )
    assert res["status"] == "service_clarification"
    assert mem.pending_booking is None


async def test_05_changed_slot_details_invalidate_booking_approval(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, service_name="Dental cleaning")
    mem = t.make_memory()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=t.make_offered_slot(),
        service_name="Dental cleaning",
        customer_name="Asis",
    )
    cfm.mark_summary_queued(1)
    cfm.mark_summary_tx_completed(1)
    cfm.mark_summary_playback_verified(1, session_id=mem.session_id)

    async with ad_factory() as s:
        async with s.begin():
            slot = (await s.execute(select(AppointmentSlot).where(AppointmentSlot.id == t.slot_id))).scalar_one()
            slot.service_name = "General consultation"

    async with rt_factory() as s:
        async with s.begin():
            res = await book_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, confirmation=cfm
            )
    assert res["status"] == "slot_details_changed"
    assert cfm.state == "failed"


async def test_06_changed_slot_details_invalidate_cancellation(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, service_name="Dental cleaning")
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    prep, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    assert prep["status"] == "cancellation_confirmation_required"

    async with ad_factory() as s:
        async with s.begin():
            slot = (await s.execute(select(AppointmentSlot).where(AppointmentSlot.id == t.slot_id))).scalar_one()
            slot.provider_name = "Dr. Different"

    async with rt_factory() as s:
        async with s.begin():
            res = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    assert res["status"] == "target_details_changed"


async def test_07_booking_and_cancellation_approvals_cannot_be_exchanged(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    # Create cancellation approval -> must clear any pending booking approval.
    booking_cfm = mem.create_pending_confirmation(
        originating_turn_id=2, slot=t.make_offered_slot(), service_name=t.service_name, customer_name="Asis"
    )
    assert booking_cfm.action_type == "book_appointment"
    prep, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    assert prep["status"] == "cancellation_confirmation_required"
    assert cxl.action_type == "cancel_appointment"
    assert mem.active_confirmation() is None


async def test_08_cancellation_requires_verified_playback(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    async with rt_factory() as s:
        async with s.begin():
            prep = await prepare_appointment_cancellation(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                turn_id=2,
                args=CancelAppointmentInput(booking_reference=booked["booking_reference"]),
                memory=mem,
            )
    assert prep["status"] == "cancellation_confirmation_required"
    cxl = mem.active_cancellation()
    assert cxl is not None
    ok, reason = cxl.can_confirm()
    assert not ok and reason == "summary_generation_missing"
    cxl.mark_summary_queued(55)
    ok2, reason2 = cxl.can_confirm()
    assert not ok2 and reason2 == "summary_not_verified_queued"


async def test_09_stale_cancellation_approval_is_rejected(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    ok, reason = cxl.can_confirm(expected_revision=cxl.proposal_revision - 1)
    assert not ok and reason == "stale_proposal_revision"


async def test_10_expired_cancellation_approval_is_rejected(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory(ttl=30)
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    cxl.expires_at = time.monotonic() - 1.0
    ok, reason = cxl.can_confirm()
    assert not ok and reason == "proposal_expired"


async def test_11_cross_tenant_cancellation_rejected(db: Any) -> None:
    rt_factory, ad_factory = db
    t1 = await _seed_tenant(ad_factory)
    t2 = await _seed_tenant(ad_factory)
    mem1 = t1.make_memory()
    booked = await _book_verified(rt_factory, t1, mem1)

    mem2 = t2.make_memory()
    mem2.record_committed_booking(booked)
    async with rt_factory() as s:
        async with s.begin():
            res = await prepare_appointment_cancellation(
                s,
                user_id=t2.user_id,
                organization_id=t2.org_id,
                agent_id=t2.agent_id,
                turn_id=1,
                args=CancelAppointmentInput(booking_reference=booked["booking_reference"]),
                memory=mem2,
            )
    assert res["status"] == "unauthorized_target"


async def test_12_cross_agent_cancellation_same_org_rejected(db: Any) -> None:
    rt_factory, ad_factory = db
    t1 = await _seed_tenant(ad_factory)
    agent2_id = uuid.uuid4()
    async with ad_factory() as s:
        async with s.begin():
            s.add(
                Agent(
                    id=agent2_id,
                    organization_id=t1.org_id,
                    name="Second Agent",
                    system_prompt="Help.",
                    voice_id="aura-2-vesta-en",
                    is_active=True,
                )
            )
            await s.flush()
            s.add(AgentTool(organization_id=t1.org_id, agent_id=agent2_id, tool_name="cancel_appointment", enabled=True))

    mem1 = t1.make_memory()
    booked = await _book_verified(rt_factory, t1, mem1)

    mem2 = SessionToolMemory(
        session_id="sess-agent2",
        user_id=str(t1.user_id),
        organization_id=str(t1.org_id),
        agent_id=str(agent2_id),
    )
    mem2.record_committed_booking(booked)
    async with rt_factory() as s:
        async with s.begin():
            res = await prepare_appointment_cancellation(
                s,
                user_id=t1.user_id,
                organization_id=t1.org_id,
                agent_id=agent2_id,
                turn_id=1,
                args=CancelAppointmentInput(booking_reference=booked["booking_reference"]),
                memory=mem2,
            )
    assert res["status"] == "unauthorized_target"


async def test_13_cross_session_cancellation_rejected(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem1 = t.make_memory(session_id="sess-original")
    booked = await _book_verified(rt_factory, t, mem1)

    mem2 = t.make_memory(session_id="sess-different")
    async with rt_factory() as s:
        async with s.begin():
            res = await prepare_appointment_cancellation(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                turn_id=1,
                args=CancelAppointmentInput(booking_reference=booked["booking_reference"]),
                memory=mem2,
            )
    assert res["status"] == "unauthorized_target"


async def test_14_arbitrary_appointment_id_rejected_by_schema(db: Any) -> None:
    with pytest.raises(ValidationError):
        CancelAppointmentInput.model_validate({"appointment_id": str(uuid.uuid4())})  # type: ignore[arg-type]


async def test_15_guessed_booking_reference_rejected(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    await _book_verified(rt_factory, t, mem)
    async with rt_factory() as s:
        async with s.begin():
            res = await prepare_appointment_cancellation(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                turn_id=2,
                args=CancelAppointmentInput(booking_reference="AV-GUESS1"),
                memory=mem,
            )
    assert res["status"] == "unauthorized_target"


async def test_16_disabled_cancel_tool_rejected(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, cancel_enabled=False)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    async with rt_factory() as s:
        async with s.begin():
            res = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    assert res["status"] == "authorization_failed"


async def test_17_immediate_permission_revocation_before_commit(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, cancel_enabled=True)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])

    # Revoke permission between approval and execution.
    async with ad_factory() as s:
        async with s.begin():
            tool = (
                await s.execute(
                    select(AgentTool).where(
                        AgentTool.agent_id == t.agent_id,
                        AgentTool.tool_name == "cancel_appointment",
                    )
                )
            ).scalar_one()
            tool.enabled = False

    async with rt_factory() as s:
        async with s.begin():
            res = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    assert res["status"] == "authorization_failed"
    async with ad_factory() as s:
        appt = (await s.execute(select(Appointment).where(Appointment.booking_reference == booked["booking_reference"]))).scalar_one()
        assert appt.status == "confirmed"


async def test_18_concurrent_cancellation_requests_serialize_cleanly(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl1 = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"], gen_id=1)

    mem_clone = t.make_memory(session_id="sess-clone")
    mem_clone.record_committed_booking(booked)
    _, cxl2 = await _prepare_and_verify_cancel(rt_factory, t, mem_clone, booking_reference=booked["booking_reference"], gen_id=2)

    async def _run(cxl: Any) -> dict[str, Any]:
        async with rt_factory() as s:
            async with s.begin():
                return await cancel_appointment_transactional(
                    s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
                )

    r1, r2 = await asyncio.gather(_run(cxl1), _run(cxl2))
    statuses = sorted([r1["status"], r2["status"]])
    assert statuses == ["already_cancelled", "cancelled"]


async def test_19_duplicate_cancellation_approval_is_idempotent(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])

    async with rt_factory() as s:
        async with s.begin():
            r1 = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    async with rt_factory() as s:
        async with s.begin():
            r2 = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    assert r1["status"] == "cancelled" and r1["reused_idempotent"] is False
    assert r2["status"] == "cancelled" and r2["reused_idempotent"] is True


async def test_20_cancellation_during_booking_execution_blocked_until_committed(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1, slot=t.make_offered_slot(), service_name=t.service_name, customer_name="Asis"
    )
    cfm.state = "executing"
    assert mem.active_committed_bookings() == []
    ok, reason = cfm.can_confirm()
    assert not ok and reason is not None


async def test_21_disconnect_during_cancellation_preserves_atomic_state(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])

    # Simulate client disconnect before commit inside transaction (rollback).
    with pytest.raises(RuntimeError, match="disconnect"):
        async with rt_factory() as s:
            async with s.begin():
                await cancel_appointment_transactional(
                    s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
                )
                raise RuntimeError("client disconnect before commit")

    async with ad_factory() as s:
        appt = (await s.execute(select(Appointment).where(Appointment.booking_reference == booked["booking_reference"]))).scalar_one()
        assert appt.status == "confirmed"
        assert appt.cancelled_at is None


async def test_22_db_failure_before_commit_rolls_back(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])

    with pytest.raises(RuntimeError, match="db_error"):
        async with rt_factory() as s:
            async with s.begin():
                await cancel_appointment_transactional(
                    s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
                )
                raise RuntimeError("db_error")

    async with ad_factory() as s:
        appt = (await s.execute(select(Appointment).where(Appointment.booking_reference == booked["booking_reference"]))).scalar_one()
        assert appt.status == "confirmed"


async def test_23_ambiguous_failure_after_commit_reconciles_via_lookup(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])

    async with rt_factory() as s:
        async with s.begin():
            await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    # Reconcile via durable DB lookup.
    async with rt_factory() as s:
        async with s.begin():
            found = await lookup_appointment_by_id(
                s, user_id=t.user_id, agent_id=t.agent_id, appointment_id=booked["appointment_id"]
            )
    assert found is not None
    assert found.status == "cancelled"
    assert found.cancellation_idempotency_key == cxl.idempotency_key


async def test_24_booking_idempotency_recovery_lookup(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1, slot=t.make_offered_slot(), service_name=t.service_name, customer_name="Asis"
    )
    cfm.mark_summary_queued(1)
    cfm.mark_summary_tx_completed(1)
    cfm.mark_summary_playback_verified(1, session_id=mem.session_id)
    async with rt_factory() as s:
        async with s.begin():
            booked = await book_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, confirmation=cfm
            )
    async with rt_factory() as s:
        async with s.begin():
            found = await lookup_booking_by_idempotency_key(
                s, user_id=t.user_id, agent_id=t.agent_id, idempotency_key=cfm.idempotency_key
            )
    assert found is not None and found.booking_reference == booked["booking_reference"]


async def test_25_cancellation_concurrent_with_rebooking(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem1 = t.make_memory(session_id="sess-cancel")
    booked = await _book_verified(rt_factory, t, mem1)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem1, booking_reference=booked["booking_reference"])

    mem2 = t.make_memory(session_id="sess-rebook")
    cfm2 = mem2.create_pending_confirmation(
        originating_turn_id=1, slot=t.make_offered_slot(), service_name=t.service_name, customer_name="Riya"
    )
    cfm2.mark_summary_queued(2)
    cfm2.mark_summary_tx_completed(2)
    cfm2.mark_summary_playback_verified(2, session_id=mem2.session_id)

    async def _cancel() -> dict[str, Any]:
        async with rt_factory() as s:
            async with s.begin():
                return await cancel_appointment_transactional(
                    s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
                )

    async def _rebook() -> dict[str, Any]:
        async with rt_factory() as s:
            async with s.begin():
                return await book_appointment_transactional(
                    s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, confirmation=cfm2
                )

    c_res, b_res = await asyncio.gather(_cancel(), _rebook())
    assert c_res["status"] == "cancelled"
    assert b_res["status"] in ("booked", "slot_conflict")


async def test_26_slot_release_correctness_after_cancellation(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    async with rt_factory() as s:
        async with s.begin():
            await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    async with rt_factory() as s:
        async with s.begin():
            avail = await check_appointment_availability(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                args=CheckAppointmentAvailabilityInput(date_text="2026-12-29"),
                memory=mem,
                now=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
            )
    assert avail["status"] == "available"
    assert len(avail["slots"]) == 1


async def test_27_cancellation_does_not_reactivate_blocked_slot(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, slot_active=True)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])

    # Clinic blocks the slot administratively.
    async with ad_factory() as s:
        async with s.begin():
            slot = (await s.execute(select(AppointmentSlot).where(AppointmentSlot.id == t.slot_id))).scalar_one()
            slot.is_active = False

    async with rt_factory() as s:
        async with s.begin():
            res = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    assert res["status"] == "cancelled"
    async with ad_factory() as s:
        slot = (await s.execute(select(AppointmentSlot).where(AppointmentSlot.id == t.slot_id))).scalar_one()
        assert slot.is_active is False


async def test_28_already_cancelled_appointment_handling(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    async with rt_factory() as s:
        async with s.begin():
            await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    mem.mark_committed_booking_cancelled(booked["booking_reference"])
    async with rt_factory() as s:
        async with s.begin():
            again = await prepare_appointment_cancellation(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                turn_id=3,
                args=CancelAppointmentInput(booking_reference=booked["booking_reference"]),
                memory=mem,
            )
    assert again["status"] == "already_cancelled"


async def test_29_multiple_confirmed_appointments_require_disambiguation(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, extra_slots=1)
    mem = t.make_memory()
    async with ad_factory() as s:
        slots = (await s.execute(select(AppointmentSlot).where(AppointmentSlot.agent_id == t.agent_id).order_by(AppointmentSlot.starts_at))).scalars().all()
    b1 = await _book_verified(
        rt_factory,
        t,
        mem,
        slot=OfferedSlot(1, str(slots[0].id), slots[0].provider_name, slots[0].service_name, slots[0].starts_at, slots[0].ends_at, "Tuesday, 29 December", "11:00 AM"),
        gen_id=1,
    )
    await _book_verified(
        rt_factory,
        t,
        mem,
        slot=OfferedSlot(2, str(slots[1].id), slots[1].provider_name, slots[1].service_name, slots[1].starts_at, slots[1].ends_at, "Tuesday, 29 December", "11:30 AM"),
        gen_id=2,
    )
    async with rt_factory() as s:
        async with s.begin():
            amb = await prepare_appointment_cancellation(
                s,
                user_id=t.user_id,
                organization_id=t.org_id,
                agent_id=t.agent_id,
                turn_id=3,
                args=CancelAppointmentInput(),
                memory=mem,
            )
    assert amb["status"] == "clarification_needed"
    # Specific reference succeeds.
    prep, _ = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=b1["booking_reference"], turn_id=4)
    assert prep["status"] == "cancellation_confirmation_required"


async def test_30_new_pending_booking_alongside_confirmed_booking_preserves_confirmed(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory, extra_slots=1)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    async with ad_factory() as s:
        slots = (await s.execute(select(AppointmentSlot).where(AppointmentSlot.agent_id == t.agent_id).order_by(AppointmentSlot.starts_at))).scalars().all()
    mem.create_pending_confirmation(
        originating_turn_id=2,
        slot=OfferedSlot(2, str(slots[1].id), slots[1].provider_name, slots[1].service_name, slots[1].starts_at, slots[1].ends_at, "Tuesday, 29 December", "11:30 AM"),
        service_name=slots[1].service_name,
        customer_name="Asis",
    )
    # Decline pending proposal -> confirmed booking untouched.
    mem.invalidate_pending(new_state="declined")
    assert len(mem.active_committed_bookings()) == 1
    assert mem.active_committed_bookings()[0]["booking_reference"] == booked["booking_reference"]


async def test_31_cancellation_refusal_preserves_original_appointment(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    mem.invalidate_pending_cancellation(new_state="declined")
    async with ad_factory() as s:
        appt = (await s.execute(select(Appointment).where(Appointment.booking_reference == booked["booking_reference"]))).scalar_one()
        assert appt.status == "confirmed"
        assert appt.cancelled_at is None


async def test_32_no_duplicate_writes_on_repeated_booking_and_cancel(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    for _ in range(3):
        async with rt_factory() as s:
            async with s.begin():
                await cancel_appointment_transactional(
                    s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
                )
    async with ad_factory() as s:
        cnt = (await s.execute(select(func.count(Appointment.id)).where(Appointment.slot_id == t.slot_id))).scalar_one()
        assert cnt == 1


async def test_33_no_leaked_locks_after_transactions(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    booked = await _book_verified(rt_factory, t, mem)
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=booked["booking_reference"])
    async with rt_factory() as s:
        async with s.begin():
            await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    async with ad_factory() as s:
        held = (
            await s.execute(
                text(
                    "SELECT count(*) FROM pg_locks l "
                    "JOIN pg_stat_activity a ON l.pid = a.pid "
                    "WHERE a.datname = current_database() AND l.locktype = 'tuple' "
                    "AND l.pid <> pg_backend_pid()"
                )
            )
        ).scalar_one()
        assert held == 0


async def test_34_historical_records_preserved_after_cancel_and_rebook(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    b1 = await _book_verified(rt_factory, t, mem, customer_name="Asis")
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=b1["booking_reference"])
    async with rt_factory() as s:
        async with s.begin():
            await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    b2 = await _book_verified(rt_factory, t, mem, customer_name="Riya", gen_id=30)
    assert b2["status"] == "booked" and b2["booking_reference"] != b1["booking_reference"]
    async with ad_factory() as s:
        rows = (
            await s.execute(
                select(Appointment).where(Appointment.slot_id == t.slot_id).order_by(Appointment.created_at)
            )
        ).scalars().all()
    assert len(rows) == 2
    assert rows[0].status == "cancelled" and rows[0].cancelled_at is not None and rows[0].cancelled_by == t.user_id
    assert rows[1].status == "confirmed" and rows[1].customer_name == "Riya"


async def test_35_rls_blocks_direct_sql_without_identity(db: Any) -> None:
    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    await _book_verified(rt_factory, t, mem)
    # Without set_transaction_identity_and_agent, runtime role sees zero appointments.
    async with rt_factory() as s:
        async with s.begin():
            rows = (await s.execute(select(Appointment))).scalars().all()
            assert rows == []
    # With wrong identity, runtime role still sees zero appointments.
    async with rt_factory() as s:
        async with s.begin():
            await set_transaction_identity_and_agent(s, uuid.uuid4(), uuid.uuid4())
            rows2 = (await s.execute(select(Appointment))).scalars().all()
            assert rows2 == []


# ---------------------------------------------------------------------------
# M7.4.3.2 Part 5 — Action-aware cancellation classifier DB integration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("phrase", ["Yes, cancel it.", "Yes, bro, cancel it."])
async def test_m7432_action_aware_approve_commits_once_and_releases_slot(db: Any, phrase: str) -> None:
    from app.tools.confirmation import classify_approval_intent

    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    mem = t.make_memory()
    b1 = await _book_verified(rt_factory, t, mem, customer_name="Ashis")
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=b1["booking_reference"])

    decision = classify_approval_intent(phrase, action="cancel_appointment", is_final=True)
    assert decision.intent == "APPROVE"

    async with rt_factory() as s:
        async with s.begin():
            res = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    assert res["status"] == "cancelled"

    # Duplicate approval must not commit a second time.
    async with rt_factory() as s:
        async with s.begin():
            dup = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    assert dup["status"] in ("already_cancelled", "cancelled")
    assert dup.get("reused_idempotent") is True or dup["status"] == "already_cancelled"

    # History retained & released slot can be booked again.
    b2 = await _book_verified(rt_factory, t, mem, customer_name="Riya", gen_id=40)
    assert b2["status"] == "booked"
    async with ad_factory() as s:
        rows = (
            await s.execute(
                select(Appointment).where(Appointment.slot_id == t.slot_id).order_by(Appointment.created_at)
            )
        ).scalars().all()
    assert len(rows) == 2
    assert rows[0].status == "cancelled" and rows[0].booking_reference == b1["booking_reference"]
    assert rows[1].status == "confirmed" and rows[1].booking_reference == b2["booking_reference"]


async def test_m7432_action_aware_decline_contradictory_interrupted_expired_and_auth(db: Any) -> None:
    from app.tools.confirmation import classify_approval_intent

    rt_factory, ad_factory = db
    t = await _seed_tenant(ad_factory)
    other = await _seed_tenant(ad_factory, hour_offset=2)
    mem = t.make_memory()
    b1 = await _book_verified(rt_factory, t, mem, customer_name="Ashis")
    _, cxl = await _prepare_and_verify_cancel(rt_factory, t, mem, booking_reference=b1["booking_reference"])

    # Decline & contradictory confirmation must never execute cancellation.
    assert classify_approval_intent("No, keep it.", action="cancel_appointment", is_final=True).intent == "DECLINE"
    assert classify_approval_intent("Cancel it. No, keep it.", action="cancel_appointment", is_final=True).intent == "AMBIGUOUS"

    # Interrupted approval (playback not verified) blocked before DB write.
    cxl_interrupted = mem.active_cancellation()
    assert cxl_interrupted is not None
    cxl_interrupted.summary_delivered = False
    cxl_interrupted.summary_playback_state = "queued"
    eligible, reason = cxl_interrupted.can_confirm(expected_revision=cxl_interrupted.proposal_revision)
    assert not eligible and reason

    # Expired approval rejected.
    cxl_interrupted.summary_delivered = True
    cxl_interrupted.summary_playback_state = "verified"
    cxl_interrupted.expires_at = time.monotonic() - 1.0
    eligible_exp, reason_exp = cxl_interrupted.can_confirm(expected_revision=cxl_interrupted.proposal_revision)
    assert not eligible_exp and reason_exp

    # Cross-tenant execution rejected cleanly.
    async with rt_factory() as s:
        async with s.begin():
            cross = await cancel_appointment_transactional(
                s,
                user_id=other.user_id,
                organization_id=other.org_id,
                agent_id=other.agent_id,
                cancellation=cxl,
            )
    assert cross["status"] in ("not_found", "unauthorized", "authorization_failed", "unauthorized_target")

    # Revoke cancel_appointment permission before execution -> rejected, booking stays confirmed.
    async with ad_factory() as s:
        async with s.begin():
            tool_row = (
                await s.execute(
                    select(AgentTool).where(
                        AgentTool.agent_id == t.agent_id,
                        AgentTool.tool_name == "cancel_appointment",
                    )
                )
            ).scalar_one()
            tool_row.enabled = False
    async with rt_factory() as s:
        async with s.begin():
            revoked = await cancel_appointment_transactional(
                s, user_id=t.user_id, organization_id=t.org_id, agent_id=t.agent_id, cancellation=cxl
            )
    assert revoked["status"] in ("unauthorized", "authorization_failed")

    # Verify original appointment is still confirmed in DB.
    async with ad_factory() as s:
        appt = (
            await s.execute(select(Appointment).where(Appointment.booking_reference == b1["booking_reference"]))
        ).scalar_one()
        assert appt.status == "confirmed"
