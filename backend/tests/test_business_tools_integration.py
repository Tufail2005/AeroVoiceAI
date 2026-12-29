"""Real PostgreSQL integration tests for Milestone 5 business tools, RLS, and concurrency."""

import asyncio
import os
import secrets
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_SUPABASE_TESTS") != "1",
        reason="Opt-in live Supabase M5 integration test (set RUN_LIVE_SUPABASE_TESTS=1).",
    ),
]
from sqlalchemy import delete, select, text
from sqlalchemy.exc import DBAPIError

from app.config import get_settings
from app.db.models import (
    Agent,
    AgentTool,
    Appointment,
    AppointmentSlot,
    Organization,
    Property,
)
from app.db.session import DatabaseManager, set_transaction_identity, set_transaction_identity_and_agent
from app.tools.confirmation import SessionToolMemory
from app.tools.dental import (
    book_appointment_transactional,
    check_appointment_availability,
    prepare_appointment_booking,
)
from app.tools.real_estate import (
    check_property_availability,
    get_property_details,
    search_properties,
)
from app.tools.schemas import (
    CheckAppointmentAvailabilityInput,
    PrepareAppointmentBookingInput,
    PropertyReferenceInput,
    SearchPropertiesInput,
)
from app.tools.seed import seed_agent_business_data


async def _create_temp_auth_user(supabase_url: str, secret_key: str, label: str) -> uuid.UUID:
    email = f"m5_{label}_{uuid.uuid4().hex[:8]}@example.invalid"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            f"{supabase_url}/auth/v1/admin/users",
            headers={"apikey": secret_key, "Authorization": f"Bearer {secret_key}"},
            json={"email": email, "password": f"Tmp!{secrets.token_hex(12)}", "email_confirm": True},
        )
        resp.raise_for_status()
        return uuid.UUID(resp.json()["id"])


async def _delete_temp_auth_user(supabase_url: str, secret_key: str, user_id: uuid.UUID) -> None:
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.delete(
                f"{supabase_url}/auth/v1/admin/users/{user_id}",
                headers={"apikey": secret_key, "Authorization": f"Bearer {secret_key}"},
            )
    except Exception:
        pass


@pytest.mark.asyncio
async def test_m5_rls_isolation_concurrency_and_idempotency():
    settings = get_settings()
    if not settings.is_database_configured or not settings.is_storage_configured:
        pytest.skip("Supabase DB/Auth admin not configured")

    supabase_url = settings.supabase_url  # type: ignore[assignment]
    secret_key = settings.supabase_secret_key.get_secret_value()  # type: ignore[union-attr]

    db = DatabaseManager(settings)
    factory = db.session_factory()

    user_a = await _create_temp_auth_user(supabase_url, secret_key, "a")
    user_b = await _create_temp_auth_user(supabase_url, secret_key, "b")
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    agent_a_dental = uuid.uuid4()
    agent_a_dental_2 = uuid.uuid4()
    agent_a_prop = uuid.uuid4()
    agent_b_dental = uuid.uuid4()

    try:
        # Setup orgs & agents under respective identities.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a)
                s.add(Organization(id=org_a, owner_id=user_a, name="M5 Test Org A"))
                await s.flush()
                s.add_all([
                    Agent(
                        id=agent_a_dental, organization_id=org_a,
                        name="Dental A1", system_prompt="Dental.", voice_id="aura-asteria-en",
                    ),
                    Agent(
                        id=agent_a_dental_2, organization_id=org_a,
                        name="Dental A2", system_prompt="Dental 2.", voice_id="aura-asteria-en",
                    ),
                    Agent(
                        id=agent_a_prop, organization_id=org_a,
                        name="Property A3", system_prompt="Prop.", voice_id="aura-asteria-en",
                    ),
                ])

        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_b)
                s.add(Organization(id=org_b, owner_id=user_b, name="M5 Test Org B"))
                await s.flush()
                s.add(
                    Agent(
                        id=agent_b_dental, organization_id=org_b,
                        name="Dental B1", system_prompt="Dental B.", voice_id="aura-asteria-en",
                    )
                )

        # Enable dental tools on agent_a_dental only.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a_dental)
                for tn in (
                    "check_appointment_availability",
                    "prepare_appointment_booking",
                    "book_appointment",
                ):
                    s.add(AgentTool(
                        id=uuid.uuid4(),
                        organization_id=org_a,
                        agent_id=agent_a_dental,
                        tool_name=tn,
                        enabled=True,
                    ))

        # Seed dental on A1 and property on A3 (idempotent: run twice!).
        async with factory() as s:
            async with s.begin():
                res1 = await seed_agent_business_data(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_dental, domain="dental"
                )
        async with factory() as s:
            async with s.begin():
                res2 = await seed_agent_business_data(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_dental, domain="dental"
                )
        assert res1["slots_created"] > 0
        assert res2["slots_created"] == 0

        async with factory() as s:
            async with s.begin():
                prop_seed = await seed_agent_business_data(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_prop, domain="real_estate"
                )
        assert prop_seed["properties_created"] == 15

        # Fail-closed RLS: missing identity or missing agent scope returns 0 rows.
        async with factory() as s:
            async with s.begin():
                rows = (await s.execute(select(Property))).scalars().all()
                assert rows == []
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a)
                rows = (await s.execute(select(Property))).scalars().all()
                assert rows == []
        # Cross-org isolation: User B cannot read User A's slots or properties.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_b, agent_a_prop)
                rows = (await s.execute(select(Property))).scalars().all()
                assert rows == []
        # Cross-agent isolation: Agent A2 cannot read Agent A1's slots.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a_dental_2)
                rows = (await s.execute(select(AppointmentSlot))).scalars().all()
                assert rows == []

        # Dental availability + prepare booking + mandatory concurrent double-booking test.
        mem1 = SessionToolMemory(
            session_id="s1", user_id=str(user_a), organization_id=str(org_a), agent_id=str(agent_a_dental)
        )
        mem2 = SessionToolMemory(
            session_id="s2", user_id=str(user_a), organization_id=str(org_a), agent_id=str(agent_a_dental)
        )
        async with factory() as s:
            async with s.begin():
                avail = await check_appointment_availability(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_dental,
                    args=CheckAppointmentAvailabilityInput(date_text="tomorrow"),
                    memory=mem1,
                )
        # If tomorrow happens to be Sunday, fall back to day after tomorrow.
        if not avail["slots"]:
            async with factory() as s:
                async with s.begin():
                    avail = await check_appointment_availability(
                        s, user_id=user_a, organization_id=org_a, agent_id=agent_a_dental,
                        args=CheckAppointmentAvailabilityInput(date_text="day after tomorrow"),
                        memory=mem1,
                    )
        assert avail["slots"]
        mem2.set_recent_slots(list(mem1.recent_slots))

        async with factory() as s:
            async with s.begin():
                prep1 = await prepare_appointment_booking(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_dental,
                    turn_id=1,
                    args=PrepareAppointmentBookingInput(slot_option=1, customer_name="Alex One"),
                    memory=mem1,
                )
                prep2 = await prepare_appointment_booking(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_dental,
                    turn_id=1,
                    args=PrepareAppointmentBookingInput(slot_option=1, customer_name="Alex Two"),
                    memory=mem2,
                )
        assert prep1["status"] == "confirmation_required"
        assert prep2["status"] == "confirmation_required"
        cfm1 = mem1.active_confirmation()
        cfm2 = mem2.active_confirmation()
        assert cfm1 is not None and cfm2 is not None

        # Synchronized concurrent booking attempt on two independent DB sessions!
        barrier = asyncio.Barrier(2)

        async def _attempt_book(cfm):
            async with factory() as s:
                async with s.begin():
                    await asyncio.wait_for(barrier.wait(), timeout=10.0)
                    return await book_appointment_transactional(
                        s, user_id=user_a, organization_id=org_a, agent_id=agent_a_dental,
                        confirmation=cfm,
                    )

        r1, r2 = await asyncio.wait_for(
            asyncio.gather(_attempt_book(cfm1), _attempt_book(cfm2)),
            timeout=30.0,
        )
        statuses = sorted([r1["status"], r2["status"]])
        assert statuses == ["booked", "slot_conflict"], (r1, r2)

        # Idempotency: replaying the winning confirmation returns the exact same reference.
        winner = cfm1 if r1["status"] == "booked" else cfm2
        win_ref = r1["booking_reference"] if r1["status"] == "booked" else r2["booking_reference"]
        async with factory() as s:
            async with s.begin():
                replay = await book_appointment_transactional(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_dental,
                    confirmation=winner,
                )
        assert replay["status"] == "booked"
        assert replay["reused_idempotent"] is True
        assert replay["booking_reference"] == win_ref

        # Real estate search, details, and live availability change without re-uploading PDF.
        prop_mem = SessionToolMemory(
            session_id="sp", user_id=str(user_a), organization_id=str(org_a), agent_id=str(agent_a_prop)
        )
        async with factory() as s:
            async with s.begin():
                p_res = await search_properties(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_prop,
                    args=SearchPropertiesInput(city="Guwahati", bedrooms="2BHK", max_price_inr="60 lakh"),
                    memory=prop_mem,
                )
        assert p_res["status"] == "found"
        assert len(p_res["properties"]) >= 2
        second_ref = p_res["properties"][1]["listing_reference"]

        async with factory() as s:
            async with s.begin():
                det = await get_property_details(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_prop,
                    args=PropertyReferenceInput(result_option=2),
                    memory=prop_mem,
                )
        assert det["status"] == "found"
        assert det["property"]["listing_reference"] == second_ref

        # Flip status to reserved in DB and verify live availability tool reports it immediately.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity_and_agent(s, user_a, agent_a_prop)
                prop_row = (await s.execute(
                    select(Property).where(
                        Property.agent_id == agent_a_prop,
                        Property.listing_reference == second_ref,
                    )
                )).scalar_one()
                prop_row.availability_status = "reserved"

        async with factory() as s:
            async with s.begin():
                chk = await check_property_availability(
                    s, user_id=user_a, organization_id=org_a, agent_id=agent_a_prop,
                    args=PropertyReferenceInput(result_option=2),
                    memory=prop_mem,
                )
        assert chk["availability_status"] == "reserved"
        assert chk["is_available"] is False
    finally:
        # Clean up temporary synthetic orgs (cascades to agents, slots, appointments, properties).
        for uid, oid in ((user_a, org_a), (user_b, org_b)):
            try:
                async with factory() as s:
                    async with s.begin():
                        await set_transaction_identity(s, uid)
                        await s.execute(delete(Organization).where(Organization.id == oid))
            except Exception:
                pass
            await _delete_temp_auth_user(supabase_url, secret_key, uid)
        await db.dispose()
