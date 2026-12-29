"""Real PostgreSQL RLS isolation tests (skipped unless RLS_TEST_DATABASE_URL is set).

Expected setup:
- Disposable PostgreSQL database migrated with Alembic (``0001_organizations_and_agents``).
- ``aerovoice_runtime`` role provisioned (NOSUPERUSER, NOBYPASSRLS, non-owner).
- ``RLS_TEST_DATABASE_URL`` pointing to the database as ``aerovoice_runtime``.
"""

import os
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db.session import normalize_asyncpg_url, set_transaction_identity

_RLS_URL = os.getenv("RLS_TEST_DATABASE_URL", "").strip()

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        not _RLS_URL,
        reason="RLS_TEST_DATABASE_URL not set (run against disposable PostgreSQL container).",
    ),
]


async def test_rls_cross_tenant_isolation_and_pool_reuse() -> None:
    url, connect_args = normalize_asyncpg_url(_RLS_URL)
    # Force a single pooled connection so A -> B -> A genuinely reuses the same connection.
    engine = create_async_engine(
        url,
        pool_size=1,
        max_overflow=0,
        connect_args=connect_args,
    )
    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    user_a = uuid.uuid4()
    user_b = uuid.uuid4()
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    agent_a = uuid.uuid4()
    agent_b = uuid.uuid4()

    try:
        # 1. Verify runtime role is truly restricted (not superuser, no BYPASSRLS).
        async with factory() as s:
            row = (
                await s.execute(
                    text(
                        "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
                    )
                )
            ).one()
            assert row.rolsuper is False, "Runtime role must NOT be superuser"
            assert row.rolbypassrls is False, "Runtime role must NOT have BYPASSRLS"

        # 2. Missing identity fails closed: cannot read or insert.
        async with factory() as s:
            async with s.begin():
                orgs = (await s.execute(text("SELECT id FROM public.organizations"))).all()
                assert orgs == []
                with pytest.raises(DBAPIError):
                    await s.execute(
                        text(
                            "INSERT INTO public.organizations (id, owner_id, name) "
                            "VALUES (:id, :owner, 'No Identity')"
                        ),
                        {"id": uuid.uuid4(), "owner": user_a},
                    )

        # 3. User A creates Org A and Agent A.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a)
                await s.execute(
                    text(
                        "INSERT INTO public.organizations (id, owner_id, name) "
                        "VALUES (:id, :owner, 'Clinic A')"
                    ),
                    {"id": org_a, "owner": user_a},
                )
                await s.execute(
                    text(
                        "INSERT INTO public.agents (id, organization_id, name, system_prompt, voice_id) "
                        "VALUES (:id, :org, 'Agent A', 'Prompt A', 'aura-asteria-en')"
                    ),
                    {"id": agent_a, "org": org_a},
                )

        # 4. User B creates Org B and Agent B (same pooled connection!).
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_b)
                await s.execute(
                    text(
                        "INSERT INTO public.organizations (id, owner_id, name) "
                        "VALUES (:id, :owner, 'Realty B')"
                    ),
                    {"id": org_b, "owner": user_b},
                )
                await s.execute(
                    text(
                        "INSERT INTO public.agents (id, organization_id, name, system_prompt, voice_id) "
                        "VALUES (:id, :org, 'Agent B', 'Prompt B', 'aura-orion-en')"
                    ),
                    {"id": agent_b, "org": org_b},
                )

        # 5. Direct SQL without WHERE clauses remains strictly isolated.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a)
                visible_agents_a = [
                    r[0] for r in (await s.execute(text("SELECT id FROM public.agents"))).all()
                ]
                assert visible_agents_a == [agent_a]

        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_b)
                visible_agents_b = [
                    r[0] for r in (await s.execute(text("SELECT id FROM public.agents"))).all()
                ]
                assert visible_agents_b == [agent_b]

        # 6. Cross-tenant write/delete/insert/reassignment all blocked.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a)
                upd = await s.execute(
                    text("UPDATE public.agents SET name = 'Hacked' WHERE id = :id"),
                    {"id": agent_b},
                )
                assert upd.rowcount == 0
                dele = await s.execute(
                    text("DELETE FROM public.agents WHERE id = :id"),
                    {"id": agent_b},
                )
                assert dele.rowcount == 0
                with pytest.raises(DBAPIError):
                    await s.execute(
                        text(
                            "INSERT INTO public.agents (id, organization_id, name, system_prompt, voice_id) "
                            "VALUES (:id, :org, 'Injected', 'x', 'aura-asteria-en')"
                        ),
                        {"id": uuid.uuid4(), "org": org_b},
                    )

        # Ownership reassignment on organization blocked by WITH CHECK.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a)
                with pytest.raises(DBAPIError):
                    await s.execute(
                        text(
                            "UPDATE public.organizations SET owner_id = :other WHERE id = :id"
                        ),
                        {"other": user_b, "id": org_a},
                    )

        # 7. Rolled-back transaction clears identity and does not leak to next request.
        async with factory() as s:
            await set_transaction_identity(s, user_a)
            await s.rollback()

        async with factory() as s:
            async with s.begin():
                after_rollback = (
                    await s.execute(text("SELECT id FROM public.agents"))
                ).all()
                assert after_rollback == []
    finally:
        # Clean up only rows created by this test run.
        for owner, org in ((user_a, org_a), (user_b, org_b)):
            async with factory() as s:
                async with s.begin():
                    await set_transaction_identity(s, owner)
                    await s.execute(
                        text("DELETE FROM public.organizations WHERE id = :id"),
                        {"id": org},
                    )
        await engine.dispose()
