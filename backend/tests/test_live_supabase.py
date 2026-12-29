"""Opt-in live Supabase integration tests (real Auth users, FK intact, aerovoice_runtime RLS).

Explicitly skipped unless ``RUN_LIVE_SUPABASE_TESTS=1`` is set.
Privileged ``SUPABASE_SECRET_KEY`` is used ONLY in test fixture setup/teardown
to provision and delete the two synthetic test users for this run; application
runtime requests and direct RLS checks strictly use ``aerovoice_runtime`` and
short-lived Supabase Auth JWTs.

Run safely:
    cd backend
    $env:RUN_LIVE_SUPABASE_TESTS="1"
    uv run pytest -W error::RuntimeWarning tests/test_live_supabase.py -v
"""

import os
import secrets
import uuid
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.db.session import normalize_asyncpg_url, set_transaction_identity
from app.main import create_app

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_SUPABASE_TESTS") != "1",
        reason="Opt-in live Supabase test (set RUN_LIVE_SUPABASE_TESTS=1).",
    ),
]


def _env_var(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        from pathlib import Path

        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return ""


async def _admin_create_user(
    client: httpx.AsyncClient, supa_url: str, secret_key: str, email: str, password: str
) -> str:
    resp = await client.post(
        f"{supa_url}/auth/v1/admin/users",
        headers={"apikey": secret_key, "Authorization": f"Bearer {secret_key}"},
        json={"email": email, "password": password, "email_confirm": True},
    )
    assert resp.status_code in (200, 201), f"admin create user failed: {resp.status_code}"
    return resp.json()["id"]


async def _admin_delete_user(
    client: httpx.AsyncClient, supa_url: str, secret_key: str, user_id: str
) -> None:
    await client.delete(
        f"{supa_url}/auth/v1/admin/users/{user_id}",
        headers={"apikey": secret_key, "Authorization": f"Bearer {secret_key}"},
    )


async def _login(
    client: httpx.AsyncClient, supa_url: str, pub_key: str, email: str, password: str
) -> str:
    resp = await client.post(
        f"{supa_url}/auth/v1/token?grant_type=password",
        headers={"apikey": pub_key},
        json={"email": email, "password": password},
    )
    assert resp.status_code == 200, f"login failed: {resp.status_code}"
    return resp.json()["access_token"]


async def test_live_supabase_auth_api_rls_and_ws_isolation() -> None:
    settings = get_settings()
    supa_url = (settings.supabase_url or "").rstrip("/")
    pub_key = (
        settings.supabase_publishable_key.get_secret_value()
        if settings.supabase_publishable_key
        else ""
    )
    db_url_raw = (
        settings.database_url.get_secret_value() if settings.database_url else ""
    )
    secret_key = _env_var("SUPABASE_SECRET_KEY")

    assert supa_url and pub_key and db_url_raw and secret_key, (
        "SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, DATABASE_URL, and SUPABASE_SECRET_KEY must be set."
    )

    tag = uuid.uuid4().hex[:8]
    email_a = f"m2-it-a-{tag}@example.com"
    email_b = f"m2-it-b-{tag}@example.com"
    pw_a = f"Aero!{secrets.token_urlsafe(16)}"
    pw_b = f"Aero!{secrets.token_urlsafe(16)}"
    user_a_id = ""
    user_b_id = ""

    try:
        async with httpx.AsyncClient(timeout=15.0) as http:
            user_a_id = await _admin_create_user(http, supa_url, secret_key, email_a, pw_a)
            user_b_id = await _admin_create_user(http, supa_url, secret_key, email_b, pw_b)
            tok_a = await _login(http, supa_url, pub_key, email_a, pw_a)
            tok_b = await _login(http, supa_url, pub_key, email_b, pw_b)

        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        app = create_app(settings)
        # Ensure unauthorized WS access never builds a pipeline.
        pipeline_mock = MagicMock(side_effect=AssertionError("Pipeline must not be built"))
        app.state.voice_pipeline_factory = pipeline_mock

        with TestClient(app) as client:
            assert client.get("/ready").status_code == 200
            assert client.get("/api/me", headers={"Authorization": "Bearer bad"}).status_code == 401

            org_a = client.post("/api/organizations", headers=hdr_a, json={"name": f"Org A {tag}"}).json()
            org_b = client.post("/api/organizations", headers=hdr_b, json={"name": f"Org B {tag}"}).json()
            assert "owner_id" not in org_a and "owner_id" not in org_b

            a_resp = client.post(
                "/api/agents",
                headers=hdr_a,
                json={"name": f"Agent A {tag}", "system_prompt": "Prompt A", "voice_id": "aura-asteria-en"},
            )
            b_resp = client.post(
                "/api/agents",
                headers=hdr_b,
                json={"name": f"Agent B {tag}", "system_prompt": "Prompt B", "voice_id": "aura-luna-en"},
            )
            assert a_resp.status_code == 201 and b_resp.status_code == 201
            agent_a = a_resp.json()
            agent_b = b_resp.json()

            # Cross-tenant API matrix.
            assert [x["id"] for x in client.get("/api/agents", headers=hdr_a).json()] == [agent_a["id"]]
            assert [x["id"] for x in client.get("/api/agents", headers=hdr_b).json()] == [agent_b["id"]]
            assert client.get(f"/api/agents/{agent_b['id']}", headers=hdr_a).status_code == 404
            assert client.patch(f"/api/agents/{agent_b['id']}", headers=hdr_a, json={"name": "Nope"}).status_code == 404
            assert client.delete(f"/api/agents/{agent_b['id']}", headers=hdr_a).status_code == 404
            assert client.get(f"/api/agents/{agent_a['id']}", headers=hdr_b).status_code == 404
            assert client.post(
                "/api/agents",
                headers=hdr_a,
                json={"name": "Spoof", "system_prompt": "X", "voice_id": "aura-asteria-en", "organization_id": org_b["id"]},
            ).status_code == 422
            assert client.patch(
                f"/api/organizations/{org_a['id']}",
                headers=hdr_a,
                json={"name": org_a["name"], "owner_id": user_b_id},
            ).status_code == 422

            # Unauthorized WebSocket access creates no pipeline.
            with client.websocket_connect("/ws", headers={"origin": settings.cors_origins[0]}) as ws:
                ws.send_json({"type": "authenticate", "access_token": tok_a, "agent_id": agent_b["id"]})
                ev = ws.receive_json()
                assert ev["type"] == "error" and ev["code"] == "agent_not_found"
            pipeline_mock.assert_not_called()

        # Direct PostgreSQL RLS checks using aerovoice_runtime and a single pooled connection.
        url, connect_args = normalize_asyncpg_url(db_url_raw)
        engine = create_async_engine(url, pool_size=1, max_overflow=0, connect_args=connect_args)
        factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
        try:
            ua, ub = uuid.UUID(user_a_id), uuid.UUID(user_b_id)
            oa, ob = uuid.UUID(org_a["id"]), uuid.UUID(org_b["id"])
            aa, ab = uuid.UUID(agent_a["id"]), uuid.UUID(agent_b["id"])

            async with factory() as s:
                row = (
                    await s.execute(
                        text("SELECT current_user, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
                    )
                ).one()
                assert row.current_user == "aerovoice_runtime"
                assert row.rolsuper is False and row.rolbypassrls is False

            # Missing identity fails closed.
            async with factory() as s:
                async with s.begin():
                    assert (await s.execute(text("SELECT id FROM public.organizations"))).all() == []
                    assert (await s.execute(text("SELECT id FROM public.agents"))).all() == []

            # Pooled connection reuse: A -> B.
            async with factory() as s:
                async with s.begin():
                    await set_transaction_identity(s, ua)
                    assert [r[0] for r in (await s.execute(text("SELECT id FROM public.agents"))).all()] == [aa]
            async with factory() as s:
                async with s.begin():
                    await set_transaction_identity(s, ub)
                    assert [r[0] for r in (await s.execute(text("SELECT id FROM public.agents"))).all()] == [ab]

            # Cross-tenant write/delete/insert/ownership reassignment blocked.
            async with factory() as s:
                async with s.begin():
                    await set_transaction_identity(s, ua)
                    assert (await s.execute(text("UPDATE public.agents SET name='X' WHERE id=:id"), {"id": ab})).rowcount == 0
                    assert (await s.execute(text("DELETE FROM public.agents WHERE id=:id"), {"id": ab})).rowcount == 0
                    with pytest.raises(DBAPIError):
                        async with s.begin_nested():
                            await s.execute(
                                text("INSERT INTO public.agents (id, organization_id, name, system_prompt, voice_id) VALUES (:id, :org, 'X', 'X', 'aura-asteria-en')"),
                                {"id": uuid.uuid4(), "org": ob},
                            )
                    with pytest.raises(DBAPIError):
                        async with s.begin_nested():
                            await s.execute(
                                text("UPDATE public.organizations SET owner_id=:other WHERE id=:id"),
                                {"other": ub, "id": oa},
                            )

            # Transaction rollback clears identity.
            async with factory() as s:
                await set_transaction_identity(s, ua)
                await s.rollback()
            async with factory() as s:
                async with s.begin():
                    assert (await s.execute(text("SELECT id FROM public.agents"))).all() == []
        finally:
            await engine.dispose()
    finally:
        async with httpx.AsyncClient(timeout=15.0) as http:
            if user_a_id:
                await _admin_delete_user(http, supa_url, secret_key, user_a_id)
            if user_b_id:
                await _admin_delete_user(http, supa_url, secret_key, user_b_id)
