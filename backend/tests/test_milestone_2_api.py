"""Offline validation & API tests for /ready, /api/voices, schemas, and /api/agents."""

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.auth import AuthenticatedUser, get_current_user, get_tenant_db
from app.config import Settings
from app.main import create_app
from app.schemas import AgentCreate, AgentUpdate, OrganizationCreate


def test_schema_validation_and_mass_assignment_rejected() -> None:
    ok = AgentCreate(
        name="  Dental Desk  ",
        system_prompt="  You are helpful.  ",
        greeting_message="  Hello!  ",
        voice_id="aura-asteria-en",
    )
    assert ok.name == "Dental Desk"
    assert ok.system_prompt == "You are helpful."
    assert ok.greeting_message == "Hello!"

    with pytest.raises(ValidationError):
        AgentCreate(name="   ", system_prompt="hi", voice_id="aura-asteria-en")

    with pytest.raises(ValidationError):
        AgentCreate(name="x" * 81, system_prompt="hi", voice_id="aura-asteria-en")

    with pytest.raises(ValidationError):
        AgentCreate(name="a", system_prompt="x" * 4001, voice_id="aura-asteria-en")

    with pytest.raises(ValidationError):
        AgentCreate(
            name="a",
            system_prompt="hi",
            greeting_message="x" * 301,
            voice_id="aura-asteria-en",
        )

    with pytest.raises(ValidationError):
        AgentCreate(name="a", system_prompt="hi", voice_id="arbitrary-voice-model")

    # Mass assignment of protected fields must fail validation.
    with pytest.raises(ValidationError):
        AgentCreate(
            name="a",
            system_prompt="hi",
            voice_id="aura-asteria-en",
            organization_id=str(uuid.uuid4()),  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        AgentUpdate(organization_id=str(uuid.uuid4()))  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        OrganizationCreate(name="Org", owner_id=str(uuid.uuid4()))  # type: ignore[call-arg]


def test_ready_endpoint_unconfigured_returns_503() -> None:
    app = create_app(Settings(_env_file=None))
    with TestClient(app) as client:
        resp = client.get("/ready")
        assert resp.status_code == 503
        assert resp.json()["database"] == "unconfigured"


def test_voices_and_auth_enforcement() -> None:
    app = create_app(Settings(_env_file=None))
    with TestClient(app) as client:
        # Missing auth fails closed (401).
        assert client.get("/api/voices").status_code == 401
        assert client.get("/api/agents").status_code == 401
        assert client.get("/api/me").status_code == 401

        user = AuthenticatedUser(user_id=uuid.uuid4(), email="a@example.com")
        app.dependency_overrides[get_current_user] = lambda: user
        resp = client.get("/api/voices")
        assert resp.status_code == 200
        voices = resp.json()
        assert any(v["voice_id"] == "aura-asteria-en" for v in voices)
        assert all(v["language"] == "en" for v in voices)


def test_delete_active_agent_returns_409() -> None:
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    now = datetime.now(tz=UTC)

    class _FakeResult:
        def __init__(self, obj: Any) -> None:
            self._obj = obj

        def scalar_one_or_none(self) -> Any:
            return self._obj

    class _FakeAgent:
        id = agent_id
        organization_id = org_id
        name = "Active Agent"
        system_prompt = "Prompt"
        greeting_message = None
        voice_id = "aura-asteria-en"
        is_active = True
        created_at = now
        updated_at = now

    class _FakeSession:
        async def execute(self, _stmt: Any) -> _FakeResult:
            return _FakeResult(_FakeAgent())

        async def delete(self, _obj: Any) -> None:
            raise AssertionError("Should not delete an active agent")

        async def flush(self) -> None:
            pass

    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=user_id)
    app.dependency_overrides[get_tenant_db] = lambda: _FakeSession()

    with TestClient(app) as client:
        # Simulate an active session using agent_id.
        from app.session_manager import SessionHandle

        app.state.session_manager._sessions["sess-1"] = SessionHandle(
            session_id="sess-1",
            started_at=0.0,
            max_duration_seconds=180.0,
            agent_id=str(agent_id),
        )
        resp = client.delete(f"/api/agents/{agent_id}")
        assert resp.status_code == 409
        assert resp.json()["detail"]["code"] == "agent_in_use"
        app.state.session_manager._sessions.clear()
