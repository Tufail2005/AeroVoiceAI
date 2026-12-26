"""API tests for Milestone 3 document management routes with mocked DB & Storage."""

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.auth import AuthenticatedUser, get_current_user, get_tenant_db
from app.config import Settings
from app.db.models import Agent, Document
from app.main import create_app


def _make_agent(org_id: uuid.UUID, agent_id: uuid.UUID) -> Agent:
    now = datetime.now(tz=UTC)
    return Agent(
        id=agent_id,
        organization_id=org_id,
        name="SmileCare",
        system_prompt="Dental assistant",
        greeting_message=None,
        voice_id="aura-asteria-en",
        is_active=True,
        created_at=now,
        updated_at=now,
    )


def _make_doc(org_id: uuid.UUID, agent_id: uuid.UUID, user_id: uuid.UUID, status: str = "ready") -> Document:
    now = datetime.now(tz=UTC)
    doc_id = uuid.uuid4()
    return Document(
        id=doc_id,
        organization_id=org_id,
        agent_id=agent_id,
        uploaded_by=user_id,
        original_filename="guide.txt",
        display_title="guide",
        storage_path=f"organizations/{org_id}/agents/{agent_id}/documents/{doc_id}/source.txt",
        content_type="text/plain",
        file_size_bytes=42,
        content_sha256="a" * 64,
        status=status,
        page_count=1,
        chunk_count=1 if status == "ready" else 0,
        created_at=now,
        updated_at=now,
    )


def _build_test_client(session: AsyncMock, user: AuthenticatedUser) -> TestClient:
    cfg = Settings(
        app_env="test",
        supabase_url="https://example.supabase.co",
        supabase_secret_key="test-secret",
        gemini_api_key="test-gemini",
    )
    app = create_app(cfg)
    app.dependency_overrides[get_current_user] = lambda: user

    async def _override_db():
        yield session

    app.dependency_overrides[get_tenant_db] = _override_db
    return TestClient(app)


def test_upload_document_and_duplicate_rejection() -> None:
    user = AuthenticatedUser(user_id=uuid.uuid4(), email="owner@test.com")
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    agent = _make_agent(org_id, agent_id)

    session = AsyncMock()
    session.add = MagicMock()
    r_agent = MagicMock()
    r_agent.scalar_one_or_none.return_value = agent
    r_dup_none = MagicMock()
    r_dup_none.scalar_one_or_none.return_value = None
    session.execute = AsyncMock(side_effect=[r_agent, r_dup_none])

    with _build_test_client(session, user) as client:
        storage = MagicMock()
        storage.is_configured = True
        storage.upload_bytes = AsyncMock()
        storage.delete_object = AsyncMock()
        coordinator = MagicMock()
        coordinator.is_busy = False
        coordinator.try_reserve_upload = MagicMock(return_value=True)
        coordinator.release_upload = MagicMock()
        coordinator.schedule = MagicMock()
        client.app.state.storage = storage
        client.app.state.ingestion_coordinator = coordinator

        resp = client.post(
            f"/api/agents/{agent_id}/documents",
            files={"file": ("pricing.txt", b"Root canal costs 4500 INR.", "text/plain")},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["status"] == "pending"
        assert "storage_path" not in body
        storage.upload_bytes.assert_awaited_once()
        coordinator.schedule.assert_called_once()

        # Duplicate upload rejected with 409.
        r_dup_hit = MagicMock()
        r_dup_hit.scalar_one_or_none.return_value = uuid.uuid4()
        session.execute = AsyncMock(side_effect=[r_agent, r_dup_hit])
        dup_resp = client.post(
            f"/api/agents/{agent_id}/documents",
            files={"file": ("pricing.txt", b"Root canal costs 4500 INR.", "text/plain")},
        )
        assert dup_resp.status_code == 409
        assert dup_resp.json()["detail"]["code"] == "duplicate_document"


def test_upload_rejected_when_voice_session_active() -> None:
    user = AuthenticatedUser(user_id=uuid.uuid4(), email="owner@test.com")
    agent_id = uuid.uuid4()
    session = AsyncMock()

    with _build_test_client(session, user) as client:
        client.app.state.session_manager = SimpleNamespace(active_sessions=1, max_sessions=1)
        resp = client.post(
            f"/api/agents/{agent_id}/documents",
            files={"file": ("a.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 409
        assert resp.json()["detail"]["code"] == "voice_session_active"


def test_delete_document_cleans_storage_and_row() -> None:
    user = AuthenticatedUser(user_id=uuid.uuid4(), email="owner@test.com")
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    agent = _make_agent(org_id, agent_id)
    doc = _make_doc(org_id, agent_id, user.user_id)

    session = AsyncMock()
    r_agent = MagicMock()
    r_agent.scalar_one_or_none.return_value = agent
    r_doc = MagicMock()
    r_doc.scalar_one_or_none.return_value = doc
    session.execute = AsyncMock(side_effect=[r_agent, r_doc])

    with _build_test_client(session, user) as client:
        storage = MagicMock()
        storage.is_configured = True
        storage.delete_object = AsyncMock(return_value=True)
        client.app.state.storage = storage

        resp = client.delete(f"/api/agents/{agent_id}/documents/{doc.id}")
        assert resp.status_code == 204
        storage.delete_object.assert_awaited_once_with(doc.storage_path)
        session.delete.assert_awaited_once_with(doc)


def test_retry_failed_document() -> None:
    user = AuthenticatedUser(user_id=uuid.uuid4(), email="owner@test.com")
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    agent = _make_agent(org_id, agent_id)
    doc = _make_doc(org_id, agent_id, user.user_id, status="failed")
    doc.failure_code = "embedding_timeout"
    doc.sanitized_failure_message = "Timed out."

    session = AsyncMock()
    r_agent = MagicMock()
    r_agent.scalar_one_or_none.return_value = agent
    r_doc = MagicMock()
    r_doc.scalar_one_or_none.return_value = doc
    session.execute = AsyncMock(side_effect=[r_agent, r_doc])

    with _build_test_client(session, user) as client:
        coordinator = MagicMock()
        coordinator.is_busy = False
        coordinator.schedule = MagicMock()
        client.app.state.ingestion_coordinator = coordinator

        resp = client.post(f"/api/agents/{agent_id}/documents/{doc.id}/retry")
        assert resp.status_code == 200
        assert resp.json()["status"] == "pending"
        assert resp.json()["failure_code"] is None
        coordinator.schedule.assert_called_once()


@pytest.mark.asyncio
async def test_admission_control_race_25_repetitions() -> None:
    """Verify synchronized upload reservation and voice acquisition cannot both succeed."""
    import asyncio
    from app.rag.ingestion import DocumentIngestionCoordinator
    from app.session_manager import SessionLimitError, SessionManager

    for _ in range(25):
        cfg = Settings(app_env="test")
        manager = SessionManager(max_sessions=1, default_duration_seconds=30)
        coord = DocumentIngestionCoordinator(
            settings=cfg,
            db=MagicMock(),
            storage=MagicMock(),
            embedder=MagicMock(),
        )
        barrier = asyncio.Event()
        upload_won = False
        voice_won = False

        async def try_upload() -> None:
            nonlocal upload_won
            await barrier.wait()
            if coord.try_reserve_upload(active_voice_sessions=manager.active_sessions):
                upload_won = True
                await asyncio.sleep(0)
                coord.release_upload()

        async def try_voice() -> None:
            nonlocal voice_won
            await barrier.wait()
            if coord.is_busy:
                return
            try:
                async with manager.acquire(enforce_duration=False):
                    voice_won = True
                    await asyncio.sleep(0)
            except SessionLimitError:
                return

        t1 = asyncio.create_task(try_upload())
        t2 = asyncio.create_task(try_voice())
        barrier.set()
        await asyncio.gather(t1, t2)
        assert not (upload_won and voice_won)
        assert not coord.is_busy
        assert manager.active_sessions == 0
