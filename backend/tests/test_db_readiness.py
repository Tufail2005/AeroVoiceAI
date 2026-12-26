"""Regression tests for DatabaseManager.check_ready() and GET /ready."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.session import DatabaseManager
from app.main import create_app


class _FakeEngine:
    def __init__(self, behavior):
        self._behavior = behavior
        self.open_connections = 0
        self.sync_engine = type("_Sync", (), {"pool": None})()

    @asynccontextmanager
    async def connect(self):
        self.open_connections += 1
        try:
            conn = AsyncMock()

            async def _execute(_stmt):
                return await self._behavior()

            conn.execute.side_effect = _execute
            yield conn
        finally:
            self.open_connections -= 1

    async def dispose(self) -> None:
        return None


def _make_manager(timeout: float, behavior) -> tuple[DatabaseManager, _FakeEngine]:
    settings = Settings(
        _env_file=None,
        database_url="postgresql://aerovoice_runtime:pw@localhost:5432/postgres",
        db_connect_timeout=timeout,
    )
    dm = DatabaseManager(settings)
    fake = _FakeEngine(behavior)
    dm._engine = fake  # type: ignore[assignment]
    return dm, fake


async def test_check_ready_uses_configured_timeout_for_slow_success() -> None:
    async def slow_ok():
        await asyncio.sleep(0.05)

    dm, fake = _make_manager(timeout=0.5, behavior=slow_ok)
    assert await dm.check_ready() is True
    assert fake.open_connections == 0


async def test_check_ready_timeout_returns_false_and_releases_connection() -> None:
    async def hangs():
        await asyncio.sleep(5.0)

    dm, fake = _make_manager(timeout=0.05, behavior=hangs)
    assert await dm.check_ready() is False
    assert fake.open_connections == 0


async def test_check_ready_recovers_after_failure() -> None:
    attempts = 0

    async def flaky():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionRefusedError("temporary outage")

    dm, fake = _make_manager(timeout=1.0, behavior=flaky)
    assert await dm.check_ready() is False
    assert fake.open_connections == 0
    assert await dm.check_ready() is True
    assert fake.open_connections == 0


async def test_check_ready_cancellation_propagates_and_releases_connection() -> None:
    started = asyncio.Event()

    async def wait_forever():
        started.set()
        await asyncio.sleep(10.0)

    dm, fake = _make_manager(timeout=5.0, behavior=wait_forever)
    task = asyncio.create_task(dm.check_ready())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert fake.open_connections == 0


def test_ready_endpoint_sanitizes_failure_and_keeps_health_lightweight() -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql://aerovoice_runtime:secretpw@localhost:5432/postgres",
        db_connect_timeout=0.05,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        fake = _FakeEngine(lambda: asyncio.sleep(5.0))
        app.state.db._engine = fake
        # /health stays 200 regardless of DB state.
        h = client.get("/health")
        assert h.status_code == 200
        # /ready returns sanitized 503.
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json() == {"status": "not_ready", "database": "unavailable"}
        assert "secretpw" not in r.text
        assert fake.open_connections == 0
