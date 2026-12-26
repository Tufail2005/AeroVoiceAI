"""Tests for the process-local async SessionManager."""

import asyncio

import pytest

from app.session_manager import SessionLimitError, SessionManager, SessionShuttingDownError


@pytest.mark.asyncio
async def test_successful_session_acquisition() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)
    assert manager.active_sessions == 0

    async with manager.acquire() as handle:
        assert handle.session_id
        assert manager.active_sessions == 1

    assert manager.active_sessions == 0


@pytest.mark.asyncio
async def test_concurrent_session_rejection() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)

    async with manager.acquire():
        assert manager.active_sessions == 1
        with pytest.raises(SessionLimitError):
            async with manager.acquire():
                pass
        assert manager.active_sessions == 1

    assert manager.active_sessions == 0


@pytest.mark.asyncio
async def test_session_capacity_recovery() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)
    ids: list[str] = []

    for _ in range(3):
        async with manager.acquire() as handle:
            ids.append(handle.session_id)
            assert manager.active_sessions == 1
        assert manager.active_sessions == 0

    assert len(set(ids)) == 3


@pytest.mark.asyncio
async def test_exception_cleanup() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)

    with pytest.raises(RuntimeError, match="boom"):
        async with manager.acquire():
            assert manager.active_sessions == 1
            raise RuntimeError("boom")

    assert manager.active_sessions == 0


@pytest.mark.asyncio
async def test_cancellation_cleanup() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)
    entered = asyncio.Event()

    async def worker() -> None:
        async with manager.acquire():
            entered.set()
            await asyncio.sleep(10)

    task = asyncio.create_task(worker())
    await entered.wait()
    assert manager.active_sessions == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert manager.active_sessions == 0


@pytest.mark.asyncio
async def test_repeated_cleanup_is_idempotent() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)

    async with manager.acquire() as handle:
        await manager.release(handle.session_id)
        await manager.release(handle.session_id)
        assert manager.active_sessions == 0

    await manager.release(handle.session_id)
    assert manager.active_sessions == 0


@pytest.mark.asyncio
async def test_session_duration_expiry() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=0.05)

    with pytest.raises(TimeoutError):
        async with manager.acquire():
            await asyncio.sleep(1.0)

    assert manager.active_sessions == 0


@pytest.mark.asyncio
async def test_simultaneous_acquisition_attempts() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)
    barrier = asyncio.Barrier(5)
    entered = asyncio.Event()
    release = asyncio.Event()
    successes = 0
    rejections = 0

    async def attempt() -> None:
        nonlocal successes, rejections
        await barrier.wait()
        try:
            async with manager.acquire():
                successes += 1
                entered.set()
                await release.wait()
        except SessionLimitError:
            rejections += 1

    tasks = [asyncio.create_task(attempt()) for _ in range(5)]
    await entered.wait()
    assert manager.active_sessions == 1
    release.set()
    await asyncio.gather(*tasks)

    assert successes == 1
    assert rejections == 4
    assert manager.active_sessions == 0


@pytest.mark.asyncio
async def test_application_shutdown_cleanup() -> None:
    manager = SessionManager(max_sessions=2, default_duration_seconds=10)
    entered = asyncio.Event()

    async def long_session() -> None:
        async with manager.acquire():
            entered.set()
            await asyncio.sleep(10)

    task = asyncio.create_task(long_session())
    await entered.wait()
    assert manager.active_sessions == 1

    await manager.shutdown()
    assert manager.active_sessions == 0
    assert manager.is_shutting_down is True
    assert task.done()
    assert task.cancelled()


@pytest.mark.asyncio
async def test_acquisition_during_shutdown_rejected() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)
    entered = asyncio.Event()
    cleanup_gate = asyncio.Event()

    async def slow_cleanup_session() -> None:
        try:
            async with manager.acquire():
                entered.set()
                try:
                    await asyncio.sleep(10)
                finally:
                    await cleanup_gate.wait()
        except asyncio.CancelledError:
            raise

    task = asyncio.create_task(slow_cleanup_session())
    await entered.wait()
    shutdown_task = asyncio.create_task(manager.shutdown(timeout_seconds=2.0))
    await asyncio.sleep(0.02)

    # Active session stays registered until its cleanup finishes.
    assert manager.is_shutting_down is True
    assert manager.active_sessions == 1
    with pytest.raises(SessionShuttingDownError):
        async with manager.acquire():
            pass

    cleanup_gate.set()
    await shutdown_task
    assert task.done()
    assert manager.active_sessions == 0


@pytest.mark.asyncio
async def test_repeated_shutdown_is_idempotent() -> None:
    manager = SessionManager(max_sessions=1, default_duration_seconds=5)
    await manager.shutdown()
    await manager.shutdown()
    assert manager.is_shutting_down is True
    assert manager.active_sessions == 0
    with pytest.raises(SessionShuttingDownError):
        async with manager.acquire():
            pass
