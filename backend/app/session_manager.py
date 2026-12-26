"""Process-local in-memory session concurrency manager.

Guarantees are scoped to a single process and require running Uvicorn with
``--workers 1``.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

logger = logging.getLogger(__name__)


class SessionLimitError(RuntimeError):
    """Raised when the maximum concurrent session limit is already reached."""


class SessionShuttingDownError(RuntimeError):
    """Raised when a new session is requested while the manager is shutting down."""


@dataclass(slots=True)
class SessionHandle:
    """Represents a single active voice session slot."""

    session_id: str
    started_at: float
    max_duration_seconds: float
    task: asyncio.Task[object] | None = None
    agent_id: str | None = None


class SessionManager:
    """Tracks active voice sessions and enforces concurrency and duration limits."""

    def __init__(
        self,
        max_sessions: int = 1,
        default_duration_seconds: float = 180.0,
        shutdown_timeout_seconds: float = 10.0,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        if default_duration_seconds <= 0:
            raise ValueError("default_duration_seconds must be > 0")
        if shutdown_timeout_seconds <= 0:
            raise ValueError("shutdown_timeout_seconds must be > 0")
        self._max_sessions = max_sessions
        self._default_duration_seconds = float(default_duration_seconds)
        self._shutdown_timeout_seconds = float(shutdown_timeout_seconds)
        self._sessions: dict[str, SessionHandle] = {}
        self._shutting_down = False
        self._lock = asyncio.Lock()

    @property
    def max_sessions(self) -> int:
        return self._max_sessions

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)

    @property
    def is_shutting_down(self) -> bool:
        return self._shutting_down

    def is_agent_active(self, agent_id: str) -> bool:
        """Return True if any active voice session is currently using ``agent_id``."""
        return any(handle.agent_id == agent_id for handle in self._sessions.values())

    @asynccontextmanager
    async def acquire(
        self,
        *,
        duration_seconds: float | None = None,
        enforce_duration: bool = True,
        agent_id: str | None = None,
    ) -> AsyncIterator[SessionHandle]:
        """Acquire a session slot, enforce max duration, and always release on exit."""
        limit = (
            self._default_duration_seconds
            if duration_seconds is None
            else float(duration_seconds)
        )
        if limit <= 0:
            raise ValueError("duration_seconds must be > 0")

        async with self._lock:
            if self._shutting_down:
                raise SessionShuttingDownError("Server is shutting down.")
            if len(self._sessions) >= self._max_sessions:
                raise SessionLimitError(
                    f"Server busy: {len(self._sessions)}/{self._max_sessions} active sessions."
                )
            session_id = uuid.uuid4().hex
            handle = SessionHandle(
                session_id=session_id,
                started_at=time.monotonic(),
                max_duration_seconds=limit,
                task=asyncio.current_task(),
                agent_id=agent_id,
            )
            self._sessions[session_id] = handle

        logger.info(
            "session_acquired",
            extra={
                "session_id": session_id,
                "active_sessions": self.active_sessions,
                "max_sessions": self._max_sessions,
            },
        )
        try:
            if enforce_duration:
                async with asyncio.timeout(limit):
                    yield handle
            else:
                yield handle
        finally:
            await self.release(session_id)

    async def release(self, session_id: str) -> None:
        """Idempotently release a session slot."""
        async with self._lock:
            removed = self._sessions.pop(session_id, None)
        if removed is not None:
            logger.info(
                "session_released",
                extra={
                    "session_id": session_id,
                    "active_sessions": self.active_sessions,
                    "duration_ms": int((time.monotonic() - removed.started_at) * 1000),
                },
            )

    async def shutdown(self, timeout_seconds: float | None = None) -> None:
        """Reject new sessions, cancel active tasks, and wait with a bounded timeout.

        Safe to call repeatedly. Active session entries are retained until each
        task's ``finally`` block releases its slot or the bounded timeout elapses.
        """
        timeout = (
            self._shutdown_timeout_seconds
            if timeout_seconds is None
            else float(timeout_seconds)
        )
        current = asyncio.current_task()
        async with self._lock:
            self._shutting_down = True
            handles = list(self._sessions.values())

        tasks_to_cancel = [
            handle.task
            for handle in handles
            if handle.task is not None and handle.task is not current and not handle.task.done()
        ]
        for task in tasks_to_cancel:
            task.cancel()

        timed_out = False
        if tasks_to_cancel:
            try:
                async with asyncio.timeout(timeout):
                    await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
            except TimeoutError:
                timed_out = True
                logger.warning(
                    "sessions_shutdown_timeout",
                    extra={
                        "pending_sessions": self.active_sessions,
                        "timeout_seconds": timeout,
                    },
                )

        if handles or timed_out:
            logger.info(
                "sessions_shutdown",
                extra={
                    "targeted_sessions": len(handles),
                    "remaining_sessions": self.active_sessions,
                    "timed_out": timed_out,
                },
            )
