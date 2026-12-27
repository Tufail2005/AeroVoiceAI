"""Monotonic idle-session timeout tracker for real-time voice sessions.

Pure standard-library module so tests and callers avoid importing Pipecat.
"""

import asyncio
import time
from collections.abc import Callable
from contextlib import contextmanager
from collections.abc import Iterator


class IdleSessionTracker:
    """Tracks meaningful user activity and active server/assistant holds.

    Silent PCM frames, WebSocket heartbeats, and mute toggles must never call
    ``record_user_activity()``. Active holds (``rag``, ``llm``, ``tts``,
    ``tool``) pause expiration; when the last active hold finishes, the idle
    deadline resets so the user always gets a full window to respond.
    """

    def __init__(
        self,
        timeout_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._timeout_seconds = max(0.0, float(timeout_seconds))
        self._clock = clock
        self._last_activity_at = self._clock()
        self._holds: dict[str, int] = {}
        self._wake_event: asyncio.Event | None = None
        self.expired = False

    @property
    def enabled(self) -> bool:
        return self._timeout_seconds > 0.0

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def has_active_hold(self) -> bool:
        return bool(self._holds)

    @property
    def last_activity_at(self) -> float:
        return self._last_activity_at

    def _wake(self) -> None:
        if self._wake_event is not None:
            self._wake_event.set()

    def record_user_activity(self) -> None:
        """Reset inactivity timer for meaningful user speech/transcript activity."""
        if self.expired:
            return
        self._last_activity_at = self._clock()
        self._wake()

    def begin_hold(self, kind: str) -> None:
        """Mark an active phase (e.g. ``rag``, ``llm``, ``tts``, ``tool``) as running."""
        if self.expired:
            return
        self._holds[kind] = self._holds.get(kind, 0) + 1
        self._wake()

    def end_hold(self, kind: str) -> None:
        """Release one active hold; resets idle clock when the last hold finishes."""
        count = self._holds.get(kind, 0)
        if count <= 1:
            self._holds.pop(kind, None)
        else:
            self._holds[kind] = count - 1
        if not self._holds and not self.expired:
            self._last_activity_at = self._clock()
        self._wake()

    def clear_hold(self, kind: str) -> None:
        """Clear all holds of ``kind`` (e.g. on interruption cancellation)."""
        if self._holds.pop(kind, None) is not None:
            if not self._holds and not self.expired:
                self._last_activity_at = self._clock()
            self._wake()

    @contextmanager
    def hold(self, kind: str) -> Iterator[None]:
        """Context manager wrapper around ``begin_hold``/``end_hold``."""
        self.begin_hold(kind)
        try:
            yield
        finally:
            self.end_hold(kind)

    def remaining_seconds(self) -> float | None:
        """Return seconds until idle expiration, or ``None`` if disabled or held."""
        if not self.enabled:
            return None
        if self._holds:
            return None
        return max(0.0, self._timeout_seconds - (self._clock() - self._last_activity_at))

    async def wait_until_idle(self) -> None:
        """Return once the session has been idle for ``timeout_seconds`` with no holds.

        Uses a single event-driven wait loop with no busy polling.
        """
        if not self.enabled:
            # Never fire; caller cancels this task when the session ends.
            await asyncio.Event().wait()
            return
        self._wake_event = asyncio.Event()
        try:
            while True:
                remaining = self.remaining_seconds()
                if remaining is not None and remaining <= 0.0:
                    self.expired = True
                    return
                self._wake_event.clear()
                if remaining is None:
                    await self._wake_event.wait()
                else:
                    try:
                        await asyncio.wait_for(self._wake_event.wait(), timeout=remaining)
                    except TimeoutError:
                        # Re-check under monotonic clock in case a hold/activity raced.
                        recheck = self.remaining_seconds()
                        if recheck is not None and recheck <= 0.0:
                            self.expired = True
                            return
        finally:
            self._wake_event = None
