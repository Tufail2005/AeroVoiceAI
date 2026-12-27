"""Bounded process-local sliding-window rate limiter for single-worker deployment.

Process-local limits reset on restart and are NOT durable provider spend protection.
Always pair with provider-side quotas and spend caps.
"""

import ipaddress
import math
import time
from collections import deque
from collections.abc import Mapping


class SlidingWindowLimiter:
    """In-memory sliding-window counter with strict key bound and lazy expiry."""

    def __init__(
        self,
        *,
        max_events: int,
        window_seconds: float,
        max_keys: int = 2048,
    ) -> None:
        if max_events < 0:
            raise ValueError("max_events must be >= 0")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        self._max_events = max_events
        self._window = float(window_seconds)
        self._max_keys = max_keys
        self._buckets: dict[str, deque[float]] = {}

    def _prune_key(self, key: str, cutoff: float) -> deque[float] | None:
        bucket = self._buckets.get(key)
        if bucket is None:
            return None
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if not bucket:
            self._buckets.pop(key, None)
            return None
        return bucket

    def _evict_if_needed(self, cutoff: float) -> None:
        if len(self._buckets) < self._max_keys:
            return
        for k in list(self._buckets.keys()):
            self._prune_key(k, cutoff)
        while len(self._buckets) >= self._max_keys:
            # dict preserves insertion order; drop oldest key under saturation.
            oldest = next(iter(self._buckets))
            self._buckets.pop(oldest, None)

    def check(self, key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Check whether ``key`` is under limit without consuming allowance."""
        if self._max_events == 0:
            return True, 0
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window
        bucket = self._prune_key(key, cutoff)
        if bucket is not None and len(bucket) >= self._max_events:
            retry_after = max(1, math.ceil((bucket[0] + self._window) - ts))
            return False, retry_after
        return True, 0

    def allow(self, key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Record an attempt for ``key`` if under limit. Returns ``(allowed, retry_after_s)``."""
        if self._max_events == 0:
            return True, 0
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window
        bucket = self._prune_key(key, cutoff)
        if bucket is not None and len(bucket) >= self._max_events:
            retry_after = max(1, math.ceil((bucket[0] + self._window) - ts))
            return False, retry_after
        if bucket is None:
            self._evict_if_needed(cutoff)
            bucket = deque()
            self._buckets[key] = bucket
        bucket.append(ts)
        return True, 0

    def tracked_keys(self) -> int:
        return len(self._buckets)

    def clear(self) -> None:
        self._buckets.clear()


def _parse_valid_ip(raw: str | None) -> str | None:
    if not raw:
        return None
    candidate = raw.strip()
    if not candidate:
        return None
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def client_ip_key(
    client: object | None,
    *,
    headers: Mapping[str, str] | None = None,
    trust_proxy_headers: bool = False,
) -> str:
    """Return client IP for pre-auth rate limiting.

    Ignores all forwarded headers unless ``trust_proxy_headers=True`` (which should
    only be enabled behind a trusted reverse proxy such as Render/Cloudflare).
    When enabled, prefers single-valued edge headers (``CF-Connecting-IP``,
    ``True-Client-IP``) over ``X-Forwarded-For`` and validates IP syntax.
    """
    if trust_proxy_headers and headers is not None:
        for name in ("cf-connecting-ip", "true-client-ip"):
            parsed = _parse_valid_ip(headers.get(name))
            if parsed is not None:
                return parsed
        xff = headers.get("x-forwarded-for")
        if xff:
            # Prefer rightmost valid hop to resist client-prepended spoofing.
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            for part in reversed(parts):
                parsed = _parse_valid_ip(part)
                if parsed is not None:
                    return parsed
    host = getattr(client, "host", None)
    if isinstance(host, str) and host.strip():
        return host.strip()
    return "unknown"
