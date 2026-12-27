"""Exact percentile and summary statistics helpers for voice latency metrics.

Never substitutes zero for unavailable (None) measurements and never computes
averages of averages.
"""

import math
from collections.abc import Iterable
from typing import Any


def _filter_finite(values: Iterable[float | int | None]) -> list[float]:
    clean: list[float] = []
    for v in values:
        if v is None or isinstance(v, bool):
            continue
        f = float(v)
        if math.isfinite(f) and f >= 0.0:
            clean.append(f)
    clean.sort()
    return clean


def percentile(sorted_values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile ``p`` in [0, 100] from sorted values."""
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return round(sorted_values[0], 2)
    rank = (p / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(sorted_values[lo], 2)
    frac = rank - lo
    return round(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]), 2)


def summarize_latency(
    values: Iterable[float | int | None],
    *,
    unit: str = "ms",
    unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """Return ``{count, p50, p95, min, max, unit, unavailable_reason}``."""
    clean = _filter_finite(values)
    if not clean:
        return {
            "count": 0,
            "p50": None,
            "p95": None,
            "min": None,
            "max": None,
            "unit": unit,
            "unavailable_reason": unavailable_reason or "no_samples",
        }
    return {
        "count": len(clean),
        "p50": percentile(clean, 50.0),
        "p95": percentile(clean, 95.0),
        "min": round(clean[0], 2),
        "max": round(clean[-1], 2),
        "unit": unit,
        "unavailable_reason": None,
    }
