"""Summary statistics for samples. Torch-free.

Every summary says what its quantiles are quantiles *of*.
"""

from __future__ import annotations

import math
import statistics
from typing import Any


def quantile(xs: list[float], p: float) -> float:
    """Linear-interpolation quantile; NaN for no samples."""
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = p * (len(s) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def median_ci95(xs: list[float]) -> list[float] | None:
    """Distribution-free 95% interval for the median from binomial order statistics."""
    n = len(xs)
    if n < 6:
        return None
    s = sorted(xs)
    for j in range(n // 2, n):
        i = n - 1 - j
        cover = sum(math.comb(n, r) for r in range(i + 1, j + 1)) / 2**n
        if cover >= 0.95:
            return [s[i], s[j]]
    return None


def summarize(samples: list[float], rounds: list[list[float]] | None = None) -> dict[str, Any]:
    """Summary of single-call times; with rounds, also the spread between round medians."""
    out: dict[str, Any] = {
        "n": len(samples),
        "median": quantile(samples, 0.5),
        "p25": quantile(samples, 0.25),
        "p75": quantile(samples, 0.75),
        "min": min(samples) if samples else None,
        "max": max(samples) if samples else None,
        "median_ci95": median_ci95(samples),
        "quantiles_of": "single-call samples",
    }
    if rounds and len(rounds) > 1:
        meds = [quantile(r, 0.5) for r in rounds]
        mean = statistics.fmean(meds)
        out["round_medians"] = meds
        out["between_round_cv"] = (statistics.pstdev(meds) / mean) if mean > 0 else None
    return out


def summarize_rates(rates: list[float]) -> dict[str, Any]:
    """Summary of per-sample rates (spec layer: bandwidth, FLOP/s, or microseconds)."""
    s = summarize(rates)
    return {k: s[k] for k in ("n", "median", "p25", "p75", "max")} | {
        "quantiles_of": "per-sample rates"
    }
