"""Telemetry: clocks, power and temperature sampled while etude measures.

Every backend returns a SampledTelemetry. A verified source subclasses it and implements
only `sample()`; the thread, the time windows and the summary format are shared, so
telemetry from different vendors has the same fields. Without a verified source it is
`no_telemetry(reason)`, which samples nothing and says why in every summary.
"""

from __future__ import annotations

import threading
import time
from typing import Any


def _nearest(sorted_values: list[float], p: float) -> float:
    """Nearest-rank quantile: telemetry reports a value that was actually sampled."""
    return sorted_values[min(len(sorted_values) - 1, int(p * (len(sorted_values) - 1) + 0.5))]


class SampledTelemetry:
    """Samples (core clock MHz, power W, temperature C) every `period` seconds on a thread.

    Subclasses set `source`, implement `sample()`, and may set `boost_mhz` and
    `power_limit_w` (in `__init__` or while sampling). `unavailable` is None when the source
    works, else the reason it does not.
    """

    source = ""

    def __init__(self, period: float, unavailable: str | None = None) -> None:
        self.period = period
        self.unavailable = unavailable
        self.boost_mhz: float | None = None
        self.power_limit_w: float | None = None
        self.samples: list[tuple[float, float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> tuple[float, float, float] | None:
        """One (clock MHz, power W, temperature C) reading, or None if this one failed."""
        raise NotImplementedError

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                s = self.sample()
            except Exception:  # noqa: BLE001 - one failed reading must not end the sampling
                s = None
            if s is not None:
                self.samples.append((time.perf_counter(), *s))
            self._stop.wait(self.period)

    def start(self) -> None:
        if self.unavailable is not None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 4 * self.period))

    @staticmethod
    def mark() -> float:
        return time.perf_counter()

    def summary(self, t0: float | None = None, t1: float | None = None) -> dict[str, Any]:
        if self.unavailable is not None:
            return {"available": False, "reason": self.unavailable}
        s = [x for x in self.samples if (t0 is None or x[0] >= t0) and (t1 is None or x[0] <= t1)]
        out: dict[str, Any] = {
            "available": True,
            "source": self.source,
            "period_s": self.period,
            "n_samples": len(s),
            "sm_clock_boost_mhz": self.boost_mhz,
            "power_limit_w": self.power_limit_w,
        }
        if not s:
            return out
        clk = sorted(x[1] for x in s)
        pw = sorted(x[2] for x in s)
        tmp = sorted(x[3] for x in s)
        out.update(
            {
                "sm_clock_mhz": {
                    "p10": _nearest(clk, 0.1),
                    "median": _nearest(clk, 0.5),
                    "max": clk[-1],
                },
                "power_w": {"median": _nearest(pw, 0.5), "max": pw[-1]},
                "temperature_c": {"median": _nearest(tmp, 0.5), "max": tmp[-1]},
            }
        )
        if self.boost_mhz:
            out["sustained_over_boost"] = _nearest(clk, 0.5) / self.boost_mhz
        if self.power_limit_w:
            out["power_over_limit_max"] = pw[-1] / self.power_limit_w
        return out


def no_telemetry(reason: str) -> SampledTelemetry:
    """For a backend without a verified telemetry source: says so in every summary."""
    return SampledTelemetry(0.0, unavailable=reason)
