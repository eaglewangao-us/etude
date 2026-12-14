"""Device-timing primitives shared by the spec and perf layers.

These measure; they do not decide what a number means. The perf recipes that turn them
into a device time per call live in `recipes`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch

from maestro_etude.backends.base import Backend, Graph

TARGET_GRAPH_US = 8000.0
MIN_UNROLL, MAX_UNROLL = 8, 400
# A call this long is timed on its own: the graph difference cancels the replay overhead, and
# the unroll only averages noise, which a call of milliseconds does not need.
SLOW_CALL_US = 2000.0


class L2Flusher:
    """Read-mode L2 flush: read a buffer twice the L2 size, so no dirty lines are left
    behind for the next kernel to write back."""

    def __init__(self, dev: torch.device, l2_bytes: int | None, factor: float = 2.0) -> None:
        self.bytes = int((l2_bytes or (64 << 20)) * factor)
        self.buf = torch.ones(self.bytes // 8, dtype=torch.int64, device=dev)
        self.sink = torch.empty((), dtype=torch.int64, device=dev)

    def __call__(self) -> None:
        torch.sum(self.buf, dim=0, out=self.sink)

    def describe(self) -> dict[str, Any]:
        return {"mode": "read", "buffer_bytes": self.bytes}


def events_us(
    be: Backend,
    fn: Callable[[], Any],
    n: int,
    dev: torch.device,
    inner: int = 1,
    warmup: int = 2,
) -> list[float]:
    """Device-event timing of n back-to-back samples of `inner` calls (us per call).

    Only for long kernels: around a short one, events measure host launch, not the device.
    """
    for _ in range(warmup):
        fn()
    be.synchronize(dev)
    ev = [(be.event(), be.event()) for _ in range(n)]
    for s, e in ev:
        s.record()
        for _ in range(inner):
            fn()
        e.record()
    be.synchronize(dev)
    return [s.elapsed_time(e) * 1000.0 / inner for s, e in ev]


def time_replays(be: Backend, graphs: list[Graph], n: int, dev: torch.device) -> list[list[float]]:
    """Replay graphs alternately n times (order reversed every other round); per-graph lists
    of elapsed microseconds."""
    ev = [[(be.event(), be.event()) for _ in range(n)] for _ in graphs]
    for g in graphs:
        g.replay()
    be.synchronize(dev)
    for i in range(n):
        order = range(len(graphs)) if i % 2 == 0 else reversed(range(len(graphs)))
        for j in order:
            s, e = ev[j][i]
            s.record()
            graphs[j].replay()
            e.record()
    be.synchronize(dev)
    return [[s.elapsed_time(e) * 1000.0 for s, e in col] for col in ev]


def unrolled(fn: Callable[[], Any], k: int) -> Callable[[], None]:
    """fn called k times in a row, as one body to capture."""

    def body() -> None:
        for _ in range(k):
            fn()

    return body


def pick_unroll(est_op_us: float, flush_us: float) -> int:
    """Calls per graph: enough for about TARGET_GRAPH_US of work, within [MIN, MAX]; a call
    of SLOW_CALL_US or more may go down to one per graph."""
    u = int(TARGET_GRAPH_US / max(est_op_us + flush_us, 1e-3))
    lo = 1 if est_op_us >= SLOW_CALL_US else MIN_UNROLL
    return max(lo, min(MAX_UNROLL, u))


def host_latency(
    be: Backend,
    call: Callable[[], Any],
    reset: Callable[[], Any],
    dev: torch.device,
    n: int,
) -> list[float]:
    """Eager host clock from issue to device completion, synchronizing every call (us)."""
    for _ in range(3):
        reset()
        call()
    out = []
    for _ in range(n):
        reset()
        be.synchronize(dev)
        t0 = time.perf_counter()
        call()
        be.synchronize(dev)
        out.append((time.perf_counter() - t0) * 1e6)
    return out
