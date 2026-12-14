"""Device-time recipes: how one call's device time is measured.

- graph (`graph_l2flush_diff`): graph A = U x [reset, call], graph B = U x [reset],
  replayed alternately; a sample is (A - B) / U. Cold L2, no host gaps.
- profiler (`profiler_kernel_sum_l2flush`), for backends without graph capture: reset,
  call, and sum the device time of the kernels between two resets on the profiler
  timeline.

"reset" is what must happen before every timed call: restore in-place inputs, then flush
L2. The two recipes differ systematically, so results are compared only within one.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

import torch

from maestro_etude.backends.base import Backend, GraphUnsupported, ProfilerUnavailable
from maestro_etude.results import RECIPE_IDS
from maestro_etude.tensors import flatten
from maestro_etude.timing import time_replays, unrolled


class Timer(Protocol):
    """One recipe set up for one call: RECIPES[recipe](be, call, reset, dev, unroll)."""

    recipe: str  # the id recorded in timing.recipe

    def measure(
        self, n: int, rounds: int, cooldown_s: float
    ) -> tuple[list[float], list[list[float]]]:
        """Cold-L2 device time per call: (all samples, samples per round)."""
        ...

    def replay(self) -> list[torch.Tensor]:
        """Run the timed path once more; its outputs (for the integrity checks)."""
        ...

    def release(self) -> None: ...

    def hot(self, n: int) -> list[float]:
        """Warm-L2 device time per call (no reset between calls). Usable after release()."""
        ...

    def describe(self) -> dict[str, Any]: ...


def _in_rounds(
    sample: Callable[[], list[float]], rounds: int, cooldown_s: float
) -> tuple[list[float], list[list[float]]]:
    """`rounds` batches of samples, a cooldown between them: (all samples, per round)."""
    per_round = []
    for r in range(rounds):
        if r:
            time.sleep(cooldown_s)
        per_round.append(sample())
    return [x for r in per_round for x in r], per_round


# ---------------------------------------------------------------- graph


class GraphDiffTimer:
    recipe = RECIPE_IDS["graph"]

    def __init__(
        self,
        be: Backend,
        call: Callable[[], Any],
        reset: Callable[[], Any],
        dev: torch.device,
        unroll: int,
    ) -> None:
        self.be, self.call, self.dev, self.unroll = be, call, dev, unroll

        def body_a():
            out = None
            for _ in range(unroll):
                reset()
                out = call()
            return out

        self.graph_a, self.out_a = be.capture_graph(body_a, dev)
        self.graph_b, _ = be.capture_graph(unrolled(reset, unroll), dev)

    def measure(
        self, n: int, rounds: int, cooldown_s: float
    ) -> tuple[list[float], list[list[float]]]:
        def sample() -> list[float]:
            ta, tb = time_replays(self.be, [self.graph_a, self.graph_b], n, self.dev)
            return [(a - b) / self.unroll for a, b in zip(ta, tb)]

        return _in_rounds(sample, rounds, cooldown_s)

    def replay(self) -> list[torch.Tensor]:
        self.graph_a.replay()
        self.be.synchronize(self.dev)
        return flatten(self.out_a)

    def release(self) -> None:
        del self.graph_a, self.graph_b, self.out_a

    def hot(self, n: int) -> list[float]:
        """Two unroll levels without resets; the slope removes the replay overhead."""
        hi = max(self.unroll, 8)  # a slow call may be timed one per graph; the slope needs two
        lo = max(2, hi // 4)
        g_hi, _ = self.be.capture_graph(unrolled(self.call, hi), self.dev)
        g_lo, _ = self.be.capture_graph(unrolled(self.call, lo), self.dev)
        t_hi, t_lo = time_replays(self.be, [g_hi, g_lo], n, self.dev)
        del g_hi, g_lo
        return [(a - b) / (hi - lo) for a, b in zip(t_hi, t_lo)]

    def describe(self) -> dict[str, Any]:
        return {"recipe": self.recipe, "unroll": self.unroll}


# ---------------------------------------------------------------- profiler

SEP_LABEL = "etude::separator"


def _profiled(be: Backend, dev: torch.device, n: int, separator, call) -> tuple[list, list]:
    """n x [separator, call] under the device profiler, from an idle device: (separator
    spans, device activities that are not annotations), each sorted by start."""
    from torch.profiler import ProfilerActivity, profile, record_function

    be.synchronize(dev)
    with profile(activities=[ProfilerActivity.CPU, be.profiler_activity()]) as prof:
        for _ in range(n):
            with record_function(SEP_LABEL):
                separator()
            call()
        be.synchronize(dev)
    on_device = [e for e in prof.events() if not str(e.device_type).endswith("CPU")]

    def is_annotation(e: Any) -> bool:
        return bool(getattr(e, "is_user_annotation", False)) or e.name == SEP_LABEL

    def start(e: Any) -> float:
        return e.time_range.start

    seps = sorted((e for e in on_device if e.name == SEP_LABEL), key=start)
    return seps, sorted((e for e in on_device if not is_annotation(e)), key=start)


def kernel_time_samples(
    be: Backend,
    dev: torch.device,
    call: Callable[[], Any],
    n: int,
    separator: Callable[[], Any],
) -> tuple[list[float], list[int]]:
    """n x [separator, call] under the device profiler: (device time per call, kernels per
    call). The separator's own kernels are learned first, by profiling it alone."""
    seps, acts = _profiled(be, dev, 1, separator, lambda: None)
    if len(seps) != 1 or not acts:
        raise RuntimeError(
            "profiler recorded no device-side span for the separator: cannot attribute kernels"
        )
    sig = [e.name for e in acts]
    seps, acts = _profiled(be, dev, n, separator, call)
    return attribute(seps, acts, sig, n)


def attribute(
    seps: list[Any], acts: list[Any], sig: list[str], n: int
) -> tuple[list[float], list[int]]:
    """Split device activities into per-call windows at the separator spans.

    Attribution is by device timeline, not by the profiler's operator tree: kernels launched
    straight from Python (CuTe DSL) hang under no annotation. A window must open with the
    separator's own kernels; a kernel that starts before the separator ends (programmatic
    dependent launch) counts only from the separator's end.
    """
    if len(seps) != n:
        raise RuntimeError(
            f"profiler recorded {len(seps)} device-side separator spans, expected {n}: "
            "cannot attribute kernels to calls"
        )
    bounds = [e.time_range.start for e in seps] + [float("inf")]
    times, counts = [], []
    for i in range(n):
        win = [e for e in acts if bounds[i] <= e.time_range.start < bounds[i + 1]]
        head, rest = win[: len(sig)], win[len(sig) :]
        if [e.name for e in head] != sig:
            raise RuntimeError(
                f"sample {i}: the window does not open with the separator's activities "
                f"{sig}, got {[e.name for e in head]}: cannot attribute kernels"
            )
        sep_end = max(e.time_range.end for e in head)
        times.append(
            sum(max(0.0, e.time_range.end - max(e.time_range.start, sep_end)) for e in rest)
        )
        counts.append(len(rest))
    return times, counts


class ProfilerTimer:
    recipe = RECIPE_IDS["profiler"]

    def __init__(
        self,
        be: Backend,
        call: Callable[[], Any],
        reset: Callable[[], Any],
        dev: torch.device,
        unroll: int = 0,  # unused: every call is its own sample
    ) -> None:
        self.be, self.call, self.reset, self.dev = be, call, reset, dev
        self.kernel_counts: list[int] = []
        for _ in range(3):
            reset()
            call()
        be.synchronize(dev)

    def measure(
        self, n: int, rounds: int, cooldown_s: float
    ) -> tuple[list[float], list[list[float]]]:
        def sample() -> list[float]:
            t, c = kernel_time_samples(self.be, self.dev, self.call, n, separator=self.reset)
            self.kernel_counts += c
            return t

        return _in_rounds(sample, rounds, cooldown_s)

    def replay(self) -> list[torch.Tensor]:
        self.reset()
        out = self.call()
        self.be.synchronize(self.dev)
        return flatten(out)

    def release(self) -> None:
        pass

    def hot(self, n: int) -> list[float]:
        """The separator is a one-element write instead of an L2 flush."""
        marker = torch.zeros(1, device=self.dev)
        times, _ = kernel_time_samples(
            self.be, self.dev, self.call, n, separator=lambda: marker.add_(1.0)
        )
        return times

    def describe(self) -> dict[str, Any]:
        k = self.kernel_counts
        return {
            "recipe": self.recipe,
            "kernels_per_call": {"min": min(k), "max": max(k)} if k else None,
        }


# ---------------------------------------------------------------- choice

RECIPES: dict[str, type[GraphDiffTimer] | type[ProfilerTimer]] = {
    "graph": GraphDiffTimer,
    "profiler": ProfilerTimer,
}


def choose_recipe(be: Backend, dev: torch.device, wanted: str = "auto") -> str:
    """graph when the backend supports capture, else profiler; refuses what it cannot do."""
    if wanted == "auto":
        if be.supports_graph(dev):
            return "graph"
        if be.profiler_activity() is not None:
            return "profiler"
        raise GraphUnsupported(
            f"backend {be.name} supports neither graph capture nor a verified kernel profiler"
        )
    if wanted == "graph" and not be.supports_graph(dev):
        raise GraphUnsupported(f"backend {be.name} does not support graph capture")
    if wanted == "profiler" and be.profiler_activity() is None:
        raise ProfilerUnavailable(f"backend {be.name} has no verified kernel profiler")
    return wanted
