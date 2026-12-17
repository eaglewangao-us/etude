"""Performance layer: device time per call, with integrity checks.

`Bench` holds what every case of one `etude bench` run shares (the recipe, the L2 flush,
the launch floor); `Bench.run_case` times one case; `run` is the whole command.

Operators that write their inputs in place (`io.mutates`) get those inputs restored from a
snapshot before every flush: each call sees the same values, and still starts from a cold L2.
"""

from __future__ import annotations

import random
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from maestro_etude import EtudeError, integrity, precision, roofline
from maestro_etude.backends.base import Backend
from maestro_etude.recipes import RECIPES, Timer, choose_recipe
from maestro_etude.stats import quantile, summarize
from maestro_etude.tensors import flatten
from maestro_etude.timing import (
    SLOW_CALL_US,
    L2Flusher,
    events_us,
    host_latency,
    pick_unroll,
)

if TYPE_CHECKING:
    from maestro_etude.impls import Impl
    from maestro_etude.operators import Operator
    from maestro_etude.session import Session

SHUFFLE_SEED = 20261209


@dataclass(frozen=True)
class BenchConfig:
    samples: int = 20  # per round
    rounds: int = 3
    cooldown_s: float = 0.5
    host_samples: int = 30
    control_cases: int = 3  # cases each control runs
    recipe: str = "auto"  # auto / graph / profiler


def launch_floor_us(
    be: Backend,
    flush: L2Flusher,
    dev: torch.device,
    flush_us: float,
    n: int,
    recipe: str,
    noop: Callable[[], Any] | None = None,
) -> float:
    """One tiny kernel through the same recipe: a floor any operator with a kernel exceeds.
    `noop` launches it; by default an ordinary one-element add (the PDL variant comes from
    the backend, see Bench)."""
    if noop is None:
        tiny = torch.zeros(1, device=dev)

        def noop():
            tiny.add_(1.0)
            return tiny

    t = RECIPES[recipe](be, noop, flush, dev, pick_unroll(1.0, flush_us))
    samples, _ = t.measure(n, 1, 0.0)
    t.release()
    return quantile(samples, 0.5)


def derived_metrics(
    case: dict[str, Any],
    median_us: float | None,
    valid: bool,
    sol_us: float | None,
    floor_us: float,
) -> dict[str, Any]:
    """Analysis numbers for the JSONL (never in the report): only for a valid measurement."""
    if not (median_us and valid):
        return {}
    from maestro_etude.operators import calls_per_step

    calls = calls_per_step(case)
    if case.get("cost_sharing") != "per_call":  # paid once per step, whatever the calls
        calls = {dep: dict.fromkeys(tiers, 1) for dep, tiers in calls.items()}
    return {
        "sol_attainment": (max(sol_us, floor_us) / median_us) if sol_us is not None else None,
        "launch_share": floor_us / median_us,
        # by deployment and tier: one tier runs per step, so these are alternatives, not parts
        "per_step_us": {
            dep: {tier: median_us * n for tier, n in tiers.items()} for dep, tiers in calls.items()
        },
        "achieved_bandwidth_Bps": (case["Q_read_bytes"] + case["Q_write_bytes"])
        / (median_us * 1e-6),
    }


class Bench:
    """One bench run's shared setup on one device. Refuses a backend it cannot time on."""

    def __init__(self, be: Backend, dev: torch.device, config: BenchConfig) -> None:
        self.be, self.dev, self.config = be, dev, config
        self.flush = L2Flusher(dev, be.l2_bytes(dev))
        try:
            self.recipe = choose_recipe(be, dev, config.recipe)
        except Exception as e:  # noqa: BLE001 - the reason is the message
            raise EtudeError(f"cannot time on this backend: {e}") from None
        self.flush_us = quantile(events_us(be, self.flush, 20, dev, warmup=1), 0.5)
        self.floor_us = launch_floor_us(
            be, self.flush, dev, self.flush_us, config.samples, self.recipe
        )
        # A kernel launched with PDL overlaps the kernel ahead of it and can beat the
        # ordinary floor, so the guard uses the lower of the two where PDL exists.
        self.floor_pdl_us = self._pdl_floor()
        self.guard_floor_us = min(f for f in (self.floor_us, self.floor_pdl_us) if f is not None)

    def _pdl_floor(self) -> float | None:
        noop = self.be.pdl_noop(self.dev)
        if noop is None:
            return None
        try:
            return launch_floor_us(
                self.be,
                self.flush,
                self.dev,
                self.flush_us,
                self.config.samples,
                self.recipe,
                noop,
            )
        except Exception:  # noqa: BLE001 - a PDL launch the recipe cannot time: no PDL floor
            return None

    def run_case(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        *,
        setup: Callable | None,
        sol_us: float | None,
        physical_sol_us: float | None,
        deterministic: bool,
        mutates: tuple[str, ...] = (),
        weights: tuple[str, ...] = (),
        same_output: Callable | None = None,
    ) -> dict[str, Any]:
        """{"setup_ms", "timing", "integrity"} for one case."""
        be, dev, cfg = self.be, self.dev, self.config
        out: dict[str, Any] = {
            "setup_ms": integrity.run_isolated_setup(be, dev, setup, model, inputs, weights=weights)
            if setup is not None
            else None
        }
        snapshots = {
            k: inputs[k].detach().clone()
            for k in mutates
            if k in inputs and isinstance(inputs[k], torch.Tensor)
        }

        def call():
            return model(**inputs)

        def restore() -> None:
            for k, snap in snapshots.items():
                inputs[k].copy_(snap)

        def restore_then_flush() -> None:
            restore()  # after the flush, the restored inputs would sit in L2
            self.flush()

        reset = restore_then_flush if snapshots else self.flush  # runs before every timed call

        with torch.no_grad():
            restore()
            eager = [t.detach().clone() for t in flatten(call())]
            be.synchronize(dev)
            restore()
            # The unroll is sized from the theoretical time. One warm call on the host clock
            # tells an implementation far slower than that (a Python reference as the positive
            # control, say), which would otherwise run the target's worth of calls per graph
            # many times over; only then does it size the unroll.
            t0 = time.perf_counter()
            call()
            be.synchronize(dev)
            eager_us = (time.perf_counter() - t0) * 1e6
            restore()
            est_us = max(sol_us or 0.0, self.floor_us or 1.0, 1.0)
            if eager_us >= SLOW_CALL_US:
                est_us = max(est_us, eager_us)
            unroll = pick_unroll(est_us, self.flush_us)
            timer = RECIPES[self.recipe](be, call, reset, dev, unroll)
            samples, per_round = timer.measure(cfg.samples, cfg.rounds, cfg.cooldown_s)
            dev_stats = summarize(samples, per_round)
            timing = out["timing"] = timer.describe() | {
                "eager_us": eager_us,
                "samples_per_round": cfg.samples,
                "rounds": cfg.rounds,
                "cooldown_s": cfg.cooldown_s,
                "flush": self.flush.describe() | {"flush_us": self.flush_us},
                "device_time_us": dev_stats,
            }
            out["integrity"] = integrity.check(
                timer,
                inputs,
                eager,
                deterministic=deterministic,
                median_us=dev_stats["median"],
                physical_sol=physical_sol_us,
                floor=self.guard_floor_us,
                same_output=same_output,
                snapshots=snapshots,
                weights=weights,
            )
            timer.release()
            timing["device_time_hot_us"] = self._hot(timer, out["integrity"]["valid"], snapshots)
            timing["host_latency_us"] = summarize(
                host_latency(be, call, reset, dev, cfg.host_samples)
            )
        return out

    def _hot(self, timer: Timer, valid: bool, snapshots: dict[str, torch.Tensor]) -> Any:
        """Warm-L2 time, JSONL only. Not for in-place operators: without the restore between
        calls each call would see the previous call's output."""
        if not valid:
            return {"skipped": "integrity check failed"}
        if snapshots:
            return {"skipped": "operator writes its inputs in place"}
        try:
            return summarize(timer.hot(self.config.samples))
        except Exception as e:  # noqa: BLE001 - an auxiliary number must not fail the case
            return {"error": repr(e)}


def run(
    session: Session,
    op: Operator,
    impls: Sequence[Impl],
    *,
    case_patterns: list[str] | None = None,
    peaks: dict[str, float] | None = None,
    peak_sources: dict[str, Any] | None = None,
    config: BenchConfig | None = None,
    plan: dict[str, Any] | None = None,
) -> None:
    """`etude bench`: one perf record per (implementation, case), queued on the session.
    `plan` (results.plan_of) is what the whole command set out to time of this operator,
    when these cases are one card's share of it; without it, these cases are the plan.

    `peaks` are this device's measured spec peaks (for SOL attainment, JSONL only). The
    physical guard uses the device's own theoretical memory bandwidth instead (bus width and
    memory clock it reports): a good kernel may beat a measured copy, never the hardware.
    """
    from maestro_etude.operators import case_seed, select_cases

    be, dev, info = session.backend, session.device, session.info
    config = config or BenchConfig()
    peaks, peak_sources = peaks or {}, peak_sources or {}
    computed_bw = info.get("memory_bandwidth_computed_Bps")
    bench = Bench(be, dev, config)
    print(
        f"bench {op.id} on {info['name']} ({be.name}): recipe={bench.recipe}, "
        f"flush={bench.flush_us:.1f} us, floor={bench.floor_us:.3f} us"
        + (f", PDL floor={bench.floor_pdl_us:.3f} us" if bench.floor_pdl_us is not None else ""),
        flush=True,
    )
    from maestro_etude.results import plan_of

    plan = plan or plan_of(c["id"] for c in select_cases(op, case_patterns))
    common = {"operator": op.describe(), "shape_set": op.shapes.describe(), "plan": plan}
    for impl in impls:
        cases = select_cases(op, case_patterns)
        if impl.role != "under_test":
            cases = cases[: config.control_cases]
        # a fixed pseudo-random order, so no case always follows the same neighbour
        random.Random(SHUFFLE_SEED).shuffle(cases)
        for case in cases:
            t0 = session.mark()
            sol = roofline.sol_us(
                case, peaks, floor_us=bench.floor_us, compute_format=impl.compute_format
            )
            phys_us = roofline.physical_sol_us(case, computed_bw)
            row: dict[str, Any] = {}
            try:
                if impl.state == "unsupported":
                    row["error"] = "implementation declares unsupported"
                else:
                    inputs = op.make_inputs(
                        case, "basic", case_seed(op.id, case["id"], "basic"), dev
                    )
                    model = impl.build(case["init"]).to(dev)
                    row = bench.run_case(
                        model,
                        inputs,
                        setup=impl.setup,
                        sol_us=sol["sol_us"],
                        physical_sol_us=phys_us,
                        deterministic=op.deterministic,
                        mutates=op.mutates,
                        weights=op.weights,
                        same_output=precision.replay_comparator(op, inputs),
                    )
                    del inputs, model
            except be.oom_errors:
                row["error"] = "out of memory"
            except Exception:  # noqa: BLE001 - a capture failure is an error, never a silent fallback
                row["error"] = traceback.format_exc(limit=3)
            be.empty_cache()
            window = (t0, session.mark())
            timing = row.get("timing")
            valid = bool((row.get("integrity") or {}).get("valid"))
            median = timing["device_time_us"]["median"] if timing else None
            session.add(
                "perf",
                common
                | {
                    "impl": impl.describe(),
                    "case": case,
                    "timing": timing,
                    "setup_ms": row.get("setup_ms"),
                    "roofline": sol
                    | {
                        "physical_sol_us": phys_us,
                        "physical_basis": f"theoretical memory bandwidth ({info.get('memory_attr_source')})"
                        if computed_bw
                        else None,
                        "peaks": dict(peak_sources),
                        "launch_floor_us": bench.floor_us,
                        "launch_floor_pdl_us": bench.floor_pdl_us,
                        "peak_source": "measured" if peak_sources else "none",
                    },
                    "derived": derived_metrics(case, median, valid, sol["sol_us"], bench.floor_us),
                    "integrity": row.get("integrity"),
                    "error": row.get("error"),
                },
                window=window,
            )
            print(
                f"  [{impl.name}] {case['id']:<28} "
                f"{'error' if median is None else f'{median:8.3f} us'}  "
                f"integrity={(row.get('integrity') or {}).get('valid')}",
                flush=True,
            )
