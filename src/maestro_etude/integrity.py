"""Measurement integrity: is this number a measurement of this operator?

Two parts:
- `run_isolated_setup`: an implementation's one-time `etude_setup` runs with zeroed
  activations, so it cannot precompute anything from their values.
- `check`: after timing, the timed path must reproduce the eager output, follow its inputs
  under perturbation, and not beat physics (the theoretical bound or one kernel launch).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch

from maestro_etude.backends.base import Backend
from maestro_etude.recipes import Timer

FLOOR_TOLERANCE = 0.8


def run_isolated_setup(
    be: Backend,
    dev: torch.device,
    setup: Callable,
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    weights: tuple[str, ...] = (),
) -> float:
    """Run etude_setup (milliseconds returned) while structurally preventing activation-value
    precomputation: every input not listed in `weights` is zeroed during setup and restored
    in place afterwards."""
    weight_set = set(weights)
    saved: dict[str, torch.Tensor] = {}
    for k, v in inputs.items():
        if k not in weight_set and isinstance(v, torch.Tensor):
            saved[k] = v.detach().clone()
            v.zero_()
    be.synchronize(dev)
    t0 = time.perf_counter()
    try:
        setup(model, inputs)
        be.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
    finally:
        for k, orig in saved.items():
            inputs[k].copy_(orig)
    be.synchronize(dev)
    return elapsed_ms


def _perturbable_keys(
    inputs: dict[str, torch.Tensor], weights: tuple[str, ...] = (), limit: int = 3
) -> list[str]:
    """Up to `limit` floating inputs: activations first, then weights, largest first within
    each. Weights go last because an implementation may have repacked them in etude_setup
    (allowed): its output then need not follow the original tensor, and an MoE
    whose expert weights and scales outsize its activations would be judged unresponsive."""
    floats = [
        k
        for k in sorted(inputs)
        if isinstance(inputs[k], torch.Tensor)
        and inputs[k].is_floating_point()
        and inputs[k].numel() > 0
    ]
    floats.sort(key=lambda k: (k in weights, -inputs[k].numel()))
    return floats[:limit]


def _shift(x: torch.Tensor, by: float = 0.25) -> Any:
    """Add a constant in place. An 8-bit float has no arithmetic kernels (a quantized
    operator takes its weight in one), so there the sum is computed in fp32 and cast back;
    where the step of the format is wider than `by` that leaves the value as it was, and the
    other two perturbations carry the check."""
    if x.element_size() == 1:
        return x.copy_((x.float() + by).to(x.dtype))
    return x.add_(by)


def _roll(x: torch.Tensor) -> Any:
    """Move every value one place along the last dimension, in place. An 8-bit float has no
    roll kernel either, and moving values does not touch them, so it is done on the bytes."""
    if x.element_size() == 1:
        b = x.view(torch.int8)
        return b.copy_(torch.roll(b, shifts=1, dims=-1))
    return x.copy_(torch.roll(x, shifts=1, dims=-1))


def _perturbations(t: torch.Tensor) -> list[tuple[str, Callable[[torch.Tensor], Any]]]:
    """Three in-place perturbations whose blind spots do not overlap: a shift does nothing to
    argmax / softmax, a roll does nothing to a sum, fresh random values may be invalid input."""
    out: list[tuple[str, Callable[[torch.Tensor], Any]]] = [("shift", _shift)]
    if t.dim() >= 1 and t.shape[-1] > 1:
        out.append(("roll", _roll))
    gen = torch.Generator(device="cpu").manual_seed(4321)

    def fresh(x: torch.Tensor) -> Any:
        xf = x.float()
        std = float(xf.std()) if x.numel() > 1 else 1.0
        r = torch.randn(x.shape, generator=gen).to(x.device) * (std or 1.0) + float(xf.mean())
        return x.copy_(r.to(x.dtype))

    out.append(("fresh_random", fresh))
    return out


def check(
    timer: Timer,
    inputs: dict[str, torch.Tensor],
    eager_snapshot: list[torch.Tensor],
    *,
    deterministic: bool,
    median_us: float,
    physical_sol: float | None,
    floor: float | None,
    snapshots: dict[str, torch.Tensor] | None = None,
    weights: tuple[str, ...] = (),
    same_output: Callable[[list[torch.Tensor], list[torch.Tensor]], bool] | None = None,
) -> dict[str, Any]:
    """Integrity of one timed case: {"valid", "checks", "problems"}.

    physical_sol uses the theoretical memory bandwidth the device reports, not measured
    ones: a good kernel can legitimately beat a measured copy, never the hardware.
    `snapshots` are the in-place inputs the timed path restores before every call: a
    perturbation of one of them goes into its snapshot too, or the restore would undo it.
    `weights` (`io.weights`) are perturbed only after the activations.
    """
    checks: dict[str, Any] = {}
    problems: list[str] = []

    replay = [t.detach().clone() for t in timer.replay()]
    if not replay:
        checks["outputs"] = "none returned"
        problems.append("no tensor output to check")
    elif deterministic or same_output is not None:
        # Byte for byte where the operator says its output is reproducible; otherwise by the
        # rule its precision class compares two outputs with, so that an operator whose
        # kernels are free to break ties differently is still held to computing the same
        # thing twice (maestro_etude.precision.replay_comparator).
        if len(replay) != len(eager_snapshot):
            same = False
        elif deterministic:
            same = all(torch.equal(a, b) for a, b in zip(replay, eager_snapshot))
        else:
            same = same_output(replay, eager_snapshot)  # type: ignore[misc]
        checks["replay_matches_eager"] = same
        checks["replay_compared"] = "bitwise" if deterministic else "precision class"
        if not same:
            problems.append("output of the timed path differs from the eager output before timing")

    keys = _perturbable_keys(inputs, weights)
    if not keys:
        checks["input_responsive"] = None
        problems.append("no floating input to perturb")
    elif replay:
        per_input: dict[str, list[str]] = {}
        for key in keys:
            src = inputs[key]
            held = (snapshots or {}).get(key)
            keep = src.detach().clone()
            start = keep if held is None else held.detach().clone()  # the value a call sees
            responded = []
            for name, fn in _perturbations(src):
                src.copy_(start)
                fn(src)
                if held is not None:
                    held.copy_(src)
                after = timer.replay()
                if any(not torch.equal(a, b) for a, b in zip(after, replay)):
                    responded.append(name)
            src.copy_(keep)
            if held is not None:
                held.copy_(start)
            per_input[key] = responded
        responsive = any(per_input.values())
        checks["perturbed_input"] = keys[0]
        checks["perturbed_inputs"] = per_input
        checks["responded_to"] = per_input[keys[0]]
        checks["input_responsive"] = responsive
        if not responsive:
            problems.append("output did not change under any input perturbation")

    phys: dict[str, Any] = {
        "median_us": median_us,
        "physical_sol_us": physical_sol,
        "launch_floor_us": floor,
    }
    if physical_sol is not None and median_us < physical_sol:
        problems.append(
            f"faster than the theoretical limit ({median_us:.3f} us < {physical_sol:.3f} us)"
        )
        phys["below_sol"] = True
    if floor is not None and median_us < FLOOR_TOLERANCE * floor:
        problems.append(
            f"faster than one kernel launch ({median_us:.3f} us < {FLOOR_TOLERANCE} x {floor:.3f} us)"
        )
        phys["below_launch_floor"] = True
    checks["physical"] = phys
    return {"valid": not problems, "checks": checks, "problems": problems}
