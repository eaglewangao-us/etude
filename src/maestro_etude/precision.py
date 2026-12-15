"""Precision layer: pass / fail per case and input distribution.

Three outputs per case:

  golden    the reference implementation in fp64 on the CPU: the mathematical truth
  same      the reference implementation at the working precision on the CPU: what a
            correct implementation of this precision gets
  impl      the implementation under test, on the device

The golden is first rounded to the output dtype (fp64 -> dtype -> fp64): the ideal value the
output dtype can hold. Errors are relative, |x - golden| / (|golden| + 1e-7); MERE is their
mean, MARE their maximum. Thresholds depend on the output dtype alone, not on the operator.

  1. NaN positions must match the golden's. An Inf on one side only is replaced by the
     dtype's largest finite value and compared on; Inf on both sides must agree in sign.
  2. Overall: MERE < T and MARE < 10 T passes.
  3. Otherwise the positions are split three ways, and all three must pass:
       small values  |golden| < S and |output| below the cancellation boundary: count
                     errors above E in absolute terms; the implementation may have at
                     most twice the same-precision reference's count (at least 1)
       cancellation  output near zero, golden between S and the cancellation boundary:
                     count relative errors above 10 T, same rule
       normal        the rest: MERE < T and MARE < 10 T, or else no worse than the
                     same-precision reference by more than MARE x5 and MERE x1.5

The verdict is "pass" or "fail"; "error" when the same-precision reference itself is not
usable (its error statistics are not finite), which says nothing about the implementation.
Each precision class has its own comparator; only `reduction` (floating-point computation,
this standard) is implemented. The others are written together with their first operator.

`run` is the `etude compare` loop: one record per (case, distribution).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from maestro_etude import EtudeError
from maestro_etude.tensors import flatten

if TYPE_CHECKING:
    from maestro_etude.impls import Impl
    from maestro_etude.operators import Operator
    from maestro_etude.session import Session

# Thresholds per output dtype. fp64 uses fp32's.
#   threshold        T: MERE < T and MARE < 10 T
#   small_value      S: |golden| below this is the small-value region
#   small_error      E: absolute error above this counts in the small-value region
#   cancel           output and golden below this (golden at least S): cancellation
_F8_E4M3 = getattr(torch, "float8_e4m3fn", None)
_F8_E5M2 = getattr(torch, "float8_e5m2", None)
DTYPE_STANDARD: dict[Any, dict[str, float]] = {
    torch.float16: {
        "threshold": 2**-10,
        "small_value": 2**-11,
        "small_error": 2**-16,
        "cancel": 2**-5,
    },
    torch.bfloat16: {
        "threshold": 2**-7,
        "small_value": 2**-8,
        "small_error": 2**-16,
        "cancel": 2**-3,
    },
    torch.float32: {
        "threshold": 2**-13,
        "small_value": 2**-14,
        "small_error": 2**-30,
        "cancel": 2**-8,
    },
    torch.float64: {
        "threshold": 2**-13,
        "small_value": 2**-14,
        "small_error": 2**-30,
        "cancel": 2**-8,
    },
}
if _F8_E4M3 is not None:
    DTYPE_STANDARD[_F8_E4M3] = {
        "threshold": 2**-3,
        "small_value": 2**-4,
        "small_error": 2**-6,
        "cancel": 2**-1,
    }
if _F8_E5M2 is not None:
    DTYPE_STANDARD[_F8_E5M2] = {
        "threshold": 2**-2,
        "small_value": 2**-3,
        "small_error": 2**-5,
        "cancel": 2**0,
    }

STANDARD = "etude reduction standard v1 (relative error, thresholds by output dtype)"
MARE_MULTIPLIER = 10.0  # MARE < 10 T
MARE_RATIO_LIMIT = 5.0  # normal region, against the same-precision reference
MERE_RATIO_LIMIT = 1.5
COUNT_RATIO_LIMIT = 2.0  # small-value and cancellation error counts
RELATIVE_EPS = 1e-7
_RATIO_REL_TOL = 1e-12  # fp64 rounding of the statistics at the closed ratio limits


def _f64(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", dtype=torch.float64)


def _cpu(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu()


def _stats(values: torch.Tensor, mask: torch.Tensor) -> tuple[int, float, float]:
    """(count, mean, max) of `values` over `mask`; zeros when the mask is empty."""
    sel = values[mask]
    if sel.numel() == 0:
        return 0, 0.0, 0.0
    return sel.numel(), float(sel.mean()), float(sel.max())


def _error_ratio(candidate: float, native: float, floor: float) -> float | None:
    """candidate / max(native, floor); None when it cannot be formed."""
    if not (math.isfinite(candidate) and math.isfinite(native)):
        return None
    if candidate == 0 and native == 0:
        return 1.0
    denominator = max(native, floor)
    if denominator <= 0:
        return None
    ratio = candidate / denominator
    return ratio if math.isfinite(ratio) else None


def _within(ratio: float | None, limit: float) -> bool:
    return ratio is not None and (
        ratio <= limit or math.isclose(ratio, limit, rel_tol=_RATIO_REL_TOL, abs_tol=0.0)
    )


def _count_passed(impl_errors: int, native_errors: int) -> bool:
    return impl_errors / max(native_errors, 1) <= COUNT_RATIO_LIMIT


def _fail(o: dict[str, Any], reason: str, verdict: str = "fail") -> dict[str, Any]:
    return o | {"verdict": verdict, "reason": reason}


def _kth(x: torch.Tensor, q: float) -> float:
    """The q-quantile of a 1-D tensor by rank (torch.quantile refuses above 2^24 elements)."""
    if x.numel() == 0:
        return 0.0
    k = min(x.numel(), max(1, math.ceil(q * x.numel())))
    return float(x.kthvalue(k).values)


def _rel_l2(diff: torch.Tensor, ref: torch.Tensor) -> float:
    """||diff|| / ||ref||; against an all-zero reference, 0 when the difference is zero too
    and infinite otherwise. Both scaled by their largest magnitude first: a golden far
    beyond the output dtype (1e300) would overflow the squares even in fp64."""
    top = max(
        float(ref.abs().max()) if ref.numel() else 0.0,
        float(diff.abs().max()) if diff.numel() else 0.0,
    )
    if top == 0:
        return 0.0
    norm = float((ref / top).norm())
    if norm:
        return float((diff / top).norm()) / norm
    return math.inf


def numerics(
    a: torch.Tensor,
    g: torch.Tensor,
    exact: torch.Tensor,
    valid: torch.Tensor,
    small: float,
    small_error: float,
    cancel: float,
) -> dict[str, Any]:
    """Error statistics that read the same on every card, recorded with every output and
    judging nothing: the verdict stays the standard's.

    - Against the golden rounded to the output dtype (`g`, what the verdict compares with):
      relative L2 error, and the absolute error's median, 99th percentile and maximum.
    - Against the unrounded fp64 golden (`exact`): relative L2 error, which includes what
      the output dtype itself loses; the difference to the rounded one is the
      implementation's own loss.
    - Regions fixed by the golden alone: the step-3 regions also look at the output, so
      two cards' error counts can have different denominators. Here the near-zero region is
      |golden| < the small-value boundary on every card; errors are positions off by more
      than the small-value error there. Values beyond the cancellation boundary whose sign
      differs from the golden's are counted (and, by the caller, the positions the output
      made infinite where the golden is finite: a NaN there fails step 1 outright).
    """
    d = (a - g)[valid]
    gv = g[valid]
    # the unrounded golden is infinite where the rounded one was saturated to the dtype's
    # largest finite value: those positions have no finite error against it
    exact_ok = valid & torch.isfinite(exact)
    de = (a - exact)[exact_ok]
    ad = d.abs().flatten()
    near = gv.abs() < small
    signed = gv.abs() >= cancel
    return {
        "rel_l2": _rel_l2(d, gv),
        "rel_l2_exact": _rel_l2(de, exact[exact_ok]),
        "abs_err_p50": _kth(ad, 0.5),
        "abs_err_p99": _kth(ad, 0.99),
        "abs_err_max": float(ad.max()) if ad.numel() else 0.0,
        "near_zero_total": int(near.sum()),
        "near_zero_errors": int((near & (d.abs() > small_error)).sum()),
        "sign_flips": int((signed & (torch.sign(a[valid]) != torch.sign(gv))).sum()),
    }


def compare_tensor(
    impl: torch.Tensor,
    same: torch.Tensor | None,
    golden: torch.Tensor,
    *,
    threshold: float | None = None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One output against the golden and the same-precision reference (module docstring).
    `threshold` replaces the dtype's T for an operator that declares its own. With
    `baseline` (this output's entry in an operator's baseline ruler) and no `same`, the
    three-way rules of step 3 compare with the baseline's own statistics instead."""
    dtype = impl.dtype
    std = DTYPE_STANDARD[dtype]
    t_default = std["threshold"]
    T = t_default if threshold is None else float(threshold)
    mare_limit = MARE_MULTIPLIER * T
    S, E, C = std["small_value"], std["small_error"], std["cancel"]
    max_finite = float(torch.finfo(dtype).max)
    o: dict[str, Any] = {
        "shape": list(impl.shape),
        "dtype": str(dtype).replace("torch.", ""),
        "threshold": T,
        "mare_threshold": mare_limit,
        "total": impl.numel(),
    }

    a = _f64(impl)
    g = _cpu(golden).to(dtype).to(torch.float64)  # the ideal value the output dtype holds

    # 1. non-finite values
    if not torch.equal(torch.isnan(a), torch.isnan(g)):
        n = int((torch.isnan(a) != torch.isnan(g)).sum())
        return _fail(
            o | {"ratio": math.inf, "nan_mismatch": n}, f"NaN positions differ at {n} elements"
        )
    inf_a, inf_g = torch.isinf(a), torch.isinf(g)
    both_inf = inf_a & inf_g
    if both_inf.any() and not torch.equal(torch.sign(a[both_inf]), torch.sign(g[both_inf])):
        return _fail(o | {"ratio": math.inf}, "Inf signs differ")
    one_sided = int((inf_a != inf_g).sum())
    made_inf = int((inf_a & ~inf_g).sum())  # before the saturation below hides it
    if one_sided:  # saturation at the edge of the dtype: compare as its largest finite value
        a = torch.where(inf_a & ~inf_g, torch.sign(a) * max_finite, a)
        g = torch.where(inf_g & ~inf_a, torch.sign(g) * max_finite, g)
    o["inf_saturated"] = one_sided
    del inf_a, inf_g

    diff = (a - g).abs()
    g_abs = g.abs()
    rel = diff / (g_abs + RELATIVE_EPS)
    valid = torch.isfinite(rel) & ~both_inf
    del both_inf
    n_valid, mere, mare = _stats(rel, valid)
    o |= {
        "valid": n_valid,
        "mere": mere,
        "mare": mare,
        "max_abs_err": float(diff[valid].max()) if n_valid else 0.0,
        # how far from passing outright: below 1 passes without the three-way rules
        "ratio": max(mere / T, mare / mare_limit) if T > 0 else (0.0 if mare == 0 else math.inf),
    }

    o["numerics"] = numerics(a, g, _f64(golden), valid, S, E, C) | {"made_non_finite": made_inf}

    # The three regions of step 3 and this output's own statistics in them, recorded whatever
    # the verdict: a baseline ruler is built from them (maestro_etude.baseline).
    # A small-value region of |golden| < S alone would let up to two such positions hold
    # anything, 1e30 or Inf included, so the output must also stay below the cancellation
    # boundary; a larger one is judged as a normal value.
    a_abs = a.abs()
    small = (g_abs < S) & (a_abs < C) & valid
    cancel = (a_abs < C) & (g_abs < C) & (g_abs >= S) & valid
    del a_abs
    normal = ~small & ~cancel & valid
    small_impl = int((small & (diff > E)).sum())
    cancel_impl = int((cancel & (rel > mare_limit)).sum())
    n_own, own_mere, own_mare = _stats(rel, normal)
    o["own"] = {
        "small_value_total": int(small.sum()),
        "small_value_errors": small_impl,
        "cancellation_total": int(cancel.sum()),
        "cancellation_errors": cancel_impl,
        "normal_total": n_own,
        "normal_mere": own_mere,
        "normal_mare": own_mare,
    }
    if n_valid == 0:  # every position is a matching NaN or Inf
        return o | {"verdict": "pass", "basis": "non_finite_match"}

    # 2. overall
    if mere < T and mare < mare_limit:
        return o | {"verdict": "pass", "basis": "overall"}

    # 3. three regions, each against the same-precision reference or the baseline ruler
    if same is None and baseline is None:
        return _fail(
            o | {"basis": "three_way"},
            "no same-precision reference to judge the three regions against",
            verdict="error",
        )
    if same is not None:
        s = _f64(same)
        s_finite, s_inf = torch.isfinite(s), torch.isinf(s)
        s_diff = (s - g).abs()
        s_rel = s_diff / (g_abs + RELATIVE_EPS)
        small_same = int((small & (s_diff > E)).sum())
        cancel_same = int((cancel & (s_rel > mare_limit)).sum())
        del s_diff
        judged = normal & s_finite  # where the reference is NaN or Inf: below
        n_norm, n_mere, n_mare = _stats(rel, judged)
        ref_name = "the same-precision reference"
    else:  # the baseline's own statistics, from its own regions (maestro_etude.baseline)
        small_same = int(baseline["small_value_errors"])
        cancel_same = int(baseline["cancellation_errors"])
        n_norm, n_mere, n_mare = n_own, own_mere, own_mare
        ref_name = "the baseline"

    small_ok = _count_passed(small_impl, small_same) if small.any() else True
    o["small_value"] = {
        "total": int(small.sum()),
        "errors": small_impl,
        "errors_same_precision": small_same,
        "passed": small_ok,
    }
    cancel_ok = _count_passed(cancel_impl, cancel_same) if cancel.any() else True
    o["cancellation"] = {
        "total": int(cancel.sum()),
        "errors": cancel_impl,
        "errors_same_precision": cancel_same,
        "passed": cancel_ok,
    }
    del small, cancel, valid, diff

    floor = S * min(1.0, T / t_default)  # a stricter T lowers the ratio's denominator floor
    nrm: dict[str, Any] = {"total": n_norm, "mere": n_mere, "mare": n_mare, "passed": True}
    verdict, reason = "pass", None
    if n_norm and not (n_mere < T and n_mare < mare_limit):
        if same is not None:
            _, s_mere, s_mare = _stats(s_rel, judged)
        else:
            s_mere, s_mare = float(baseline["normal_mere"]), float(baseline["normal_mare"])
        nrm |= {"mere_same_precision": s_mere, "mare_same_precision": s_mare}
        if not (math.isfinite(s_mere) and math.isfinite(s_mare)):
            nrm["passed"] = False
            verdict = "error"
            reason = (
                f"{ref_name} is not usable: its MARE / MERE are not finite "
                f"(MARE={s_mare}, MERE={s_mere})"
            )
        else:
            mare_ratio = _error_ratio(n_mare, s_mare, floor)
            mere_ratio = _error_ratio(n_mere, s_mere, floor)
            nrm |= {"mare_ratio": mare_ratio, "mere_ratio": mere_ratio}
            nrm["passed"] = _within(mare_ratio, MARE_RATIO_LIMIT) and _within(
                mere_ratio, MERE_RATIO_LIMIT
            )
            if not nrm["passed"]:
                reason = (
                    f"normal region: MARE ratio {mare_ratio} (limit {MARE_RATIO_LIMIT}), "
                    f"MERE ratio {mere_ratio} (limit {MERE_RATIO_LIMIT}) against {ref_name}"
                )
    if same is not None and nrm["passed"]:
        # where the reference is NaN: the implementation against the golden alone
        at_nan = normal & ~(s_finite | s_inf)
        n_nan, nan_mere, nan_mare = _stats(rel, at_nan)
        if n_nan:
            nrm |= {
                "reference_nan": n_nan,
                "reference_nan_mere": nan_mere,
                "reference_nan_mare": nan_mare,
            }
            nrm["passed"] = nan_mere < T and nan_mare < mare_limit
            if not nrm["passed"]:
                reason = (
                    f"normal region where the same-precision reference is NaN: MARE {nan_mare:.6g} "
                    f"(needs < {mare_limit:.6g}), MERE {nan_mere:.6g} (needs < {T:.6g})"
                )
    if same is not None and nrm["passed"]:
        # where the reference is Inf: point by point, the reference saturated
        at_inf = normal & s_inf
        if at_inf.any():
            ref = ((torch.sign(s[at_inf]) * max_finite - g[at_inf]).abs()) / (
                g_abs[at_inf] + RELATIVE_EPS
            )
            ratios = rel[at_inf] / ref.clamp_min(max(floor, torch.finfo(torch.float64).tiny))
            bad = ~(torch.isfinite(ratios) & (ratios <= MARE_RATIO_LIMIT))
            nrm |= {"reference_inf": int(at_inf.sum()), "reference_inf_failed": int(bad.sum())}
            if bad.any():
                nrm["passed"] = False
                reason = (
                    f"normal region where the same-precision reference is Inf: {int(bad.sum())} "
                    f"points exceed {MARE_RATIO_LIMIT} times its error"
                )
    o["normal"] = nrm

    if verdict != "error":
        failed = [
            n
            for n, ok in (
                ("normal", nrm["passed"]),
                ("small_value", small_ok),
                ("cancellation", cancel_ok),
            )
            if not ok
        ]
        verdict = "fail" if failed else "pass"
        if failed and reason is None:
            c = o[failed[0]]
            reason = (
                f"{failed[0]} region: {c['errors']} errors against "
                f"{c['errors_same_precision']} of {ref_name} "
                f"(limit {COUNT_RATIO_LIMIT} times, at least 1)"
            )
    o |= {"verdict": verdict, "basis": "three_way"}
    return o | ({"reason": reason} if reason else {})


def declared_threshold(meta: dict[str, Any]) -> float | None:
    """The operator's own threshold (`[precision] threshold` in operator.toml), or None for
    its output dtype's. It must be a positive number."""
    cfg = meta.get("precision") or {}
    if "threshold" not in cfg:
        return None
    t = cfg["threshold"]
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not (0 < t < math.inf):
        raise EtudeError(
            f"operator.toml [precision] threshold must be a positive number, got {t!r}"
        )
    return float(t)


def _mismatch(reason: str) -> dict[str, Any]:
    return {"verdict": "fail", "ratio": math.inf, "reason": reason}


def compare_reduction(
    impl_out: Any,
    same_out: Any,
    golden_out: Any,
    *,
    threshold: float | None = None,
    names: list[str] = (),
    baseline: list[dict[str, Any]] | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Every output by `compare_tensor`; the case passes when all do. An unusable
    same-precision reference on any output makes the case an error, not a failure.

    `same_out` is None for an operator judged against its baseline ruler: `baseline` is then
    the ruler's entry for this case (one per output), whose recorded shape and dtype stand in
    for the reference's. With neither, only steps 1 and 2 can be judged (compare_tensor)."""
    a, g = flatten(impl_out), flatten(golden_out)
    s = flatten(same_out) if same_out is not None else [None] * len(a)
    ref_n = len(baseline) if same_out is None and baseline is not None else len(s)
    if not (len(a) == ref_n == len(g)):
        return _mismatch(f"output count differs: impl {len(a)}, reference {ref_n}")
    if not a:  # nothing compared is not a pass: an operator that only writes its inputs
        return {"verdict": "error", "reason": "no tensor output to compare"}
    outputs = []
    for i, (ta, ts, tg) in enumerate(zip(a, s, g)):
        name = names[i] if i < len(names) else f"out{i}"
        b = baseline[i] if same_out is None and baseline is not None else None
        want_shape = tuple(ts.shape) if ts is not None else tuple(b["shape"]) if b else None
        want_dtype = str(ts.dtype) if ts is not None else f"torch.{b['dtype']}" if b else None
        if want_shape is not None and tuple(ta.shape) != want_shape:
            return _mismatch(f"{name}: shape {tuple(ta.shape)} != {want_shape}")
        if want_dtype is not None and str(ta.dtype) != want_dtype:
            return _mismatch(f"{name}: dtype {ta.dtype} != {want_dtype}")
        if tg.shape != ta.shape:
            return _mismatch(f"{name}: golden shape {tuple(tg.shape)} != {tuple(ta.shape)}")
        if ta.dtype not in DTYPE_STANDARD:
            return _mismatch(f"{name}: no precision standard for dtype {ta.dtype}")
        if b is not None:
            t_now = DTYPE_STANDARD[ta.dtype]["threshold"] if threshold is None else threshold
            if b["threshold"] != t_now:
                return {
                    "verdict": "error",
                    "reason": f"{name}: the baseline was recorded with threshold "
                    f"{b['threshold']}, this run uses {t_now}; record it again",
                }
        outputs.append({"name": name} | compare_tensor(ta, ts, tg, threshold=threshold, baseline=b))
    verdicts = {o["verdict"] for o in outputs}
    verdict = next((v for v in ("error", "fail") if v in verdicts), "pass")
    worst = next((o for o in outputs if o["verdict"] == verdict), None)
    res: dict[str, Any] = {
        "verdict": verdict,
        "ratio": max((o["ratio"] for o in outputs), default=0.0),
        "outputs": outputs,
    }
    if verdict != "pass" and worst and worst.get("reason"):
        res["reason"] = f"{worst['name']}: {worst['reason']}"
    return res


COMPARATORS: dict[str, Callable[..., dict[str, Any]]] = {"reduction": compare_reduction}


# ---------------------------------------------------------------- golden & structural checks


def golden_dtype(dtype: torch.dtype) -> torch.dtype:
    """The golden's dtype: fp64 for every floating input, whatever its width; other inputs
    keep theirs."""
    return torch.float64 if dtype.is_floating_point else dtype


def own_copy(inputs: dict[str, Any], device: torch.device | str) -> dict[str, Any]:
    """A private copy of the inputs on `device`. Every run gets its own: an operator that
    writes its inputs in place (`io.mutates`) must not change what the next run sees."""
    return {
        k: (v.to(device, copy=True) if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }


def observed(
    ret: Any,
    inputs: dict[str, Any],
    mutates: Sequence[str],
    pools: dict[str, str] | None = None,
) -> list[torch.Tensor]:
    """What one run leaves to be judged: the tensors it returns, then the inputs it writes in
    place (`io.mutates`) as the call left them. A KDA decode step's output is right even when
    the state it writes back is wrong; only the next step would show it, and no case runs a
    next step. So a written input is an output like any other, judged by the same standard
    at its own dtype.

    Of a pool (`io.pools`) only the slots the call names are judged here, in the order its
    index input names them: one row per request, like a returned tensor. The slots it does
    not name are held to bitwise equality instead (`unwritten_slots_changed`)."""
    pools = pools or {}
    out = flatten(ret)
    for k in mutates:
        t = inputs[k]
        if k in pools:
            t = t.index_select(0, inputs[pools[k]].to(device=t.device, dtype=torch.long))
        out.append(t)
    return out


def unwritten_slots_changed(
    op: Operator, before: dict[str, Any], after: dict[str, Any]
) -> list[str]:
    """The pools (`io.pools`) a run changed outside the slots its index input names, each as
    "<pool>: <n> slots": those slots belong to other requests (or are the null slot a
    serving engine skips), so a kernel must leave them as they were, bit for bit.
    `before` holds the inputs as generated, `after` the copy the run was given."""
    changed = []
    for k, idx_name in op.pools.items():
        a, b = _cpu(after[k]), _cpu(before[k])
        keep = torch.ones(b.shape[0], dtype=torch.bool)
        named = _cpu(before[idx_name]).to(torch.long).reshape(-1)
        keep[named[named >= 0]] = False  # below zero names no slot, and -1 is not the last
        a, b = a[keep], b[keep]
        same = (a == b) | (torch.isnan(a) & torch.isnan(b)) if a.is_floating_point() else a == b
        bad = int((~same.reshape(same.shape[0], -1).all(dim=1)).sum()) if same.numel() else 0
        if bad:
            changed.append(f"{k}: {bad} slots")
    return changed


def inputs_written(
    op: Operator, before: dict[str, Any], after: dict[str, Any], *, skip: Sequence[str] = ()
) -> list[str]:
    """The inputs a run changed that the operator does not declare it writes (`io.mutates`),
    other than `skip`. Only declared inputs are restored between timed calls, so an
    implementation that writes another (vLLM's convolution update writes its output over its
    input by default) hands every timed call the previous call's result; and it is not the
    operator the definition describes. Bitwise, NaN-aware."""
    changed = []
    for k, b in before.items():
        if k in op.mutates or k in skip or not isinstance(b, torch.Tensor):
            continue
        a, b = _cpu(after[k]), _cpu(b)
        same = (a == b) | (torch.isnan(a) & torch.isnan(b)) if a.is_floating_point() else a == b
        if not bool(same.all()):
            changed.append(k)
    return changed


def output_names(op: Operator) -> list[str]:
    """The names `observed` reports under: io.outputs, then io.mutates."""
    return [*op.outputs, *op.mutates]


def _cloned(inputs: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}


def to_golden(inputs: dict[str, Any], *, device: torch.device | str) -> dict[str, Any]:
    """A private copy of the inputs on `device`, floating ones promoted to golden precision."""
    return {
        k: (
            v.to(device=device, dtype=golden_dtype(v.dtype), copy=True)
            if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in inputs.items()
    }


def _ulp(v: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The spacing of `dtype` at each |v| (fp64): one unit in the last place there, the
    subnormal spacing below the smallest normal."""
    fi = torch.finfo(dtype)
    _, exp = torch.frexp(v.abs().clamp_min(fi.tiny))
    return torch.ldexp(torch.full_like(v, fi.eps), exp - 1)


def check_token_independence(
    fn: Callable[[dict[str, torch.Tensor]], Any],
    inputs: dict[str, torch.Tensor],
    *,
    batch_keys: Sequence[str],
    judge: Callable[[list[torch.Tensor]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Permute the rows (dim 0) of the token inputs (`io.tokens`), run again, and put the
    output rows back.

    Catches kernels whose rows read each other's data (wrong strides, out-of-bounds tiles).
    Rows that come back bitwise equal pass. Rows that differ are judged by `judge`: the same
    precision standard, against the same golden and reference, as the unpermuted run. The
    rule is the same for every operator: there is no per-operator
    tolerance. Without `judge` the rows must be bitwise equal. The largest difference,
    absolute and in units in the last place of the output dtype, is recorded either way.
    Both calls get their own copy of the inputs, so an in-place operator sees the same
    values in each."""
    keys = [
        k
        for k in batch_keys
        if k in inputs and isinstance(inputs[k], torch.Tensor) and inputs[k].dim() >= 1
    ]
    if not keys:
        return {"checked": False, "reason": f"no token input among {list(batch_keys)}"}
    n = inputs[keys[0]].shape[0]
    if n < 4 or any(inputs[k].shape[0] != n for k in keys):
        return {"checked": False, "reason": f"batch size {n} too small or mismatched"}
    g = torch.Generator(device="cpu").manual_seed(20261209)
    perm = torch.randperm(n, generator=g)
    inv = torch.argsort(perm)
    with torch.no_grad():
        base = flatten(fn(_cloned(inputs)))
        perm_inp = {
            k: (v.index_select(0, perm.to(v.device)) if k in keys else v)
            for k, v in _cloned(inputs).items()
        }
        got = flatten(fn(perm_inp))
    put_back: list[torch.Tensor] = []
    max_diff, max_ulps, bitwise = 0.0, 0.0, True
    for b, p in zip(base, got):
        if b.shape != p.shape or b.shape[0] != n:
            return {
                "checked": True,
                "passed": False,
                "bitwise": False,
                "reason": "output shape changed under row permutation",
            }
        pb = p.index_select(0, inv.to(p.device))
        put_back.append(pb)
        b64, p64 = _f64(b), _f64(pb)
        diff = (p64 - b64).abs()
        same = (p64 == b64) | (torch.isnan(p64) & torch.isnan(b64))
        diff = torch.where(same, torch.zeros_like(diff), diff)  # Inf == Inf, NaN where both are
        if diff.numel() == 0:
            continue
        bitwise &= bool(same.all())
        max_diff = max(max_diff, float(diff.max()))
        if b.is_floating_point():
            ulp = _ulp(torch.maximum(b64.abs(), p64.abs()).nan_to_num(), b.dtype)
            max_ulps = max(max_ulps, float((diff / ulp).max()))
    out = {"checked": True, "bitwise": bitwise, "max_diff": max_diff, "max_ulps": max_ulps}
    if bitwise:
        return out | {"passed": True}
    if judge is None:
        return out | {"passed": False}
    res = judge(put_back)
    return out | {
        "passed": res.get("verdict") == "pass",
        "judged": {"verdict": res.get("verdict"), "reason": res.get("reason")},
    }


# ---------------------------------------------------------------- etude compare


def check_case(
    session: Session,
    op: Operator,
    impl: Impl,
    case: dict[str, Any],
    dist: str,
    seed: int,
    *,
    compare: Callable[..., dict[str, Any]],
    threshold: float | None = None,
    independence: bool = False,
    baseline: list[dict[str, Any]] | None = None,
    no_baseline: str | None = None,
) -> dict[str, Any]:
    """Compare the implementation with the golden and same-precision references on one
    (case, distribution). With `independence`, a passing case also gets the
    row-permutation check (check_token_independence), and fails if rows influence each other
    beyond what the precision standard allows.

    For an operator judged against its baseline ruler (`same_precision = "baseline"`), the
    CPU same-precision reference is not run: `baseline` is the ruler's entry for this case,
    or None with `no_baseline` saying why there is none. Without one the case is an error,
    even one that passes the first two steps (nothing checks its dtype and shape), but its
    record still carries the output's own statistics: the baseline card's run is what a
    ruler is built from."""
    from maestro_etude.integrity import run_isolated_setup

    be, dev = session.backend, session.device
    inp_cpu = op.make_inputs(case, dist, seed, "cpu")

    # Every run below gets its own copy of the inputs: an operator that writes its inputs in
    # place would otherwise hand the next run what the previous one left. vLLM's kernel tests
    # meet the same problem (tests/kernels/core/test_layernorm.py); ordering the runs, as some
    # of them do, is not enough here, where the reference may write in place too.
    # Both references run on the CPU: the card's own math libraries are in neither, and every
    # card is held to the same two tensors.
    # What is judged is what each run returns and the inputs it wrote in place (`observed`).
    def ran(fn: Callable[..., Any], d: dict[str, Any]) -> list[torch.Tensor]:
        return observed(fn(**d), d, op.mutates, op.pools)

    with torch.no_grad():
        golden = ran(op.reference.Model(**case["init"]), to_golden(inp_cpu, device="cpu"))
        cpu_ref = op.same_precision != "baseline"
        same = (
            ran(op.same_reference()(**case["init"]), own_copy(inp_cpu, "cpu")) if cpu_ref else None
        )
        inp = own_copy(inp_cpu, dev)
        model = impl.build(case["init"]).to(dev)
        if impl.setup is not None:
            run_isolated_setup(be, dev, impl.setup, model, inp, weights=op.weights)

        def judge(out: Any) -> dict[str, Any]:
            return compare(
                out, same, golden, threshold=threshold, names=output_names(op), baseline=baseline
            )

        res = judge(ran(model, inp))

        def fails(flag: str, reason: str) -> None:
            """A check beyond the statistics failed: its reason joins any already there."""
            nonlocal res
            failed = res.get("verdict") == "fail" and res.get("reason")
            res |= {"verdict": "fail", "reason": f"{res['reason']}; {reason}" if failed else reason}
            res.setdefault("flags", []).append(flag)

        # A pool's other slots must come back untouched, whatever the statistics say.
        if changed := unwritten_slots_changed(op, inp_cpu, inp):
            fails(
                "unwritten_slots_changed",
                "wrote slots its index does not name: " + "; ".join(changed),
            )
        # etude_setup may rewrite the weights in place (a repack); nothing else may change
        skip = op.weights if impl.setup is not None else ()
        if written := inputs_written(op, inp_cpu, inp, skip=skip):
            fails(
                "undeclared_input_written",
                "wrote inputs the operator does not declare in io.mutates: " + ", ".join(written),
            )
        # No ruler entry: nothing to check the output's dtype and shape against, so even a
        # case that passes outright gets no verdict (a wrong, wider dtype passes more easily).
        # A failure stands: it failed against the golden alone.
        if not cpu_ref and baseline is None and res.get("verdict") != "fail":
            res |= {"verdict": "error", "reason": f"no baseline to judge against: {no_baseline}"}
        if independence and res.get("verdict") == "pass":
            indep = check_token_independence(
                lambda d: ran(model, d), own_copy(inp_cpu, dev), batch_keys=op.tokens, judge=judge
            )
            if indep.get("checked"):
                res["token_independence"] = indep
                if not indep.get("passed"):
                    res["verdict"] = "fail"
                    res.setdefault("flags", []).append("token_independence_failed")
                    res["reason"] = _independence_reason(indep, op.tokens)
        golden = same = None  # the references can be large: free them before the next case
    return res


def _independence_reason(indep: dict[str, Any], tokens: Sequence[str]) -> str:
    """Why a case whose error statistics passed fails the row-permutation check."""
    if "max_diff" not in indep:
        return f"token independence: {indep.get('reason', 'failed')}"
    judged = indep.get("judged") or {}
    return (
        f"token independence: with the rows of {', '.join(tokens)} permuted, the output (rows "
        f"put back) differs by up to {indep['max_diff']:.6g} "
        f"({indep.get('max_ulps', float('nan')):.3g} ulp) and fails the precision standard: "
        f"{judged.get('verdict')}, {judged.get('reason')}"
    )


def run(
    session: Session,
    op: Operator,
    impl: Impl,
    cases: Sequence[dict[str, Any]],
    dists: Sequence[str],
    *,
    plan: dict[str, Any] | None = None,
) -> None:
    """`etude compare`: one precision record per (case, distribution), queued on the session.
    `plan` (results.plan_of) is what the whole command set out to judge of this operator,
    when the cases here are one card's share of it; without it, these cases are the plan.

    The golden (fp64) and the same-precision reference both run on the CPU; an operator
    that declares `[precision] same_precision = "baseline"` is judged in step 3 against its
    baseline ruler instead of the latter (maestro_etude.baseline). The row-independence
    check runs once, on the first passing basic case, permuting the inputs `io.tokens`
    names. An operator may declare its own threshold (`[precision] threshold` in
    operator.toml, with `threshold_reason`); otherwise its output dtype's applies.
    """
    from maestro_etude import baseline as bl
    from maestro_etude.operators import SAME_PRECISION, case_seed

    be = session.backend
    cls = op.meta["precision_class"]
    compare = COMPARATORS.get(cls)
    if compare is None:
        raise EtudeError(f"precision class {cls!r} has no comparator in this version")
    if op.token_independent and not op.tokens:
        raise EtudeError(
            f"{op.id}: operator.toml sets token_independent but io.tokens names no input to "
            "permute (etude check reports this too)"
        )
    threshold = declared_threshold(op.meta)
    if op.same_precision not in SAME_PRECISION:
        raise EtudeError(
            f"{op.id}: operator.toml [precision] same_precision is {op.same_precision!r}, "
            f"one of {SAME_PRECISION} expected"
        )
    ruler, no_ruler = None, None
    if op.same_precision == "baseline":
        ruler = bl.load(op)
        probs = (
            bl.header_problems(ruler, op) if ruler else [f"operators/{op.id}/{bl.FILE} is missing"]
        )
        if probs:
            ruler, no_ruler = None, probs[0]
    from maestro_etude.results import plan_of

    common = {
        "operator": op.describe(),
        "shape_set": op.shapes.describe(),
        "impl": impl.describe(),
        "plan": plan or plan_of((c["id"] for c in cases), dists),
    }
    if op.same_precision == "baseline":
        against = (
            "three regions against the baseline ruler ({impl} on {device})".format(
                **bl.describe(ruler)
            )
            if ruler
            else f"three regions against the baseline ruler, which is unusable: {no_ruler}"
        )
    elif op.same_precision == "bench":
        against = "same-precision reference on cpu, rounded where the chain may round (Bench)"
    else:
        against = "same-precision reference on cpu"
    print(
        f"compare {op.id} ({cls}) on {session.info['name']}: {len(cases)} cases x {len(dists)} dists, "
        f"golden=fp64 on cpu, {against}"
        + (f", threshold={threshold}" if threshold is not None else ""),
        flush=True,
    )
    independence_done = False
    for case in cases:
        for dist in dists:
            t0 = session.mark()
            seed = None
            try:
                if impl.state == "unsupported":
                    res = {"verdict": "no_data", "reason": "implementation declares unsupported"}
                else:
                    want_indep = op.token_independent and not independence_done and dist == "basic"
                    s = case_seed(op.id, case["id"], dist)
                    entry, why = (
                        bl.lookup(ruler, case, dist, s) if ruler else (None, no_ruler or "")
                    )
                    res = check_case(
                        session,
                        op,
                        impl,
                        case,
                        dist,
                        s,
                        compare=compare,
                        threshold=threshold,
                        independence=want_indep,
                        baseline=entry,
                        no_baseline=f"{why} (record it with etude baseline on the baseline card)",
                    )
                    independence_done |= "token_independence" in res
                    seed = s
            except be.oom_errors:
                res = {"verdict": "error", "reason": "out of memory"}
            except Exception as e:  # noqa: BLE001 - one broken case must not end the run
                res = {"verdict": "error", "reason": repr(e)}
            be.empty_cache()
            session.add(
                "precision",
                common
                | {
                    "case": case,
                    "distribution": dist,
                    "seed": seed,
                    "precision_class": cls,
                    "standard": STANDARD,
                    "threshold_override": threshold,
                    "golden_device": "cpu",
                    "golden_dtype": "float64",
                    "same_precision_device": "baseline"
                    if op.same_precision == "baseline"
                    else "cpu",
                    "same_precision": op.same_precision,
                    **({"baseline": bl.describe(ruler)} if ruler else {}),
                    "result": res,
                },
                window=(t0, session.mark()),
            )
            print(
                f"  {case['id']:<28} {dist:<9} {res['verdict']:<6} "
                f"ratio={res.get('ratio', float('nan')):.3g}",
                flush=True,
            )
