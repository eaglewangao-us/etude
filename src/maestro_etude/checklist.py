"""`etude check <operator>`: the operator acceptance checklist.

Runs the automatic items; lists the manual ones and the one that needs a device, so the
output is the whole checklist and nothing is assumed to have been done.
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
from typing import Any

import torch

from maestro_etude import EtudeError, baseline, naming
from maestro_etude.operators import (
    COST_SHARING,
    DISTRIBUTIONS,
    PRECISION_CLASSES,
    REQUIRED_FILES,
    RESOURCES,
    SAME_PRECISION,
    calls_per_step,
    case_seed,
    load_deployments,
    load_operator,
    numel,
    select_precision_cases,
    source_problems,
)
from maestro_etude.tensors import nbytes

ALLOWED_IMPORTS = {"torch", "math", "__future__", "typing"}
SHAPE_FIELDS = (
    "id",
    "stage",
    "dims",
    "init",
    "W_flops",
    "Q_read_bytes",
    "Q_write_bytes",
)
MANUAL_ITEMS = (
    "semantics cite upstream behaviour only, no upstream code",
    "no vendor-deployment-specific content in the public shape set",
    "migration source verified (written independently)",
)


ACCUMULATE = {"fp32": torch.float32, "fp64": torch.float64}


def _reference_selection(op: Any, case: dict[str, Any]) -> tuple[str, bool, str]:
    """A selection must not depend on the width it was ranked in. The reference's own choice
    at the working precision is compared with its fp64 golden's on every distribution, by
    the same comparator an implementation faces: ranking the same values in two widths can
    only change which of several equal values a tie-break reaches for, and the comparator
    passes that. Anything it does not pass is a reference whose choice moved with the width
    -- a tie-break that compares against a tolerance, say -- which would make the golden a
    moving target for every implementation judged against it."""
    from maestro_etude import precision

    item = "reference selects the same values at the working precision as in fp64"
    model = op.reference.Model(**case["init"])
    overlaps = []
    for dist in getattr(op.inputs, "DISTRIBUTIONS", ()):
        inp = op.make_inputs(case, dist, 1234, "cpu")

        def ran(d: dict[str, Any]) -> list[torch.Tensor]:
            return precision.observed(model(**d), d, op.mutates, op.pools)

        with torch.no_grad():
            same = ran(precision.own_copy(inp, "cpu"))
            golden = ran(precision.to_golden(inp, device="cpu"))
        res = precision.compare_index(
            same,
            None,
            golden,
            names=precision.output_names(op),
            inputs=inp,
            index_over=op.index_over,
        )
        if res.get("verdict") != "pass":
            return item, False, f"{dist}: {res.get('reason') or res.get('verdict')}"
        overlaps += [f"{dist} {o.get('overlap', 0.0):.4f}" for o in res.get("outputs", [])]
    # The overlaps say how much of the agreement was the tie-break's doing rather than the
    # selection's: a distribution built to tie shows below 1 here and still passes.
    return item, True, "positions shared with the golden: " + ", ".join(overlaps)


def _reference_precision(op: Any, case: dict[str, Any]) -> tuple[str, bool, str]:
    """The reference as a yardstick: run at the working precision it must
    accumulate in the precision operator.toml declares, never in the working precision
    itself (that would widen what the same-precision reference tolerates), and it must meet
    the standard's thresholds against its own fp64 golden: overall, or, where outputs near
    zero send the standard to its three regions (a GEMM's sums cancel), in the normal region.
    There the standard's fallback compares with the same-precision reference, and in the
    small-value and cancellation regions it only counts against it: the reference set against
    itself passes those whatever it does.

    How much of the normal region the reference must carry depends on which reference the
    operator is judged by. Judged against a CPU reference (`same_precision = "cpu"` or
    `bench`, both of which run here), it is the yardstick: both its mean and its maximum
    relative error meet the thresholds there, or the item fails. Judged against a ruler
    (`baseline`), the baseline card is the yardstick and only the mean is required; the
    maximum is reported and left to the ruler, because an output where the sums cancel has
    no relative error any reference precision pins down.

    Only outputs narrower than the accumulation are held to the thresholds. An output in the
    accumulation precision itself (an fp32 GEMM output summed in fp32) carries the
    accumulation's own rounding, at the scale of the thresholds, where the sums cancel; no
    reference does better in that precision, and the standard then judges an implementation
    against it (its ratio fallback). The accumulation check above is what holds there."""
    from maestro_etude import precision

    item = "reference accumulates in the declared precision and meets the standard itself"
    name = (op.meta.get("precision") or {}).get("accumulate")
    acc = ACCUMULATE.get(name)
    if acc is None:
        return (
            item,
            False,
            f"operator.toml [precision] accumulate must be one of {sorted(ACCUMULATE)}",
        )
    try:  # the reference is held to the threshold the operator is judged by
        threshold = precision.declared_threshold(op.meta)
    except EtudeError as e:
        return item, False, str(e)
    model = op.reference.Model(**case["init"])
    leaned: list[str] = []  # distributions whose maximum the ruler is left to carry
    for dist in getattr(op.inputs, "DISTRIBUTIONS", ()):
        inp = op.make_inputs(case, dist, 1234, "cpu")
        # copy=True: an input already in the accumulation precision (KDA's fp32 state) would
        # otherwise be the caller's own tensor, and the run would write it for the next one
        widened = {
            k: (v.to(acc, copy=True) if v.is_floating_point() else v.clone())
            if isinstance(v, torch.Tensor)
            else v
            for k, v in inp.items()
        }

        def ran(d: dict[str, Any]) -> list[torch.Tensor]:
            return precision.observed(model(**d), d, op.mutates, op.pools)

        with torch.no_grad():
            same = ran(precision.own_copy(inp, "cpu"))
            wide = ran(widened)
            golden = ran(precision.to_golden(inp, device="cpu"))
        for s, w in zip(same, wide):
            w = w.to(s.dtype)
            # a NaN in the same place on both sides is the same result
            if s.is_floating_point() and not ((s == w) | (s.isnan() & w.isnan())).all():
                return item, False, f"{dist}: differs from accumulating in {name}"
        held = [
            i
            for i, s in enumerate(same)
            if s.is_floating_point() and torch.finfo(s.dtype).bits < torch.finfo(acc).bits
        ]
        if not held:
            continue
        res = precision.compare_reduction(
            [same[i] for i in held],
            [same[i] for i in held],
            [golden[i] for i in held],
            threshold=threshold,
            names=[names[i] for i in held]
            if len(names := precision.output_names(op)) == len(same)
            else (),
        )
        if res["verdict"] != "pass":
            return item, False, f"{dist}: the reference misses the thresholds against its golden"
        for o in res["outputs"]:
            nrm = o.get("normal") or {}
            if o.get("basis") != "three_way" or "mare_ratio" not in nrm:
                continue
            # The standard fell back to the ratio in the normal region: the reference's own
            # maximum relative error is over the threshold there. Which reference the
            # operator is judged by decides whether that disqualifies it.
            #
            # Judged against a CPU reference (`same_precision = "cpu"`, or `bench` where
            # reference.py's Bench stands in for it), that reference is the yardstick and
            # has to meet the thresholds itself. Judged against a ruler recorded on the
            # baseline card (`baseline`, with operator.toml saying why), the
            # yardstick is that card, and this item asks only that the reference be sound:
            # its mean relative error in the normal region at the threshold, the maximum
            # left to the ruler. An output where the sums cancel is not pinned to a relative
            # error by any reference precision -- fp64 and fp32 disagree there however
            # carefully both are computed -- so requiring it would bar such an operator
            # rather than improve its reference. The mean still catches a reference that is
            # merely wrong, which is what this item is for.
            if op.same_precision != "baseline" or not nrm.get("mere", math.inf) < o["threshold"]:
                return (
                    item,
                    False,
                    f"{dist}: the reference misses the thresholds against its golden",
                )
            leaned.append(
                f"{case['id']} {dist}: normal-region MERE {nrm['mere']:.1e} < "
                f"{o['threshold']:.1e}, MARE {nrm['mare']:.3g} left to the ruler"
            )
    detail = f"accumulates in {name}"
    return item, True, f"{detail}; {'; '.join(leaned)}" if leaned else detail


def firsts_of(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The smallest shape of each `init`: what the reference checks run on (the output dtype
    can depend on the init)."""
    firsts: dict[str, dict[str, Any]] = {}
    for c in sorted(cases, key=lambda c: numel(c["dims"])):
        firsts.setdefault(json.dumps(c["init"], sort_keys=True), c)
    return list(firsts.values())


def _bench_reference(op: Any, case: dict[str, Any]) -> tuple[str, bool, str]:
    """`same_precision = "bench"`: reference.py's `Bench` is the same-precision
    reference, rounding where a chain of kernels may hand its intermediates over in the
    working dtype. It may differ from `Model` only there, so at fp64, where rounding to the
    input dtype changes nothing, the two must agree bit for bit: the golden is the same
    whichever runs it. (`Model` keeps its own checks above: it accumulates as declared and
    meets the thresholds.)"""
    from maestro_etude import precision

    item = "the bench reference rounds only below fp64: identical to Model on the golden inputs"
    bench = getattr(op.reference, "Bench", None)
    if bench is None:
        return item, False, 'same_precision = "bench" but reference.py defines no Bench'
    for dist in getattr(op.inputs, "DISTRIBUTIONS", ()):
        inp = op.make_inputs(case, dist, 1234, "cpu")
        with torch.no_grad():
            runs = []
            for cls in (op.reference.Model, bench):
                d = precision.to_golden(inp, device="cpu")
                runs.append(precision.observed(cls(**case["init"])(**d), d, op.mutates, op.pools))
        for m, b in zip(*runs):
            if not ((m == b) | (m.isnan() & b.isnan())).all():
                return item, False, f"{dist}: Bench differs from Model at fp64"
    return item, True, "rounds only at the working precision"


def _pool_problems(op: Any, case: dict[str, Any]) -> list[str]:
    """`[io.pools]`: each pool names an integer index input; a token-independent operator
    permutes the index with its rows, never the pool; and the reference itself leaves the
    slots it does not name as they were.

    A pool the call writes (`io.mutates`) carries three more rules, because its slots are
    other requests' state: the index is one slot per row, it names each slot once, and it
    leaves at least one out, so the unwritten-slot check has something to hold. A read-only
    pool is a bank the call picks from -- an expert's weights, read by every row routed to
    it -- where sharing a slot is the ordinary case and naming them all is allowed. Either
    way an index below zero names no slot: engines pad an unused choice that way."""
    from maestro_etude import precision

    probs = []
    names = set(op.io.get("inputs", []))
    inp = op.make_inputs(case, "basic", 1234, "cpu")
    for pool, idx in op.pools.items():
        if pool not in names or idx not in names:
            probs.append(f"{pool} = {idx}: both must be io.inputs")
            continue
        i, t = inp.get(idx), inp.get(pool)
        written = pool in op.mutates
        if not isinstance(i, torch.Tensor) or i.is_floating_point():
            probs.append(f"{idx}: a pool index is an integer tensor")
            continue
        if written and i.dim() != 1:
            probs.append(f"{idx}: the index of a written pool is 1-D, one slot a row")
            continue
        named = i[i >= 0]  # below zero names no slot
        if written and len(set(named.tolist())) != named.numel():
            probs.append(f"{idx}: names a slot twice")
        if named.numel() and int(named.max()) >= t.shape[0]:
            probs.append(f"{idx}: a slot outside {pool}'s {t.shape[0]}")
        elif written and named.numel() >= t.shape[0]:
            probs.append(f"{pool}: every slot is named, none is left to stay unchanged")
        if op.token_independent and (idx not in op.tokens or pool in op.tokens):
            probs.append(f"io.tokens must name {idx} and not {pool}: rows move with their slots")
    if probs:
        return probs
    d = precision.own_copy(inp, "cpu")
    with torch.no_grad():
        op.reference.Model(**case["init"])(**d)
    return [
        f"the reference writes {c} outside its index"
        for c in precision.unwritten_slots_changed(op, inp, d)
    ]


def _imports(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def check_operator(
    op_id: str,
    extra_dirs: list[pathlib.Path] | None = None,
    byte_check_max_elems: int = 1 << 26,
) -> list[dict[str, Any]]:
    """One row per checklist item: {"item", "ok" (True / False / None = not automatic), "detail", "auto"}."""
    rows: list[dict[str, Any]] = []

    def add(item: str, ok: bool | None, detail: str = "", auto: bool = True) -> None:
        rows.append({"item": item, "ok": ok, "detail": detail, "auto": auto})

    probs = naming.check_id(op_id)
    add("operator_id follows the naming rule", not probs, "; ".join(probs))
    try:
        op = load_operator(op_id, extra_dirs)
    except Exception as e:  # noqa: BLE001 - a broken operator is a failed check, not a crash
        add("operator loads", False, str(e))
        return rows
    cases = op.shapes.cases
    missing = [f for f in REQUIRED_FILES if not (op.path / f).is_file()]
    add(
        "directory has operator.toml / reference.py / inputs.py / shapes.json",
        not missing,
        f"missing {missing}" if missing else "",
    )
    add(
        "operator.toml id matches the directory",
        op.meta.get("id") == op_id,
        str(op.meta.get("id")),
    )
    for f in ("reference.py", "inputs.py"):
        if f in missing:
            continue  # failed in the row above
        bad = _imports(op.path / f) - ALLOWED_IMPORTS
        add(f"{f} imports only torch", not bad, f"other imports: {sorted(bad)}" if bad else "")
    add(
        "precision class labelled",
        op.meta.get("precision_class") in PRECISION_CLASSES,
        str(op.meta.get("precision_class")),
    )
    add(
        "dominant resource labelled",
        op.meta.get("dominant_resource") in RESOURCES,
        str(op.meta.get("dominant_resource")),
    )
    if op.meta.get("precision_class") == "index":
        over = op.index_over
        unknown = [n for n in over if n not in op.io.get("inputs", [])]
        add(
            "index_over names the ranked values, and the row window where there is one",
            len(over) in (1, 3) and not unknown,
            f"inputs the operator has no: {unknown}"
            if unknown
            else f"[precision] index_over = {over}",
        )
    if op.token_independent:
        unknown = [k for k in op.tokens if k not in op.io.get("inputs", [])]
        add(
            "token_independent: io.tokens names the token inputs",
            bool(op.tokens) and not unknown,
            f"not inputs: {unknown}" if unknown else ", ".join(op.tokens) or "io.tokens is empty",
        )
    srcs = op.meta.get("semantics", {}).get("sources", [])
    add("semantics source cited", bool(srcs), f"{len(srcs)} source(s)")
    bad_cs = [c["id"] for c in cases if c.get("cost_sharing") not in COST_SHARING]
    add(
        "cost_sharing labelled on every shape",
        not bad_cs,
        f"unlabelled: {bad_cs[:5]}" if bad_cs else f"{len(cases)} shapes",
    )
    ids = [c["id"] for c in cases]
    add("shape ids unique", len(ids) == len(set(ids)), "")
    bad_f = [
        c.get("id") for c in cases if any(k not in c for k in SHAPE_FIELDS) or not calls_per_step(c)
    ]
    add(
        "every shape has dims / stage / calls per step / W_flops / Q bytes",
        not bad_f,
        f"incomplete: {bad_f[:5]}" if bad_f else "",
    )
    if op.shapes.public:
        item = "every shape comes from an official deployment, at a tier it reaches"
        try:
            probs = source_problems(cases, load_deployments())
        except (OSError, ValueError, KeyError) as e:  # a broken table fails the row, no crash
            add(item, False, f"cannot read operators/deployments.toml: {e}")
        else:
            add(item, not probs, "; ".join(probs[:3]) if probs else "operators/deployments.toml")

    absent = [f for f in ("reference.py", "inputs.py") if f in missing]
    if absent:  # both checks run the operator's own files
        why = f"cannot run: {', '.join(absent)} missing"
        add("three input distributions generate, fixed seed reproduces", False, why)
        add("byte counts match what the reference reads and writes", False, why)
    else:
        dists = list(getattr(op.inputs, "DISTRIBUTIONS", ()))
        small = min(cases, key=lambda c: numel(c["dims"]))
        ok_d, detail = True, []
        for d in DISTRIBUTIONS:
            if d not in dists:
                ok_d = False
                detail.append(f"{d} missing")
                continue
            a = op.make_inputs(small, d, 1234, "cpu")
            b = op.make_inputs(small, d, 1234, "cpu")
            if not all(torch.equal(a[k], b[k]) for k in a):
                ok_d = False
                detail.append(f"{d} not reproducible")
        add("three input distributions generate, fixed seed reproduces", ok_d, "; ".join(detail))

        checked, wrong = 0, []
        mutated = set(op.mutates)
        # The smallest shape of each `init` is checked whatever its size: the byte counts can
        # depend on it (an fp32 output writes twice the bytes of a bf16 one), and the size
        # limit counts dims multiplied, which for a GEMM is its work, not its tensors.
        smallest: dict[str, str] = {}
        for c in sorted(cases, key=lambda c: numel(c["dims"])):
            smallest.setdefault(json.dumps(c["init"], sort_keys=True), c["id"])
        for c in cases:
            if numel(c["dims"]) > byte_check_max_elems and c["id"] not in smallest.values():
                continue
            inp = op.make_inputs(c, "basic", 1, "cpu")
            with torch.no_grad():
                out = op.reference.Model(**c["init"])(**inp)

            # of a pool, only the slots its index names are read and written
            def counted(name: str, v: Any, inp: dict[str, Any] = inp) -> int:
                if name not in op.pools or not isinstance(v, torch.Tensor):
                    return nbytes(v)
                idx = inp[op.pools[name]]
                used = int(torch.unique(idx[idx >= 0]).numel())  # below zero names no slot
                return v[0].numel() * v.element_size() * used if v.shape[0] else 0

            qr = sum(counted(k, v) for k, v in inp.items())
            qw = nbytes(out) + sum(counted(k, v) for k, v in inp.items() if k in mutated)
            checked += 1
            if qr != c["Q_read_bytes"] or qw != c["Q_write_bytes"]:
                wrong.append(
                    f"{c['id']}: declared {c['Q_read_bytes']}/{c['Q_write_bytes']}, actual {qr}/{qw}"
                )
        add(
            "byte counts match what the reference reads and writes",
            not wrong,
            "; ".join(wrong[:3])
            if wrong
            else f"{checked}/{len(cases)} shapes checked (larger ones skipped on CPU, but the "
            "smallest of each init)",
        )

        if op.meta.get("precision_class") == "index":
            results = [_reference_selection(op, c) for c in firsts_of(cases)]
            bad_r = [r for r in results if not r[1]]
            add(*(bad_r[0] if bad_r else results[0]))

        if op.meta.get("precision_class") == "reduction":
            results = [_reference_precision(op, c) for c in firsts_of(cases)]
            bad_r = [r for r in results if not r[1]]
            # One row for the item, so a case that leaned on the ruler has to win it over a
            # plain pass: its detail is the longer one, and silence there would be the thing
            # this row exists to prevent.
            add(*(bad_r[0] if bad_r else max(results, key=lambda r: len(r[2]))))
            if op.same_precision == "bench":
                results = [_bench_reference(op, c) for c in firsts_of(cases)]
                bad_r = [r for r in results if not r[1]]
                add(*(bad_r[0] if bad_r else results[0]))

        if op.pools:
            probs = [p for c in firsts_of(cases) for p in _pool_problems(op, c)]
            add(
                "pools name their slots by an index, and the reference leaves the others alone",
                not probs,
                "; ".join(dict.fromkeys(probs)) if probs else ", ".join(op.pools),
            )

    prec_cfg = op.meta.get("precision") or {}
    if "threshold" in prec_cfg:
        reason = str(prec_cfg.get("threshold_reason") or "").strip()
        t_ok = isinstance(prec_cfg["threshold"], (int, float)) and prec_cfg["threshold"] > 0
        add(
            "an operator's own precision threshold is positive and says why",
            t_ok and bool(reason),
            reason or "operator.toml [precision] threshold needs threshold_reason",
        )

    loose = [k for k in ("indep_atol", "indep_ulps", "indep_reason") if k in prec_cfg]
    if loose:  # no longer read: rows that differ face the precision standard
        add(
            "no per-operator tolerance for the row-permutation check",
            False,
            f"operator.toml [precision] sets {', '.join(loose)}, which etude no longer reads: "
            "permuted rows that differ are judged by the precision standard, for every operator",
        )
    if "same_precision" in prec_cfg:
        why = str(prec_cfg.get("same_precision_reason") or "").strip()
        add(
            "the same-precision reference is cpu, bench or baseline, and the latter two say why",
            op.same_precision in SAME_PRECISION and (op.same_precision == "cpu" or bool(why)),
            why or f"{op.same_precision!r}: operator.toml [precision] needs same_precision_reason",
        )
    if op.same_precision == "baseline":
        ruler = baseline.load(op)
        probs = baseline.header_problems(ruler, op) if ruler else [f"no {baseline.FILE}"]
        if not probs:
            for c in select_precision_cases(op, None):
                for d in DISTRIBUTIONS:
                    entry, why = baseline.lookup(ruler, c, d, case_seed(op.id, c["id"], d))
                    if entry is None:
                        probs.append(why)
        add(
            "baseline ruler matches reference.py / inputs.py and covers every default "
            "precision case and distribution",
            not probs,
            "; ".join(probs[:2]) + (f" (+{len(probs) - 2} more)" if len(probs) > 2 else "")
            if probs
            else "{impl} on {device}, torch {torch}".format(**baseline.describe(ruler)),
        )

    for item in MANUAL_ITEMS:
        add(item, None, "manual review", auto=False)
    add(
        "ran precision and perf on a real device and passed integrity checks",
        None,
        "needs a device: see etude compare / etude bench",
        auto=False,
    )
    return rows
