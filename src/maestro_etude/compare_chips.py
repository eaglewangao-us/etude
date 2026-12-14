"""Cross-chip comparison of a target chip against a baseline chip.

Input contract: a chip is the records of one device model running one code path (one
impls/ directory, such as nvidia/sglang) across any number of operators. Mixing models or
code paths, or passing two records for the same case, is refused: the comparison never
picks among candidates and never fills a gap.

A case gets a ratio (target device time / baseline device time, medians) only when both
records are valid, describe the same computation (the same reference.py, stage, dtype and
shape) and were timed with the exact same recipe: the graph and profiler recipes differ
systematically. Otherwise the ratio is missing and `reason` says why.

A ratio counts in the summaries only when the case qualifies (`qualified`): on each side
every input distribution was judged on the implementation that was timed, and passed. A
faster wrong answer is not a speed-up, so a case that fails precision on either side, or
was not judged on all of DISTRIBUTIONS, keeps its ratio as a diagnostic and stays out of
every median and every count of faster and slower; `precision` says what each side's was.

A qualified ratio that decomposes also carries its two factors (roofline.decompose): what
the two cards' measured peaks explain (`spec_ratio`) and what the implementations do with
them (`efficiency_ratio`). A card with more memory bandwidth is faster on a bandwidth-bound
operator whatever its kernel does; the two factors say how much of the gap is which. They
are formed only when both records count the same work (FLOPs and bytes): the factors are
each side's work over its own peaks, so work counted differently on one side moves the
split while the ratio stays put.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from maestro_etude import roofline
from maestro_etude.results import (
    device_time_us,
    impl_stack,
    precision_verdict,
    summary_stage,
    under_test,
)

Key = tuple[str, str]  # (operator id, case id)

# Why a case has no ratio. The report maps these to text.
MISSING_BASELINE = "missing_baseline"
MISSING_TARGET = "missing_target"
BASELINE_INVALID = "baseline_invalid"
TARGET_INVALID = "target_invalid"
SHAPE_DIFFERS = "shape_differs"
RECIPE_DIFFERS = "recipe_differs"
SEMANTICS_DIFFERS = "semantics_differs"
# A ratio left out of the summaries: either side's precision did not qualify (`precision`).
PRECISION = "precision"
# A qualified ratio that is not split into its factors although it could be by resource:
# the two records count the case's work differently.
WORKLOAD_DIFFERS = "workload_differs"
# ... or the two implementations compute the same case in different numeric formats
# (impl.compute_format), so the two roofline times divide the same FLOPs by the peaks of two
# different formats. The ratio stands; the split would read as one card against another when
# it is also one format against another.
FORMAT_DIFFERS = "format_differs"
# ... or what limits it is inferred on either side: a peak it needs was not measured and
# nothing measured rules that resource out (roofline.efficiency).
INFERRED = "inferred"

# What a side's precision was, for a case that has a perf record: precision_verdict's
# verdicts, plus these two.
NOT_JUDGED = "not_judged"  # no precision record for the case
OTHER_IMPL = "other_impl"  # judged, but on another file than the one timed


@dataclass(frozen=True)
class Chip:
    name: str
    model: str
    stack: str
    perf: dict[Key, dict[str, Any]]
    prec: dict[Key, list[dict[str, Any]]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Chip and code path. Which code path was timed is part of what a ratio means: the
        same chip runs its frameworks at different speeds, so a baseline named by chip alone
        would not say what the number is against. Not the implementation's name: every
        operator has its own file and name, and one code path covers them all."""
        return f"{self.name} · {self.stack}" if self.stack else self.name


def load_chip(records: list[dict[str, Any]]) -> Chip:
    """Index one run's records. Raises ValueError on a mixed or ambiguous input."""
    devices = {(r["device"]["model"], r["device"]["name"]) for r in records if r.get("device")}
    if len({m for m, _ in devices}) != 1:
        raise ValueError(f"a chip must be one device model, got {sorted(m for m, _ in devices)}")
    model, name = sorted(devices)[0]
    stacks = {impl_stack(r) for r in under_test(records)}
    if len(stacks) > 1:
        raise ValueError(
            f"a chip must be one code path (one impls/ directory), got {sorted(stacks)}"
        )
    stack = stacks.pop() if stacks else ""
    perf: dict[Key, dict[str, Any]] = {}
    prec: dict[Key, list[dict[str, Any]]] = defaultdict(list)
    seen_prec: set[tuple[str, str, str]] = set()
    for r in under_test(records):
        key = (r["operator"]["id"], r["case"]["id"])
        if r["kind"] == "perf":
            if key in perf:
                raise ValueError(f"{model}: two perf records for {key}; pass the files of one run")
            perf[key] = r
        else:
            pk = (*key, r["distribution"])
            if pk in seen_prec:
                raise ValueError(
                    f"{model}: two precision records for {pk}; pass the files of one run"
                )
            seen_prec.add(pk)
            prec[key].append(r)
    return Chip(name=name, model=model, stack=stack, perf=perf, prec=dict(prec))


def precision_of(chip: Chip, key: Key) -> str:
    """What the chip's precision was for a case it timed: a verdict over its distributions
    (results.precision_verdict: pass, fail, error, no_data, partial), NOT_JUDGED without a
    precision record, OTHER_IMPL when it was judged on a different implementation file than
    the one timed (the verdict says nothing about the code whose time is compared)."""
    recs = chip.prec.get(key)
    if not recs:
        return NOT_JUDGED
    timed = (chip.perf.get(key) or {}).get("impl") or {}
    if timed.get("sha256") and any(
        (r.get("impl") or {}).get("sha256") not in (None, timed["sha256"]) for r in recs
    ):
        return OTHER_IMPL
    return precision_verdict(recs) or NOT_JUDGED


def _shape(rec: dict[str, Any]) -> tuple[Any, Any]:
    c = rec["case"]
    return c.get("dims"), c.get("init")


def _semantics(rec: dict[str, Any]) -> tuple[Any, ...]:
    """What the case computes, apart from its shape: the reference that defines it, the
    stage and the operator's dtype. Not the whole operator hash: thresholds, shape sources
    and the precision markers in shapes.json change it without changing the computation."""
    op = rec.get("operator") or {}
    ref = (op.get("files_sha256") or {}).get("reference.py")
    return ref, rec["case"].get("stage"), op.get("dtype")


def _same_semantics(b: dict[str, Any], t: dict[str, Any]) -> bool:
    """None on either side (records written before it was recorded) is not a difference."""
    return all(x is None or y is None or x == y for x, y in zip(_semantics(b), _semantics(t)))


def _format(rec: dict[str, Any]) -> Any:
    """The numeric format the record's arithmetic ran in: what the implementation declared,
    or, where it declared nothing, the case's own format (impls.COMPUTE_FORMATS). An
    implementation computing in the case's own format is meant to declare nothing, so
    reading the declaration alone would call that side a different format from one that
    spells the same format out. A case whose work spans several formats has no single one:
    there the declaration is refused anyway (roofline.sol_us), and both sides read None, so
    the comparison falls through to the work itself."""
    fmt = (rec.get("impl") or {}).get("compute_format")
    if fmt is not None:
        return fmt
    work = (rec.get("case") or {}).get("W_flops") or {}
    return next(iter(work)) if len(work) == 1 else None


def _work(rec: dict[str, Any]) -> tuple[Any, ...]:
    c = rec["case"]
    return (
        c.get("W_flops"),
        c.get("Q_read_bytes"),
        c.get("Q_write_bytes"),
        c.get("cost_sharing"),
    )


def compare_case(
    b: dict[str, Any] | None, t: dict[str, Any] | None
) -> tuple[float | None, str | None]:
    """(ratio, None) or (None, reason)."""
    if b is None:
        return None, MISSING_BASELINE
    if t is None:
        return None, MISSING_TARGET
    if _shape(b) != _shape(t):
        return None, SHAPE_DIFFERS
    if not _same_semantics(b, t):
        return None, SEMANTICS_DIFFERS
    tb, tt = device_time_us(b), device_time_us(t)
    if tb is None:
        return None, BASELINE_INVALID
    if tt is None:
        return None, TARGET_INVALID
    if b["timing"].get("recipe") != t["timing"].get("recipe"):
        return None, RECIPE_DIFFERS
    return tt / tb, None


def compare(base: Chip, target: Chip) -> dict[str, Any]:
    """Per-case rows and a summary per (operator, stage): median and range of the qualified
    case ratios, and how many cases got how far (`cases`, `timed`, `compared`, `decomposed`,
    with `excluded` counting why the rest did not). Decode and prefill are summarised apart
    because they are bound by different things (kernel launch vs memory bandwidth) and their
    ratios differ by up to 10x; prefill at a raised limit apart from the default
    (results.summary_stage)."""
    cases = []
    for key in sorted(set(base.perf) | set(target.perf)):
        b, t = base.perf.get(key), target.perf.get(key)
        ratio, reason = compare_case(b, t)
        prec = {
            "baseline": precision_of(base, key) if b else None,
            "target": precision_of(target, key) if t else None,
        }
        qualified = ratio is not None and prec["baseline"] == prec["target"] == "pass"
        split, refused = None, None
        if qualified:
            if _format(b) != _format(t):  # type: ignore[arg-type]
                refused = FORMAT_DIFFERS
            elif _work(b) != _work(t):  # type: ignore[arg-type]
                refused = WORKLOAD_DIFFERS
            else:
                tb, tt = device_time_us(b), device_time_us(t)
                split = roofline.decompose(b, t, tb, tt)  # type: ignore[arg-type]
                effs = (roofline.efficiency(b, tb), roofline.efficiency(t, tt))  # type: ignore[arg-type]
                if split is None and any(e and not e["certain"] for e in effs):
                    refused = INFERRED
        cases.append(
            {
                "operator": key[0],
                "case": key[1],
                "stage": summary_stage(((t or b) or {}).get("case", {})) or None,
                "baseline_us": device_time_us(b),
                "ratio": ratio,
                "qualified": qualified,
                "reason": reason or (None if qualified else PRECISION),
                "precision": prec,
                # ratio = spec_ratio x efficiency_ratio, when the case decomposes
                "spec_ratio": (split or {}).get("spec_ratio"),
                "efficiency_ratio": (split or {}).get("efficiency_ratio"),
                "resource": (split or {}).get("resource"),
                "split_refused": refused,
            }
        )
    groups = []
    for op, stage in sorted({(c["operator"], c["stage"] or "") for c in cases}):
        mine = [c for c in cases if c["operator"] == op and (c["stage"] or "") == stage]
        ratios = [c["ratio"] for c in mine if c["qualified"]]
        by_resource: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in mine:
            if c["spec_ratio"] is not None:
                by_resource[c["resource"]].append(c)
        groups.append(
            {
                "operator": op,
                "stage": stage or None,
                "cases": len(mine),
                "timed": sum(c["ratio"] is not None for c in mine),
                # qualified cases with a ratio: the only ones any number below describes
                "compared": len(ratios),
                "excluded": dict(Counter(c["reason"] for c in mine if not c["qualified"])),
                "median_ratio": statistics.median(ratios) if ratios else None,
                "min_ratio": min(ratios) if ratios else None,
                "max_ratio": max(ratios) if ratios else None,
                "decomposed": sum(len(v) for v in by_resource.values()),
                # The median of each factor over the cases that decompose, per resource that
                # binds them. The two medians need not multiply to the ratio median.
                "splits": {
                    res: {
                        "decomposed": len(cs),
                        "median_spec_ratio": statistics.median(c["spec_ratio"] for c in cs),
                        "median_efficiency_ratio": statistics.median(
                            c["efficiency_ratio"] for c in cs
                        ),
                    }
                    for res, cs in sorted(by_resource.items())
                },
            }
        )
    return {"baseline": base.label, "target": target.label, "cases": cases, "groups": groups}
