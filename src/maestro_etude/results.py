"""Result records: JSONL, one record per line. The only contract between
etude and its callers. Torch-free: reports are built on machines without PyTorch.

Write side: `write_jsonl` (schema-checked). Read side: `read_jsonl` and the accessors
below, which are the one definition of "the device time of a record", "the verdict of a
case", "the code path of a record" and "the recipe family of a record" that the comparison
and the report share.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import pathlib
from collections.abc import Iterable
from typing import Any

import maestro_etude

FORBIDDEN_PERF_KEYS = {"verdict", "passed", "pass", "label"}

# Timing recipes, by family (the `--recipe` choice) -> the id recorded in `timing.recipe`.
# Results of different recipes differ systematically and are never compared.
RECIPE_IDS = {
    "graph": "graph_l2flush_diff",
    "profiler": "profiler_kernel_sum_l2flush",
}
_RECIPE_FAMILY = {v: k for k, v in RECIPE_IDS.items()} | {
    # Earlier id of the graph recipe: renamed in a refactor, method unchanged. Still the
    # graph method when described, but a different id, so never compared with the new one.
    "cuda_graph_l2flush_diff": "graph",
}


# ---------------------------------------------------------------- write


def _clean(o: Any) -> Any:
    if isinstance(o, float) and not math.isfinite(o):
        return None if math.isnan(o) else ("inf" if o > 0 else "-inf")
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _walk_keys(o: Any) -> Iterable[str]:
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk_keys(v)


def check_record(rec: dict[str, Any]) -> list[str]:
    problems = []
    if rec.get("kind") == "perf":
        bad = FORBIDDEN_PERF_KEYS & set(_walk_keys(rec))
        if bad:
            problems.append(f"perf record carries pass/fail-like keys: {sorted(bad)}")
    schema = _schema()
    if schema is not None:
        import jsonschema  # type: ignore

        v = jsonschema.Draft202012Validator(schema)
        problems += [f"{'/'.join(map(str, e.path))}: {e.message}" for e in v.iter_errors(rec)]
    return problems


@functools.cache
def _schema() -> dict | None:
    try:
        import jsonschema  # noqa: F401  # type: ignore

        return json.loads((maestro_etude.repo_root() / "schema" / "result.schema.json").read_text())
    except Exception:  # noqa: BLE001 - validation is best effort when jsonschema is absent
        return None


def write_jsonl(path: str | pathlib.Path, records: Iterable[dict[str, Any]]) -> int:
    """Append records to path; returns how many. Writes first, then raises on records that
    fail the schema: a schema problem must not throw away a measurement run."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n, problems = 0, []
    with path.open("a", encoding="utf-8") as f:
        for n, rec in enumerate(records, 1):
            rec = _clean(rec)
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=False) + "\n")
            f.flush()
            problems += [f"record {n}: {p}" for p in check_record(rec)]
    if problems:
        raise ValueError(
            f"{path}: records fail the result schema:\n  " + "\n  ".join(problems[:20])
        )
    return n


# ---------------------------------------------------------------- read


def read_jsonl(paths: Iterable[str | pathlib.Path]) -> list[dict[str, Any]]:
    out = []
    for p in paths:
        for i, line in enumerate(pathlib.Path(p).read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{i}: not a JSON record ({e.msg})") from None
                rec["_source"] = f"{pathlib.Path(p).name}:{i}"
                out.append(rec)
    return out


RAISED_PREFILL = "prefill（调大上限）"


def summary_stage(case: dict[str, Any]) -> str:
    """The stage a case is summarised under in reports: decode, prefill, or prefill at a
    raised limit. A prefill case belongs to the last when every deployment it comes from
    reaches it only by raising the prefill limit (`raised_prefill`): those tiers
    are kept apart from what a default deployment runs."""
    stage = case.get("stage") or ""
    deps = (case.get("source") or {}).get("deployments") or []
    if stage == "prefill" and deps and all(d.get("raised_prefill") for d in deps):
        return RAISED_PREFILL
    return stage


def under_test(records: Iterable[dict[str, Any]], kind: str | None = None) -> list[dict[str, Any]]:
    """Measurement records (perf and precision, or only `kind`) of the implementation under
    test, without its reference and negative control."""
    kinds = (kind,) if kind else ("perf", "precision")
    return [r for r in records if r.get("kind") in kinds and r["impl"].get("role") == "under_test"]


CARD_SPREAD_LIMIT = 0.10  # launch floors further apart than this: the cards are not alike


def card_name(device: dict[str, Any]) -> str:
    """A card as reports name it: its index among the visible devices, and the end of its
    serial identifier when the backend reports one."""
    uuid = str(device.get("uuid") or "")
    return f"{device.get('index', 0)}" + (f" ({uuid[-8:]})" if uuid else "")


def card_floors(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per card that measured perf records: {"card", "floor_us"}, the median of the launch
    floors its runs measured, in card order. A run over several cards assumes they are
    alike; floors that differ show where they are not."""
    floors: dict[tuple, list[float]] = {}
    names: dict[tuple, str] = {}
    for r in records:
        floor = (r.get("roofline") or {}).get("launch_floor_us")
        dev = r.get("device") or {}
        if r.get("kind") != "perf" or not floor:
            continue
        key = (dev.get("index", 0), str(dev.get("uuid") or ""))
        floors.setdefault(key, []).append(float(floor))
        names[key] = card_name(dev)
    return [
        {"card": names[k], "floor_us": sorted(v)[len(v) // 2], "records": len(v)}
        for k, v in sorted(floors.items())
    ]


def plan_of(case_ids: Iterable[str], distributions: Iterable[str] | None = None) -> dict[str, Any]:
    """What one command set out to measure of one operator, carried by every record it
    writes (`plan`): how many cases, a hash of their ids, and for precision the input
    distributions. Written by the process that starts the run, before the work is shared
    over cards, so a share that never came back is still in it."""
    ids = sorted(set(case_ids))
    out: dict[str, Any] = {
        "cases": len(ids),
        "cases_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }
    if distributions is not None:
        out["distributions"] = list(distributions)
    return out


def received(records: Iterable[dict[str, Any]], op_id: str, kind: str) -> tuple[int, int | None]:
    """(cases received, cases planned) for one operator and record kind among the records
    of the implementation under test. Planned is None when no record carries a plan
    (written before 2026-12-12) or the records carry different plans (more than one run):
    then only what was received can be stated."""
    recs = [r for r in under_test(records, kind) if r["operator"]["id"] == op_id]
    plans = {json.dumps(r.get("plan"), sort_keys=True) for r in recs}
    got = len({r["case"]["id"] for r in recs})
    if len(plans) != 1:
        return got, None
    plan = recs[0].get("plan") if recs else None
    return got, (plan or {}).get("cases")


def device_time_us(rec: dict[str, Any] | None) -> float | None:
    """Median device time of a perf record that ran and passed its integrity checks, else None."""
    if rec is None or rec.get("error") or not (rec.get("integrity") or {}).get("valid"):
        return None
    return ((rec.get("timing") or {}).get("device_time_us") or {}).get("median")


# The input distributions every precision case is judged on: a case has passed
# only when all of them were judged and passed.
DISTRIBUTIONS = ("basic", "outlier", "boundary")
VERDICTS = ("pass", "fail", "error", "no_data")
PARTIAL = "partial"  # passed every distribution it was judged on, but not all of them


def precision_verdict(recs: list[dict[str, Any]] | None) -> str | None:
    """One verdict per case over its input distributions: error, fail or no_data win over
    pass. A record whose verdict is none of VERDICTS (missing, empty, misspelt) counts as an
    error: it does not say the case passed. A case that passed every distribution it has but
    lacks one of DISTRIBUTIONS is `partial`, not a pass. None without records."""
    if not recs:
        return None
    verdicts = {(r.get("result") or {}).get("verdict") for r in recs}
    if verdicts - set(VERDICTS):
        return "error"
    for v in ("error", "fail", "no_data"):
        if v in verdicts:
            return v
    if set(DISTRIBUTIONS) - {r.get("distribution") for r in recs}:
        return PARTIAL
    return "pass"


# Code paths that were renamed, old name -> the name of the same directory now. Only names
# that never meant anything else: when impls/nvidia/vllm-eager became impls/nvidia/vllm
# (d815243), the old impls/nvidia/vllm became vllm-inductor, so "nvidia/vllm" on a record
# from before then is a different path and is not mapped.
RENAMED_STACKS = {"nvidia/vllm-eager": "nvidia/vllm"}


def impl_stack(rec: dict[str, Any]) -> str:
    """The code path a record's implementation measures ("nvidia/sglang"): `impl.stack`,
    under its current name (RENAMED_STACKS). Records written before it was recorded get it
    from where the file sat: its directory under impls/, the directory name of a file
    outside the repository, else the implementation's name."""
    impl = rec["impl"]
    repo_path = impl.get("repo_path") or ""
    if impl.get("stack"):
        stack = impl["stack"]
    elif repo_path.startswith("impls/"):
        stack = str(pathlib.PurePosixPath(repo_path).parent.relative_to("impls"))
    elif impl.get("path"):
        return pathlib.PurePath(impl["path"]).parent.name
    else:
        return impl["name"]
    return RENAMED_STACKS.get(stack, stack)


def recipe_family(rec: dict[str, Any]) -> str | None:
    """The recipe family ("graph" / "profiler") a perf record was timed with, else None."""
    return _RECIPE_FAMILY.get(str((rec.get("timing") or {}).get("recipe") or ""))
