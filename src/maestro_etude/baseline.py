"""The baseline ruler of an operator whose reduction runs on matrix units.

A tensor core accumulates a dot product differently from the CPU: on H20, the cuBLAS GEMM
of vLLM, SGLang and PyTorch alike shows several times the CPU reference's errors where sums
cancel, and fails the reduction standard's three-way rules against it. Such an operator
declares `[precision] same_precision = "baseline"`: steps 1 and 2 still face the fp64
golden, and the three-way rules of step 3 compare with the error statistics the baseline
card's production path showed on the same inputs, kept as numbers in
operators/<op>/baseline.json. Every card gets bit-identical inputs (generated on the CPU from
a seed), so every card faces the same numbers.

`etude baseline` builds the file from `etude compare` records of the baseline
implementation: each record carries the statistics of the implementation's own output
(result.outputs[].own), computed with its own region masks. No PyTorch here: building the
ruler and checking it read files only.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
from typing import Any

from maestro_etude import EtudeError

FILE = "baseline.json"
SCHEMA = "etude.baseline.v0"
# what step 3 needs of the baseline, per output
STATS = ("small_value_errors", "cancellation_errors", "normal_mere", "normal_mare")


def key(case_id: str, dist: str) -> str:
    return f"{case_id}/{dist}"


def _identity(r: dict[str, Any]) -> dict[str, Any]:
    """What must be the same in every record a ruler is built from: one implementation on one
    card, with one software stack, under one standard, for one version of the operator's
    reference and inputs."""
    return {
        "operator": r["operator"]["id"],
        "files_sha256": r["operator"].get("files_sha256"),
        "standard": r.get("standard"),
        "backend": r.get("backend"),
        # the card model: one run spreads its shares over several cards of it
        "device": {k: (r.get("device") or {}).get(k) for k in ("vendor", "name", "model")},
        "software": r.get("software"),
        "impl": {k: (r.get("impl") or {}).get(k) for k in ("name", "repo_path", "sha256")},
    }


def build(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The ruler from the precision records of one `etude compare` run (its shares merged).
    Refuses records it cannot vouch for: mixed runs, an output without its own statistics
    (NaN where the golden has none, or a broken case), non-finite statistics, an output
    saturated at the edge of its dtype, a case recorded twice."""
    prec = [r for r in records if r.get("kind") == "precision"]
    if not prec:
        raise EtudeError("no precision records to build a baseline from")
    ident = _identity(prec[0])
    if not ident["files_sha256"]:
        raise EtudeError(
            f"{prec[0].get('_source', 'record')}: written by an etude without "
            "operator.files_sha256; run etude compare again"
        )
    entries: dict[str, Any] = {}
    for r in prec:
        where = r.get("_source", "record")
        if _identity(r) != ident:
            raise EtudeError(
                f"{where}: not the same operator files, implementation, card, software or "
                "standard as the first record; a baseline comes from one run"
            )
        k = key(r["case"]["id"], r["distribution"])
        if k in entries:
            raise EtudeError(f"{where}: {k} appears twice")
        res = r.get("result") or {}
        outs = res.get("outputs") or []
        if r.get("seed") is None or not outs or any("own" not in o for o in outs):
            raise EtudeError(
                f"{where}: {k} has no error statistics of its own "
                f"({res.get('verdict')}: {res.get('reason', 'no outputs compared')})"
            )
        stats = []
        for o in outs:
            own = o["own"]
            if not all(
                isinstance(own.get(s), (int, float)) and math.isfinite(own[s]) for s in STATS
            ):
                raise EtudeError(f"{where}: {k} {o['name']}: non-finite statistics {own}")
            if o.get("inf_saturated"):
                raise EtudeError(
                    f"{where}: {k} {o['name']}: {o['inf_saturated']} outputs saturated at the "
                    "edge of the dtype; such a case cannot be a ruler"
                )
            stats.append(
                {"name": o["name"], "shape": o["shape"], "dtype": o["dtype"]}
                | {"threshold": o["threshold"]}
                | own
            )
        entries[k] = {
            "seed": r["seed"],
            "dims": r["case"]["dims"],
            "init": r["case"].get("init", {}),
            "outputs": stats,
        }
    return {
        "schema": SCHEMA,
        **ident,
        "etude_version": prec[0].get("etude_version"),
        "run_ids": sorted({str(r.get("run_id")) for r in prec}),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "entries": dict(sorted(entries.items())),
    }


def dumps(ruler: dict[str, Any]) -> str:
    return json.dumps(ruler, ensure_ascii=False, indent=1, sort_keys=False) + "\n"


def load(op: Any) -> dict[str, Any] | None:
    """operators/<op>/baseline.json, or None when there is none."""
    path = op.path / FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def header_problems(ruler: dict[str, Any], op: Any) -> list[str]:
    """Why this ruler cannot judge this operator at all."""
    if ruler.get("schema") != SCHEMA:
        return [f"{FILE} has schema {ruler.get('schema')!r}, this etude reads {SCHEMA!r}"]
    if ruler.get("operator") != op.id:
        return [f"{FILE} is the ruler of {ruler.get('operator')!r}, not {op.id!r}"]
    changed = sorted(
        f for f, h in op.files_sha256().items() if (ruler.get("files_sha256") or {}).get(f) != h
    )
    if changed:
        return [
            f"{FILE} was recorded with another {' / '.join(changed)}: the inputs or the golden "
            "have changed since; record it again on the baseline card"
        ]
    return []


def lookup(
    ruler: dict[str, Any], case: dict[str, Any], dist: str, seed: int
) -> tuple[list[dict[str, Any]] | None, str]:
    """The baseline's statistics for one (case, distribution), or None and why not."""
    e = (ruler.get("entries") or {}).get(key(case["id"], dist))
    if e is None:
        return None, f"{FILE} has no entry for {key(case['id'], dist)}"
    if (
        e.get("seed") != seed
        or e.get("dims") != case["dims"]
        or e.get("init") != case.get("init", {})
    ):
        return None, (
            f"{FILE} recorded {key(case['id'], dist)} with other dims, init or seed; "
            "record it again"
        )
    return e["outputs"], ""


def describe(ruler: dict[str, Any]) -> dict[str, Any]:
    """For the record of a run judged against this ruler."""
    return {
        "device": (ruler.get("device") or {}).get("model"),
        "impl": (ruler.get("impl") or {}).get("name"),
        "torch": (ruler.get("software") or {}).get("torch"),
        "created_at": ruler.get("created_at"),
    }
