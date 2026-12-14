"""Where the public shape sets come from: the official deployment table in
operators/deployments.toml and each shape's `source.deployments`.

No torch here: the report reads these fields from records.
"""

from __future__ import annotations

import pathlib
from collections import defaultdict
from typing import Any

from maestro_etude import _toml, repo_root


def load_deployments(path: pathlib.Path | None = None) -> dict[str, dict[str, Any]]:
    """operators/deployments.toml: the official deployments the public shape sets come from,
    by id."""
    path = path or repo_root() / "operators" / "deployments.toml"
    out: dict[str, dict[str, Any]] = {}
    for d in _toml.load_path(path).get("deployment", []):
        if d["id"] in out:
            raise ValueError(f"deployment {d['id']!r} defined twice in {path}")
        out[d["id"]] = d
    return out


def case_sources(case: dict[str, Any]) -> list[dict[str, Any]]:
    """The deployments a case comes from (source.deployments): one entry per deployment, with
    the tier it maps to there, the path in the step that makes the call (`path`: e.g. the
    speculative-decoding verify step or the draft layer) and its calls per step. Empty for shape sets written before 2026-12-10."""
    return list((case.get("source") or {}).get("deployments") or [])


def calls_per_step(case: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Calls per inference step, by the deployment that makes them and the tier it makes
    them at: {deployment: {tier: calls}}, tiers as strings. A deployment runs one tier per
    step, so calls at different tiers never add up (DeepSeek-V4.1-Flash's low-latency
    deployment calls one RMSNorm shape 40 times at each of three prefill tiers: 40 calls a
    step, not 120); the paths of one step at one tier do (the target model and its draft).
    Older shape sets give one number for their one deployment, at tier ""."""
    srcs = case_sources(case)
    if srcs:
        out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for e in srcs:
            out[e["deployment"]][str(e.get("tier", ""))] += int(e["calls_per_step"])
        return {d: dict(tiers) for d, tiers in out.items()}
    if "calls_per_step" in case:
        dep = str((case.get("source") or {}).get("deployment", ""))
        return {dep: {"": int(case["calls_per_step"])}}
    return {}


def source_problems(
    cases: list[dict[str, Any]], deployments: dict[str, dict[str, Any]]
) -> list[str]:
    """Where a shape says it comes from must hold up: a known deployment of the
    same model, calls per step given, and a tier the deployment reaches. A prefill tier above
    the deployment's limit is allowed only as a raised-limit tier, and only where the
    deployment does not lower its limit on purpose."""
    probs: list[str] = []
    for c in cases:
        cid, model = c.get("id"), (c.get("source") or {}).get("model")
        srcs = case_sources(c)
        if not srcs:
            probs.append(f"{cid}: no source.deployments")
        for e in srcs:
            d = deployments.get(e.get("deployment", ""))
            if d is None:
                probs.append(f"{cid}: unknown deployment {e.get('deployment')!r}")
                continue
            if d["model"] != model:
                probs.append(f"{cid}: deployment {d['id']} is for {d['model']}, not {model}")
            if not isinstance(e.get("calls_per_step"), int) or e["calls_per_step"] < 1:
                probs.append(f"{cid}: {d['id']} gives no calls_per_step")
            tier = e.get("tier")
            if not isinstance(tier, int) or tier < 1:
                probs.append(f"{cid}: {d['id']} gives no tier")
                continue
            if c.get("stage") == "decode":
                if "max_decode_batch" in d and tier > d["max_decode_batch"]:
                    probs.append(f"{cid}: B={tier} above {d['id']}'s {d['max_decode_batch']}")
            elif e.get("raised_prefill"):
                if not d.get("raised_prefill"):
                    probs.append(f"{cid}: {d['id']} keeps its prefill limit, no raised tier")
                elif tier <= d["max_prefill_tokens"]:
                    probs.append(f"{cid}: T={tier} is within {d['id']}'s limit, not raised")
            elif tier > d["max_prefill_tokens"]:
                probs.append(f"{cid}: T={tier} above {d['id']}'s {d['max_prefill_tokens']}")
    return probs
