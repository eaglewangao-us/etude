"""Compute and byte counts -> speed-of-light lower bound and dynamic bottleneck resource.

Torch-free. Peaks are keyed by spec item id ("hbm_copy", "gemm_bf16", ...), in B/s or FLOP/s.
"""

from __future__ import annotations

from typing import Any

from maestro_etude import EtudeError

FLOPS_PEAK_ITEM = {
    "fp32": "fp32_simt",
    "tf32": "gemm_tf32",
    "bf16": "gemm_bf16",
    "fp16": "gemm_fp16",
    "fp8": "gemm_fp8_e4m3",
    "int8": "gemm_int8",
}
MEMORY_PEAK_ITEMS = ("hbm_read", "hbm_write", "hbm_copy")
# A peak the spec run could not measure, and a measured rate that is at most that peak: an
# FP32 term at fp32_fma's rate is at least the true term (kernels/triton_fp32.py).
LOWER_BOUND_ITEM = {"fp32_simt": "fp32_fma"}
# What an FP32 term stands for: FP32 arithmetic off the tensor cores, measured by proxy (a
# matmul without TF32). Not the special function units: exp and rsqrt are not what it measures.
FP32 = "fp32_alu"


def sol_us(
    case: dict[str, Any],
    peaks: dict[str, float],
    *,
    floor_us: float | None = None,
    compute_format: str | None = None,
) -> dict[str, Any]:
    """Roofline time in microseconds from measured peaks, plus the dynamic bottleneck:
    {"sol_us", "bound" (memory / compute), "dynamic_resource" (launch / hbm / tensor_core /
    fp32_alu), "memory_peak_item", "terms", "missing"}. A case whose work lacks a peak has none.

    `compute_format` is the format the implementation declared its arithmetic runs in
    (impls.COMPUTE_FORMATS), for a quantized operator whose implementation computes in
    another format than the checkpoint stores. The FLOPs are the case's either
    way; what changes is the peak they are divided by, so the compute term is named for the
    format that ran. Declaring one for a case whose work spans several formats is refused:
    which of them the declaration replaces would be a guess."""
    terms: dict[str, float] = {}
    missing: list[str] = []
    qr = float(case.get("Q_read_bytes", 0))
    qw = float(case.get("Q_write_bytes", 0))
    q = qr + qw
    mem_item: str | None = None
    if q > 0:
        # The best of read / write / copy: torch's copy does not saturate HBM everywhere
        # (H20-3e: copy 3.83, read and write 4.52 TB/s).
        cands = [(peaks[k], k) for k in MEMORY_PEAK_ITEMS if peaks.get(k)]
        if cands:
            bw, mem_item = max(cands, key=lambda x: x[0])
            mem_terms = [q / bw * 1e6]
            if qr > 0 and peaks.get("hbm_read"):
                mem_terms.append(qr / peaks["hbm_read"] * 1e6)
            if qw > 0 and peaks.get("hbm_write"):
                mem_terms.append(qw / peaks["hbm_write"] * 1e6)
            terms["memory"] = max(mem_terms)
        else:
            missing.append("hbm_copy")
    work = (case.get("W_flops") or {}).items()
    if compute_format is not None and len(work) > 1:
        raise EtudeError(
            f"an implementation declares it computes in {compute_format}, but this case's work "
            f"spans {len(work)} formats ({', '.join(p for p, _ in work)}): which of them the "
            "declaration replaces cannot be decided here. Declare none, and the case's own "
            "formats are used."
        )
    for prec, w in work:
        ran_in = compute_format or prec
        item = FLOPS_PEAK_ITEM.get(ran_in)
        peak = peaks.get(item) if item else None
        if peak:
            terms[f"compute_{ran_in}"] = float(w) / peak * 1e6
        else:
            missing.append(item or f"flops:{ran_in}")
    out: dict[str, Any] = {
        "sol_us": None,
        "bound": None,
        "dynamic_resource": None,
        "memory_peak_item": mem_item,
        "terms": terms,
        "missing": missing,
    }
    if missing or not terms:
        # launch-bound only when there is no work at all; missing peaks leave it unknown
        if floor_us is not None and not terms and not missing:
            out["dynamic_resource"] = "launch"
        return out
    key = max(terms, key=terms.get)  # type: ignore[arg-type]
    sol = terms[key]
    if floor_us is not None and floor_us >= sol:
        dyn = "launch"
    elif key == "memory":
        dyn = "hbm"
    elif key == "compute_fp32":
        dyn = FP32
    else:
        dyn = "tensor_core"
    bound = "memory" if key == "memory" else "compute"
    return out | {"sol_us": sol, "bound": bound, "dynamic_resource": dyn}


def physical_sol_us(case: dict[str, Any], bandwidth_Bps: float | None) -> float | None:
    """The case's bytes at the device's theoretical memory bandwidth: a bound no kernel can
    beat, unlike a measured peak. None without a bandwidth or bytes."""
    q = float(case.get("Q_read_bytes", 0)) + float(case.get("Q_write_bytes", 0))
    return q / bandwidth_Bps * 1e6 if bandwidth_Bps and q > 0 else None


def measured_peaks(
    spec_records: list[dict[str, Any]], model: str
) -> tuple[dict[str, float], dict[str, Any]]:
    """Measured peaks from `etude spec` records of this device model: (peaks, where each came
    from). Peaks of another model are refused: the SOL denominator is the device under test."""
    peaks: dict[str, float] = {}
    sources: dict[str, Any] = {}
    for r in spec_records:
        if r.get("kind") != "spec":
            continue
        if r["device"]["model"] != model:
            raise EtudeError(
                f"{r.get('_source', 'spec file')} was measured on {r['device']['model']}, "
                f"this device is {model}"
            )
        if r.get("value") is not None:
            if r["item"] in peaks and peaks[r["item"]] != r["value"]:
                # which one is the denominator would depend on the order of the lines
                raise EtudeError(
                    f"two measured values of {r['item']} ({peaks[r['item']]:.6g} from run "
                    f"{sources[r['item']]['run_id']}, {r['value']:.6g} from run {r['run_id']}): "
                    "pass the records of one spec run"
                )
            peaks[r["item"]] = r["value"]
            sources[r["item"]] = {"value": r["value"], "unit": r["unit"], "run_id": r["run_id"]}
    return peaks, sources


# ---------------------------------------------------------------- report side

# Measured peaks a report shows, in order: display name, unit, and the divisor to it.
SPEC_ITEMS = (
    ("hbm_read", "显存读带宽", "TB/s", 1e12),
    ("hbm_write", "显存写带宽", "TB/s", 1e12),
    ("hbm_copy", "显存拷贝带宽", "TB/s", 1e12),
    ("l2_read", "L2 读带宽", "TB/s", 1e12),
    ("gemm_bf16", "BF16 矩阵乘算力", "TFLOPS", 1e12),
    ("gemm_fp16", "FP16 矩阵乘算力", "TFLOPS", 1e12),
    ("gemm_fp8_e4m3", "FP8 矩阵乘算力", "TFLOPS", 1e12),
    ("gemm_int8", "INT8 矩阵乘算力", "TFLOPS", 1e12),
    ("gemm_tf32", "TF32 矩阵乘算力", "TFLOPS", 1e12),
    ("fp32_simt", "FP32 非张量核算力", "TFLOPS", 1e12),
    # a rate a kernel reached, so at most the peak: used to bound a missing fp32_simt
    ("fp32_fma", "FP32 FMA 实测下界", "TFLOPS", 1e12),
    # "device to device", not "card to card": on a dual-die card the two devices torch sees
    # sit on the same board, and what this measures is the link between them.
    ("p2p_unidirectional", "设备间单向带宽", "GB/s", 1e9),
)

# The resource a roofline term stands for. A term not listed is a tensor-core precision.
TERM_RESOURCE = {"memory": "hbm", "compute_fp32": FP32}
LAUNCH = "launch"


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def peaks_of(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The measured peaks of one card: the peaks its perf records were computed against,
    plus what only the `etude spec` records have (the device-to-device link). One value per
    item or a ValueError: two spec runs mixed, perf records computed against different
    spec runs, or a spec file that is not the one the bench run read, would each show one
    denominator while the efficiencies were computed against another. Keyed by spec item."""
    out: dict[str, dict[str, Any]] = {}
    where: dict[str, str] = {}

    def put(item: str, value: Any, unit: Any, source: str) -> None:
        v = float(value)
        if item in out and not _same(out[item]["value"], v):
            raise ValueError(
                f"two values of the measured peak {item}: {out[item]['value']:.6g} "
                f"({where[item]}) and {v:.6g} ({source}); the report needs the records of "
                "one spec run, the one the perf records were computed against"
            )
        out.setdefault(item, {"value": v, "unit": unit})
        where.setdefault(item, source)

    for r in records:
        for item, p in ((r.get("roofline") or {}).get("peaks") or {}).items():
            if isinstance(p, dict) and p.get("value") is not None:
                put(item, p["value"], p.get("unit"), r.get("_source", "a perf record"))
    for r in records:
        if r.get("kind") == "spec" and r.get("value") is not None:
            put(r["item"], r["value"], r.get("unit"), r.get("_source", "a spec record"))
    return out


def launch_floor_us(records: list[dict[str, Any]]) -> float | None:
    """The median launch floor the perf records measured: the shortest a single kernel can
    take on this card, so a case whose roofline time is below it is launch-bound."""
    floors = sorted(
        float(f)
        for r in records
        if r.get("kind") == "perf" and (f := (r.get("roofline") or {}).get("launch_floor_us"))
    )
    return floors[len(floors) // 2] if floors else None


def _flops(case: dict[str, Any], prec: str) -> float:
    """The FLOPs a compute term stands for. A term named for a format the case does not list
    is one an implementation declared it computes in (sol_us): the work is the case's, only
    the denominator changed, and a declaration is refused unless the case has a single
    format, so that single entry is the one."""
    w = case.get("W_flops") or {}
    if prec in w:
        return float(w[prec])
    return float(next(iter(w.values()))) if len(w) == 1 else 0.0


def _work(case: dict[str, Any], term: str) -> tuple[float, str]:
    if term == "memory":
        return float(case.get("Q_read_bytes", 0)) + float(case.get("Q_write_bytes", 0)), "B/s"
    return _flops(case, term.partition("_")[2]), "FLOP/s"


def _missing_work(case: dict[str, Any], item: str) -> tuple[float, str]:
    """The work a missing peak would have divided: the bytes for a memory peak, the FLOPs
    of its precision for a compute peak."""
    if item in MEMORY_PEAK_ITEMS:
        return _work(case, "memory")
    prec = next((p for p, i in FLOPS_PEAK_ITEM.items() if i == item), None)
    if prec is None:  # "flops:<precision>" with no peak item at all
        prec = item.partition(":")[2]
    return _flops(case, prec), "FLOP/s"


def unmeasured(rec: dict[str, Any], decided_us: float) -> list[dict[str, Any]]:
    """For each peak a case needs that the spec run did not measure: the value below which
    its term would exceed `decided_us` (the largest measured term, or the launch floor when
    that is larger) and so change what limits the case (`flips_below`, in the peak's unit),
    and the measured lower bound of that peak when there is one (LOWER_BOUND_ITEM).
    `excluded` is true when the lower bound is above the flip value: even at a rate the
    card is known to reach, that resource's term stays below the one that decides."""
    ro = rec.get("roofline") or {}
    peaks = ro.get("peaks") or {}
    out = []
    for item in ro.get("missing") or []:
        work, unit = _missing_work(rec["case"], item)
        flips = work / (decided_us * 1e-6) if decided_us > 0 else float("inf")
        entry: dict[str, Any] = {"item": item, "flips_below": flips, "unit": unit}
        lb_item = LOWER_BOUND_ITEM.get(item)
        lb = (peaks.get(lb_item) or {}).get("value") if lb_item else None
        if lb:
            entry |= {"lower_bound_item": lb_item, "lower_bound": float(lb)}
        entry["excluded"] = work == 0 or bool(lb and float(lb) > flips)
        out.append(entry)
    return out


def efficiency(rec: dict[str, Any], time_us: float | None) -> dict[str, Any] | None:
    """How much of this card's measured peak a case reached:

    {"resource", "term", "efficiency", "achieved", "unit", "certain", "unmeasured"}

    `efficiency` is the case's roofline time on this card divided by the time measured, so 1
    means the kernel ran as fast as the card's own measured peak allows. `achieved` is the
    rate it ran at (B/s or FLOP/s). The resource is the one the roofline time comes from;
    a case whose roofline time is under the launch floor is launch-bound and gets no
    efficiency, because what limits it is starting the kernel, not the hardware's peaks.

    `certain` is false when a peak the case needs was not measured and nothing measured
    rules it out (`unmeasured`: the value it would have to fall below to change the verdict,
    and the lower bound that rules it out where there is one). The resource shown is then
    inferred from the peaks that were measured: an operator's declared dominant resource is
    a description, not evidence, and a ratio between two cards is not split on an inference
    (decompose). None when the record did not time validly or has no roofline terms.
    """
    ro = rec.get("roofline") or {}
    terms = {k: float(v) for k, v in (ro.get("terms") or {}).items() if v}
    if not time_us or not terms:
        return None
    term = max(terms, key=lambda k: terms[k])
    floor = ro.get("launch_floor_us")
    launch = floor is not None and float(floor) >= terms[term]
    missing = unmeasured(rec, max(terms[term], float(floor) if launch else 0.0))
    out = {
        "term": term,
        "resource": TERM_RESOURCE.get(term, "tensor_core"),
        "certain": all(m["excluded"] for m in missing),
        "unmeasured": missing,
        "efficiency": None,
        "achieved": None,
        "unit": None,
    }
    if launch:
        return out | {"resource": LAUNCH}
    work, unit = _work(rec["case"], term)
    return out | {
        "efficiency": terms[term] / time_us,
        "achieved": work / (time_us * 1e-6) if work else None,
        "unit": unit,
    }


def memory_peaks_measured(rec: dict[str, Any]) -> frozenset[str]:
    """The memory peaks (hbm_read / hbm_write / hbm_copy) a perf record's memory term was
    computed from: the measurement method of its bandwidth denominator."""
    peaks = (rec.get("roofline") or {}).get("peaks") or {}
    return frozenset(
        k for k in MEMORY_PEAK_ITEMS if isinstance(peaks.get(k), dict) and peaks[k].get("value")
    )


def decompose(
    base: dict[str, Any], target: dict[str, Any], base_us: float, target_us: float
) -> dict[str, Any] | None:
    """Split a case's time ratio into what the two cards' peaks explain and what the
    implementations do with them: ratio = spec_ratio x efficiency_ratio, where spec_ratio is
    the two roofline times (the same work over each card's own measured peak) and
    efficiency_ratio is the baseline's efficiency over the target's. Both factors above 1
    mean the target is slower for that reason. None unless both cases are bound by the same
    resource, that resource's peak is known on both (`certain`), and neither case is
    launch-bound: a ratio between different resources, or against a card's launch floor,
    does not decompose. Nor does a bandwidth-bound pair whose cards measured different
    memory peaks: H20-3e reads at 4.52 TB/s and copies at 3.83, so a card that ran `etude
    spec --extended` (read) against one that did not (copy only) shifts the spec ratio by
    18%. Which of the measured peaks is the highest may differ between the cards (H20-3e's
    write edges out its read by 0.001 TB/s); that is the same method."""
    be, te = efficiency(base, base_us), efficiency(target, target_us)
    if not be or not te or be["term"] != te["term"]:
        return None
    if be["term"] == "memory" and memory_peaks_measured(base) != memory_peaks_measured(target):
        return None
    if not (be["certain"] and te["certain"]) or LAUNCH in (be["resource"], te["resource"]):
        return None
    bt = float(base["roofline"]["terms"][be["term"]])
    tt = float(target["roofline"]["terms"][te["term"]])
    if not bt or not tt:
        return None
    spec = tt / bt
    return {
        "resource": te["resource"],
        "spec_ratio": spec,
        "efficiency_ratio": (target_us / base_us) / spec,
        "efficiency": te["efficiency"],
        "baseline_efficiency": be["efficiency"],
    }
