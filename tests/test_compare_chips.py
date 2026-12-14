"""Cross-chip comparison (compare_chips) on synthetic records: no torch, no device."""

from __future__ import annotations

import copy
import re

import pytest

from maestro_etude import compare_chips as cc
from maestro_etude.results import DISTRIBUTIONS, impl_stack, precision_verdict

DIMS = {"num_tokens": 16, "hidden_size": 7168}


def perf(
    model,
    case="c1",
    us=10.0,
    recipe="graph_l2flush_diff",
    valid=True,
    dims=DIMS,
    op="rms_norm_bf16",
    stage="decode",
    impl="x",
    stack="nvidia/sglang",
):
    return {
        "kind": "perf",
        "device": {"model": model, "name": f"NVIDIA {model}"},
        "operator": {"id": op},
        "impl": {"name": impl, "stack": stack, "role": "under_test"},
        "case": {"id": case, "dims": dims, "init": {"eps": 1e-5}, "stage": stage},
        "timing": {"recipe": recipe, "device_time_us": {"median": us}},
        "integrity": {"valid": valid},
        "error": None,
    }


def prec(model, case="c1", dist="basic", verdict="pass", op="rms_norm_bf16", stack="nvidia/sglang"):
    return {
        "kind": "precision",
        "device": {"model": model, "name": f"NVIDIA {model}"},
        "operator": {"id": op},
        "impl": {"name": "x", "stack": stack, "role": "under_test"},
        "case": {"id": case, "dims": DIMS, "init": {"eps": 1e-5}},
        "distribution": dist,
        "result": {"verdict": verdict},
    }


def judged(records):
    """The records with every timed case judged on all three distributions and passed,
    unless they judge it already: what a ratio needs before it counts."""
    have = {(r["operator"]["id"], r["case"]["id"]) for r in records if r["kind"] == "precision"}
    out = list(records)
    for r in records:
        key = (r["operator"]["id"], r["case"]["id"])
        if r["kind"] == "perf" and r["impl"]["role"] == "under_test" and key not in have:
            have.add(key)
            out += [
                prec(r["device"]["model"], key[1], d, op=key[0], stack=r["impl"]["stack"])
                for d in DISTRIBUTIONS
            ]
    return out


def run(base, target):
    return cc.compare(cc.load_chip(judged(base)), cc.load_chip(judged(target)))


def test_ratio_is_target_over_baseline():
    out = run([perf("H200", us=10.0)], [perf("H20-3e", us=25.0)])
    (case,) = out["cases"]
    assert case["ratio"] == 2.5 and case["reason"] is None and case["qualified"]
    (group,) = out["groups"]
    assert group["stage"] == "decode" and group["compared"] == 1 and group["median_ratio"] == 2.5


def test_decode_and_prefill_are_summarised_apart(tmp_path):
    """Decode and prefill each get their own median."""
    import json

    from maestro_etude.report.compare import build_compare

    def chip(model, d_us, p_us):
        return [perf(model, case=f"d{i}", us=u, dims={"t": i}) for i, u in enumerate(d_us)] + [
            perf(model, case=f"p{i}", us=u, dims={"t": 100 + i}, stage="prefill")
            for i, u in enumerate(p_us)
        ]

    base, target = chip("H20-3e", [2, 2, 2], [50, 50]), chip("Card-C", [3, 3, 4], [520, 540])
    out = run(base, target)
    by = {g["stage"]: g for g in out["groups"]}
    assert by["decode"]["median_ratio"] == pytest.approx(1.5)
    assert [by["prefill"][k] for k in ("min_ratio", "median_ratio", "max_ratio")] == pytest.approx(
        [10.4, 10.6, 10.8]
    )

    def write(name, recs):
        p = tmp_path / name
        p.write_text(
            "".join(
                json.dumps(dict(r, created_at="2026-12-09T00:00:00+00:00")) + "\n" for r in recs
            )
        )
        return str(p)

    html, _ = build_compare([write("b.jsonl", judged(base))], [[write("t.jsonl", judged(target))]])
    assert "<h3>decode</h3>" in html and "<h3>prefill</h3>" in html
    # each stage keeps its own number, in its own table; nothing merges the two
    section = html.split('<section id="operators">')[1].split("</section>")[0]
    assert re.findall(r"<b>([\d.]+)</b>", section) == ["1.50", "10.60"]
    assert "1.84" not in html


@pytest.mark.parametrize(
    "base,target,reason",
    [
        (
            [perf("H200", recipe="graph_l2flush_diff")],
            [perf("X", recipe="profiler_kernel_sum_l2flush")],
            cc.RECIPE_DIFFERS,
        ),
        ([perf("H200")], [perf("X", valid=False)], cc.TARGET_INVALID),
        ([perf("H200", valid=False)], [perf("X")], cc.BASELINE_INVALID),
        (
            [perf("H200")],
            [perf("X", dims={"num_tokens": 32, "hidden_size": 7168})],
            cc.SHAPE_DIFFERS,
        ),
        ([perf("H200", case="c1")], [perf("X", case="c2")], cc.MISSING_TARGET),
    ],
)
def test_no_ratio_and_the_reason(base, target, reason):
    cases = {c["case"]: c for c in run(base, target)["cases"]}
    assert all(c["ratio"] is None for c in cases.values())
    assert reason in {c["reason"] for c in cases.values()}


def test_an_errored_record_is_not_compared():
    t = perf("X")
    t["error"] = "out of memory"
    (case,) = run([perf("H200")], [t])["cases"]
    assert case["ratio"] is None and case["reason"] == cc.TARGET_INVALID


def test_one_chip_is_one_model():
    with pytest.raises(ValueError, match="one device model"):
        cc.load_chip([perf("H20"), perf("H20-3e", case="c2")])


def test_duplicate_records_are_refused_not_picked():
    with pytest.raises(ValueError, match="two perf records"):
        cc.load_chip([perf("H200"), perf("H200", us=11.0)])
    with pytest.raises(ValueError, match="two precision records"):
        cc.load_chip([prec("H200"), prec("H200")])


def test_precision_verdict_over_distributions():
    recs = [
        prec("X", dist="basic"),
        prec("X", dist="outlier", verdict="fail"),
        prec("X", dist="boundary"),
    ]
    assert precision_verdict(recs) == "fail"
    assert precision_verdict(recs[:1]) == "partial"  # basic alone is a third of the case
    assert precision_verdict([recs[0], recs[2], prec("X", dist="outlier")]) == "pass"
    assert precision_verdict(None) is None


@pytest.mark.parametrize("verdict", [None, "", "passed", "PASS"])
def test_a_verdict_that_is_not_one_counts_as_an_error(verdict):
    """A record that cannot say what it found does not say the case passed."""
    recs = [prec("X", dist=d) for d in DISTRIBUTIONS]
    recs[1]["result"]["verdict"] = verdict
    assert precision_verdict(recs) == "error"
    del recs[1]["result"]["verdict"]
    assert precision_verdict(recs) == "error"


def _raw(base, target):
    """No precision added: the records as given."""
    return cc.compare(cc.load_chip(base), cc.load_chip(target))


@pytest.mark.parametrize(
    "target_prec,status",
    [
        ([], cc.NOT_JUDGED),
        ([prec("X", dist="basic")], "partial"),
        (
            [
                prec("X", dist=d, verdict="fail" if d == "boundary" else "pass")
                for d in DISTRIBUTIONS
            ],
            "fail",
        ),
        (
            [prec("X", dist=d, verdict="error" if d == "basic" else "pass") for d in DISTRIBUTIONS],
            "error",
        ),
    ],
)
def test_a_case_counts_only_when_both_sides_passed_every_distribution(target_prec, status):
    """A faster wrong answer is not a speed-up: the ratio stays, as a diagnostic, and no
    median or count includes it."""
    base = [perf("H200", us=10.0), *(prec("H200", dist=d) for d in DISTRIBUTIONS)]
    out = _raw(base, [perf("X", us=25.0), *target_prec])
    (case,) = out["cases"]
    assert case["ratio"] == 2.5 and not case["qualified"]
    assert case["reason"] == cc.PRECISION
    assert case["precision"] == {"baseline": "pass", "target": status}
    assert case["spec_ratio"] is None
    (group,) = out["groups"]
    assert group["cases"] == group["timed"] == 1
    assert group["compared"] == 0 and group["median_ratio"] is None
    assert group["excluded"] == {cc.PRECISION: 1}


def test_a_verdict_on_another_file_than_the_one_timed_does_not_qualify():
    """Precision judged one version of the implementation, perf timed another."""
    t = perf("X", us=25.0)
    t["impl"]["sha256"] = "b" * 64
    t_prec = [prec("X", dist=d) for d in DISTRIBUTIONS]
    for r in t_prec:
        r["impl"]["sha256"] = "a" * 64
    base = [perf("H200", us=10.0), *(prec("H200", dist=d) for d in DISTRIBUTIONS)]
    (case,) = _raw(base, [t, *t_prec])["cases"]
    assert case["precision"]["target"] == cc.OTHER_IMPL and not case["qualified"]


def test_a_group_counts_how_far_each_case_got():
    """Cases, timed on both sides, qualified, decomposed: the denominators a reader needs to
    know what part of the shapes a median speaks for."""
    base = judged([perf("H200", case=f"c{i}", us=10.0) for i in range(4)])
    target = [perf("X", case="c0", us=20.0), perf("X", case="c1", us=30.0)]
    target += [perf("X", case="c2", valid=False), perf("X", case="c3", us=40.0)]
    target = judged(target[:3]) + [target[3], prec("X", case="c3", verdict="fail")]
    (group,) = _raw(base, target)["groups"]
    assert (group["cases"], group["timed"], group["compared"]) == (4, 3, 2)
    assert group["median_ratio"] == pytest.approx(2.5)
    assert group["excluded"] == {cc.TARGET_INVALID: 1, cc.PRECISION: 1}


def test_a_different_reference_is_a_different_computation():
    b, t = perf("H200"), perf("X")
    b["operator"]["files_sha256"] = {"reference.py": "a" * 64}
    t["operator"]["files_sha256"] = {"reference.py": "c" * 64}
    (case,) = run([b], [t])["cases"]
    assert case["ratio"] is None and case["reason"] == cc.SEMANTICS_DIFFERS
    t["operator"]["files_sha256"] = {"reference.py": "a" * 64, "inputs.py": "d" * 64}
    (case,) = run([b], [t])["cases"]
    assert case["ratio"] is not None  # another input generator computes the same thing


def test_work_counted_differently_keeps_the_ratio_but_not_its_split():
    """Work counted differently on one side keeps the time ratio and refuses its split: the
    split needs one count of the work."""
    base = timed("H20-3e", 72.0, 59.3)
    target = timed("Card-B", 300.0, 144.9)
    base["case"]["Q_read_bytes"] = 1 << 20
    target["case"]["Q_read_bytes"] = 2 << 20
    (case,) = run([base], [target])["cases"]
    assert case["qualified"] and case["ratio"] == pytest.approx(300.0 / 72.0)
    assert case["spec_ratio"] is None and case["split_refused"] == cc.WORKLOAD_DIFFERS


def test_controls_are_ignored():
    ctl = copy.deepcopy(perf("X", us=0.01))
    ctl["impl"]["role"] = "negative_control"
    (case,) = run([perf("H200")], [perf("X", us=20.0), ctl])["cases"]
    assert case["ratio"] == 2.0


def test_report_explains_a_missing_ratio(tmp_path):
    import json

    from maestro_etude.report.compare import NO_RATIO, build_compare

    def write(name, recs):
        p = tmp_path / name
        p.write_text(
            "".join(
                json.dumps(dict(r, created_at="2026-12-09T00:00:00+00:00")) + "\n" for r in recs
            )
        )
        return str(p)

    target = write("t.jsonl", [perf("H20-3e", recipe="profiler_kernel_sum_l2flush")])
    html, _ = build_compare([write("b.jsonl", [perf("H200")])], [[target]])
    assert NO_RATIO[cc.RECIPE_DIFFERS] in html
    assert "NVIDIA H200（型号 H200）" in html  # the reference's conditions are stated too
    assert "参照 b.jsonl" in html


def test_a_baseline_is_named_by_chip_and_code_path():
    """The same chip runs its frameworks at different speeds, so a ratio means nothing
    without the baseline's code path: H20's vLLM kernel is ~1.2x its own SGLang kernel."""
    base = cc.load_chip([perf("H20-3e", impl="sglang/sgl_kernel.rmsnorm")])
    target = cc.load_chip([perf("Card-B", impl="metax/sglang.rmsnorm", stack="metax/sglang")])
    assert cc.compare(base, target)["baseline"] == "NVIDIA H20-3e · nvidia/sglang"
    assert cc.compare(base, target)["target"] == "NVIDIA Card-B · metax/sglang"


def test_one_code_path_covers_many_operators():
    """Every operator has its own implementation file and name; one chip's run of one code
    path covers them all, and is compared operator by operator."""
    ops = [
        ("rms_norm_bf16", "sgl_kernel.rmsnorm"),
        ("silu_and_mul_bf16", "sgl_kernel.silu_and_mul"),
    ]
    base = cc.load_chip([perf("H20-3e", op=op, impl=name, us=2.0) for op, name in ops])
    target = cc.load_chip(
        [
            perf("Card-B", op=op, impl=f"metax/{name}", stack="metax/sglang", us=3.0)
            for op, name in ops
        ]
    )
    out = cc.compare(base, target)
    assert [c["ratio"] for c in out["cases"]] == [1.5, 1.5]
    assert [g["operator"] for g in out["groups"]] == ["rms_norm_bf16", "silu_and_mul_bf16"]


def test_one_chip_cannot_mix_code_paths():
    """Two code paths on one chip would make "the baseline" ambiguous per case."""
    with pytest.raises(ValueError, match="one code path"):
        cc.load_chip(
            [perf("H20-3e", stack="nvidia/vllm"), perf("H20-3e", case="c2", stack="nvidia/sglang")]
        )


def test_a_renamed_code_path_reads_under_its_current_name():
    """rms_norm measured on impls/nvidia/vllm-eager before the directory became
    impls/nvidia/vllm is the same code path as gemm measured there after: one chip."""
    old = perf("H20-3e", stack="nvidia/vllm-eager")
    new = perf("H20-3e", case="c2", stack="nvidia/vllm")
    assert impl_stack(old) == "nvidia/vllm"
    assert cc.load_chip([old, new]).label.endswith("· nvidia/vllm")


def test_records_from_before_the_code_path_was_recorded_get_it_from_the_file():
    """Older results (the H20 baselines among them) carry no impl.stack."""
    old = perf("H20-3e", impl="sglang/sgl_kernel.rmsnorm")
    del old["impl"]["stack"]
    old["impl"]["repo_path"] = "impls/nvidia/sglang/rms_norm_bf16.py"
    assert impl_stack(old) == "nvidia/sglang"
    del old["impl"]["repo_path"]
    old["impl"]["path"] = "/home/someone/kernels/rms_norm_bf16.py"
    assert impl_stack(old) == "kernels"
    del old["impl"]["path"]
    assert impl_stack(old) == "sglang/sgl_kernel.rmsnorm"


def timed(
    model,
    us,
    term_us,
    *,
    key="memory",
    missing=(),
    floor=1.1,
    case="c1",
    mem=("hbm_read",),
    fp32_flops=0,
):
    """A perf record whose roofline time on its own card is `term_us`: the same work over
    that card's measured peak. Two such records decompose their ratio."""
    r = perf(model, case=case, us=us)
    if fp32_flops:  # FP32 work whose peak may be missing
        r["case"]["W_flops"] = {"fp32": fp32_flops}
    r["roofline"] = {
        "terms": {key: term_us},
        "missing": list(missing),
        "launch_floor_us": floor,
        "memory_peak_item": mem[0],
        "peaks": {m: {"value": 4.52e12, "unit": "B/s"} for m in mem},
    }
    return r


def test_a_ratio_splits_into_the_cards_peaks_and_the_implementations():
    """Card-B against H20-3e, bandwidth-bound: 2.44x of the gap is the cards' bandwidth, the
    rest is what each implementation reaches of its own card."""
    out = run([timed("H20-3e", 72.0, 59.3)], [timed("Card-B", 300.0, 144.9)])
    (case,) = out["cases"]
    assert case["ratio"] == pytest.approx(300.0 / 72.0)
    assert case["spec_ratio"] == pytest.approx(144.9 / 59.3)
    assert case["resource"] == "hbm"
    # the two factors multiply back to the ratio: that is what makes the split readable
    assert case["spec_ratio"] * case["efficiency_ratio"] == pytest.approx(case["ratio"])
    (group,) = out["groups"]
    assert group["decomposed"] == 1 and list(group["splits"]) == ["hbm"]
    assert group["splits"]["hbm"]["median_spec_ratio"] == pytest.approx(144.9 / 59.3)


def test_the_same_memory_peaks_decompose_whichever_is_highest():
    """Both cards measured read, write and copy; on one the write peak edges out the read
    (H20-3e: 4.520 against 4.519 TB/s). The method is the same, so the ratio splits."""
    mem = ("hbm_read", "hbm_write", "hbm_copy")
    base = timed("H20-3e", 72.0, 59.3, mem=mem)
    base["roofline"]["memory_peak_item"] = "hbm_write"
    (case,) = run([base], [timed("Card-B", 300.0, 144.9, mem=mem)])["cases"]
    assert case["spec_ratio"] == pytest.approx(144.9 / 59.3)


def test_a_group_keeps_bandwidth_and_compute_ratios_apart():
    """One operator, one stage, some cases bandwidth-bound and some compute-bound on both
    cards: the ratio of bandwidths (2.44) and the ratio of compute peaks (0.59) each get
    their own median, never one median over both."""
    bf16 = "compute_bf16"  # gitleaks:allow (a roofline term)
    base = [
        timed("H20-3e", 72.0, 59.3, case="c1"),
        timed("H20-3e", 100.0, 98.0, key=bf16, case="c2"),
    ]
    target = [
        timed("Card-B", 300.0, 144.9, case="c1"),
        timed("Card-B", 66.0, 57.5, key=bf16, case="c2"),
    ]
    (group,) = run(base, target)["groups"]
    assert group["decomposed"] == 2
    assert group["splits"]["hbm"]["median_spec_ratio"] == pytest.approx(144.9 / 59.3)
    assert group["splits"]["tensor_core"]["median_spec_ratio"] == pytest.approx(57.5 / 98.0)


@pytest.mark.parametrize(
    "base,target,why",
    [
        (
            timed("H20-3e", 72.0, 59.3),
            timed("Card-B", 300.0, 144.9, key="compute_bf16"),  # gitleaks:allow (a roofline term)
            "bound by different resources: one ratio of peaks does not cover both",
        ),
        (
            timed("H20-3e", 3.0, 0.12),
            timed("Card-B", 5.0, 0.3),
            "both under their launch floor: what limits them is starting the kernel",
        ),
        (
            timed("H20-3e", 72.0, 59.3, fp32_flops=1e8),
            timed("Card-B", 300.0, 144.9, missing=["fp32_simt"], fp32_flops=1e8),
            "a peak the target's spec run missed: its bottleneck is undecided",
        ),
        (
            timed("H20-3e", 72.0, 59.3, mem=("hbm_read", "hbm_copy")),
            timed("Card-B", 300.0, 144.9, mem=("hbm_copy",)),
            "memory peaks measured two ways: read and copy differ by 18% on H20-3e",
        ),
    ],
)
def test_a_ratio_that_does_not_decompose_carries_no_factors(base, target, why):
    (case,) = run([base], [target])["cases"]
    assert case["ratio"] is not None, why
    assert case["spec_ratio"] is None and case["efficiency_ratio"] is None, why
    assert (case["split_refused"] == cc.INFERRED) is ("missed" in why), why


def test_a_format_declared_on_one_side_only_is_not_a_different_format():
    """An implementation computing in the case's own format declares nothing (impls.Impl),
    one that spells the same format out declares it. Reading the declaration alone would
    make those two sides differ and refuse a split both are entitled to; a case with one
    format in its work says what the silence means."""
    base, target = timed("H20-3e", 72.0, 59.3), timed("Card-B", 300.0, 144.9)
    for r in (base, target):
        r["case"]["W_flops"] = {"fp8": 1 << 30}
    base["impl"]["compute_format"] = "fp8"  # the other side declares nothing
    (case,) = run([base], [target])["cases"]
    assert case["split_refused"] is None
    assert case["spec_ratio"] == pytest.approx(144.9 / 59.3)
    # a side that really computes in another format still refuses the split
    target["impl"]["compute_format"] = "bf16"
    (case,) = run([base], [target])["cases"]
    assert case["ratio"] == pytest.approx(300.0 / 72.0)
    assert case["spec_ratio"] is None and case["split_refused"] == cc.FORMAT_DIFFERS
