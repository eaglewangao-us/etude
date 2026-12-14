"""Report generation from synthetic records (no torch, no device)."""

import copy
import json
import re

import pytest

from maestro_etude.report.compare import build_compare
from maestro_etude.report.html import SECTIONS, build_report

BASE = {
    "schema_version": "etude.result.v0",
    "run_id": "r1",
    "created_at": "2026-12-09T08:00:00+00:00",
    "etude_version": "0.1.0.dev0",
    "harness_sha256": "0" * 64,
    "backend": "cuda",
    "device": {
        "vendor": "NVIDIA",
        "name": "NVIDIA H20-3e",
        "model": "H20-3e",
        "l2_bytes": 62914560,
        "memory_bus_width_bits": 6016,
        "memory_clock_mhz": 3201.0,
        "memory_attr_source": "cuDeviceGetAttribute",
        "memory_bandwidth_computed_Bps": 4.814e12,
    },
    "software": {"python": "3.12", "torch": "2.14.1", "packages": {}},
    "host": {"hostname": "secret-host-022", "user": "infra", "cwd": "/home/infra/x"},
    "exclusivity": {"evidence": True, "other_processes_seen": False},
    "telemetry": {"available": False},
    "clocks_locked": False,
}
OP = {
    "id": "rms_norm_bf16",
    "sha256": "1" * 64,
    "display_name": "RMSNorm",
    "precision_class": "reduction",
    "dominant_resource": "hbm",
    "dtype": "bf16",
    "models": ["kimik3"],
    "semantics_sources": [],
}
CASE = {
    "id": "kimik3-decode-t16",
    "source": {"model": "kimik3", "deployment": "H200 x16"},
    "stage": "decode",
    "dims": {"num_tokens": 16, "hidden_size": 7168},
    "init": {"eps": 1e-5},
    "calls_per_step": 1,
    "cost_sharing": "per_call",
    "W_flops": {"fp32": 458752},
    "Q_read_bytes": 243712,
    "Q_write_bytes": 229376,
}
# What `etude bench` records per case: the roofline time per resource, the peaks it divided
# by, and the launch floor it measured. This decode case's roofline time is under the floor,
# so starting the kernel is what limits it (as on a real card).
ROOFLINE = {
    "sol_us": 0.12,
    "bound": "memory",
    "dynamic_resource": "launch",
    "memory_peak_item": "hbm_read",
    "terms": {"memory": 0.12, "compute_fp32": 0.01},
    "missing": [],
    "peaks": {
        "hbm_read": {"value": 4.52e12, "unit": "B/s"},
        "gemm_bf16": {"value": 1.4e14, "unit": "FLOP/s"},
    },
    "launch_floor_us": 1.1,
    "peak_source": "measured",
}

IMPL = {
    "name": "sglang/sgl_kernel.rmsnorm",
    "role": "under_test",
    "state": "native",
    "note": "n",
    "public": True,
    "repo_path": "impls/nvidia/sglang/rms_norm_bf16.py",
    "sha256": "2" * 64,
}


def rec(kind, **kw):
    r = copy.deepcopy(BASE)
    r["kind"] = kind
    r.update(kw)
    return r


def records(shape_public=True, impl_public=True):
    ss = {
        "name": "public" if shape_public else "vendor-x",
        "public": shape_public,
        "sha256": "3" * 64,
        "path": "/Users/someone/etude/operators/rms_norm_bf16/shapes.json",
    }
    impl = dict(IMPL, public=impl_public)
    spec = rec(
        "spec",
        item="hbm_read",
        unit="B/s",
        status="measured",
        value=4.52e12,
        computed={"value": 4.814e12},
        achieved_over_computed=0.9389,
    )
    prec = rec(
        "precision",
        operator=OP,
        shape_set=ss,
        impl=impl,
        case=CASE,
        distribution="basic",
        precision_class="reduction",
        k=2.0,
        standard="etude reduction standard v1 (relative error, thresholds by output dtype)",
        result={"verdict": "pass", "ratio": 0.4, "outputs": [{"mere": 1e-3, "mare": 4e-3}]},
    )
    perf = rec(
        "perf",
        operator=OP,
        shape_set=ss,
        impl=impl,
        case=CASE,
        timing={
            "device_time_us": {"median": 3.1, "p25": 3.0, "p75": 3.2, "median_ci95": [3.0, 3.2]},
            "host_latency_us": {"median": 25.0},
        },
        roofline=dict(ROOFLINE),
        derived={
            "sol_attainment": 0.35,
            "launch_share": 0.35,
            "per_step_us": 3.1,
            "achieved_bandwidth_Bps": 1.5e11,
        },
        integrity={
            "valid": True,
            "checks": {"replay_matches_eager": True, "input_responsive": True, "physical": {}},
            "problems": [],
        },
        error=None,
    )
    # every case is judged on all three distributions; the other two at the end, so the
    # tests that edit records()[1] and [2] keep editing the basic precision record and the perf
    others = [dict(copy.deepcopy(prec), distribution=d) for d in ("outlier", "boundary")]
    return [spec, prec, perf, *others]


def write(tmp_path, recs):
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return str(p)


def section(html, sid):
    m = re.search(rf'<section id="{sid}">(.*?)</section>', html, re.S)
    assert m, sid
    return m.group(1)


def operator_records(op_id, category, time_us=3.1, verdict="pass", valid=True):
    """records() for another operator, in another category, with its own result and, as in
    the repository, its own implementation file and name on the same code path."""
    out = []
    for r in records()[1:]:
        r["operator"] = dict(OP, id=op_id, model_slot=f"{category}.x")
        r["impl"] = dict(
            r["impl"],
            name=f"sglang/sgl_kernel.{op_id}",
            repo_path=f"impls/nvidia/sglang/{op_id}.py",
        )
        if r["kind"] == "precision":
            r["result"] = dict(
                r["result"], verdict=verdict, ratio=0.4 if verdict == "pass" else 2.5
            )
        else:
            r["timing"]["device_time_us"]["median"] = time_us
            if not valid:
                r["integrity"] = {
                    "valid": False,
                    "checks": {},
                    "problems": ["output did not change"],
                }
        out.append(r)
    return out


def test_five_fixed_sections_answering_correct_and_fast(tmp_path):
    html, _ = build_report([write(tmp_path, records())])
    ids = re.findall(r'<section id="([a-z_]+)"', html)
    assert (
        ids
        == [s for s, _ in SECTIONS]
        == ["conclusion", "specs", "operators", "details", "conditions"]
    )
    assert "<b>1 / 1</b> 个算子的全部用例通过" in html
    assert "<b>1 / 1</b> 个算子的全部用例测得有效的耗时" in html
    assert "3.100" in html  # the time per call
    for absent in ("SOL", "达成率", "主机含开销延迟", "IQR", "95%"):
        assert absent not in html, absent
    assert "secret-host-022" in html  # the internal version keeps the host


def test_96_operators_read_at_two_levels(tmp_path):
    """The conclusion names only what needs looking into; the table has one row per
    operator, grouped by category; every operator's cases are folded away."""
    cats = ["norm", "moe", "attention", "gemm"]
    recs = []
    for i in range(96):
        op = f"op{i:02d}"
        recs += operator_records(
            op, cats[i % 4], verdict="fail" if i in (3, 50) else "pass", valid=i != 70
        )
    html, _ = build_report([write(tmp_path, recs)])
    conclusion, table, details = (section(html, s) for s in ("conclusion", "operators", "details"))
    assert "测了 <b>96</b> 个算子" in conclusion
    assert "<b>94 / 96</b> 个算子的全部用例通过" in conclusion
    assert "<b>95 / 96</b> 个算子的全部用例测得有效的耗时" in conclusion
    # in the table's order: op50 is attention, op03 gemm
    assert re.findall(r'href="#op-(\w+)"', conclusion) == ["op50", "op03", "op70"]
    rows = re.findall(r'<tr><td class="id"><a href="#op-(\w+)"', table)
    assert len(rows) == 96
    groups = re.findall(r'<tr class="group"><td[^>]*>(\w+)</td>', table)
    assert groups == sorted(cats)  # each category once, in a fixed order
    assert rows[:3] == ["op02", "op06", "op10"]  # attention first, then by id
    assert details.count('<details class="op"') == 96 and " open" not in details
    assert "精度 1 个用例不过" in table and "性能 1 个用例无效" in table


def compare(tmp_path, ref, *others, **kw):
    """The comparison report of `others` against `ref`, each a list of records."""
    return build_compare(
        [write(tmp_path / "ref", ref)],
        [[write(tmp_path / f"vs{i}", o)] for i, o in enumerate(others)],
        **kw,
    )[0]


def after(html, sid, key):
    """The table cells of a section after a conclusion line's key."""
    return re.findall(r"<td[^>]*>(.*?)</td>", section(html, sid).split(key)[1])


def test_compare_counts_operators_per_band_and_names_the_furthest(tmp_path):
    target = []
    base = []
    for op, t, b in [("faster_op", 1.0, 2.0), ("par_op", 2.0, 2.05), ("slower_op", 6.0, 2.0)]:
        target += operator_records(op, "norm", time_us=t)
        base += operator_records(op, "norm", time_us=b)
    target += operator_records("new_op", "norm")  # the reference does not have it
    html = compare(tmp_path, base, target)
    # the same card and code path twice: the second is numbered, so each column has a name
    label = "NVIDIA H20-3e · nvidia/sglang（2）"
    assert after(html, "conclusion", "快慢")[:6] == [label, "decode", "1", "1", "1", "1"]
    conclusion = section(html, "conclusion")
    assert "slower_op</a> 3.00" in conclusion and "faster_op</a> 0.50" in conclusion
    assert "par_op" not in conclusion  # on par is counted, not named
    assert "无法比较" in section(html, "operators")
    # one code path, one implementation per operator: named by the path, the files folded
    assert "参照 <b>NVIDIA H20-3e · nvidia/sglang</b>" in html
    conditions = section(html, "conditions")
    assert "代码路径 <b>nvidia/sglang</b>" in conditions
    assert "各算子的实现（4 个）" in conditions and "sglang/sgl_kernel.slower_op" in conditions


def _staged(case_id, stage, rows, raised, time_us):
    """A precision and a perf record of one case, from deployments that do or do not reach
    it only by raising the prefill limit."""
    out = []
    for r in records()[1:]:
        r = copy.deepcopy(r)
        r["case"] = dict(
            CASE,
            id=case_id,
            stage=stage,
            dims={"num_tokens": rows, "hidden_size": 7168},
            source={
                "model": "kimik3",
                "deployments": [{"deployment": d, "raised_prefill": raised} for d in ("a", "b")],
            },
        )
        if r["kind"] == "perf":
            r["timing"]["device_time_us"]["median"] = time_us
        out.append(r)
    return out


def test_prefill_tiers_reached_only_by_raising_the_limit_are_summarised_apart(tmp_path):
    def run(scale):
        return [
            *_staged("kimik3-decode-t16", "decode", 16, False, 3.0 * scale),
            *_staged("kimik3-prefill-t8192", "prefill", 8192, False, 100.0 * scale),
            *_staged("kimik3-prefill-t32768", "prefill", 32768, True, 400.0 * scale),
        ]

    html = compare(tmp_path, run(1.0), run(2.0))
    speed = section(html, "conclusion").split("快慢")[1].split("</table>")[0]
    stages = re.findall(r"<tr><td[^>]*>[^<]*</td><td[^>]*>([^<]*)</td>", speed)
    assert stages == ["decode", "prefill", "prefill（调大上限）"]
    assert "<h3>prefill（调大上限）</h3>" in section(html, "operators")


def test_a_prefill_case_a_default_deployment_runs_stays_with_the_default():
    from maestro_etude.results import RAISED_PREFILL, summary_stage

    deps = [{"raised_prefill": True}, {"raised_prefill": False}]
    assert summary_stage({"stage": "prefill", "source": {"deployments": deps}}) == "prefill"
    assert summary_stage({"stage": "prefill", "source": {"deployments": deps[:1]}}) == (
        RAISED_PREFILL
    )
    assert summary_stage({"stage": "decode", "source": {"deployments": deps[:1]}}) == "decode"
    assert summary_stage({"stage": "prefill"}) == "prefill"


def test_operators_in_the_repo_but_not_in_the_results_are_named(tmp_path):
    html, _ = build_report([write(tmp_path, operator_records("some_other_op", "moe"))])
    conclusion = section(html, "conclusion")
    assert "这次结果里没有的算子" in conclusion and "rms_norm_bf16" in conclusion


def test_public_strips_internal_details(tmp_path):
    html, _ = build_report([write(tmp_path, records())], public=True)
    assert "secret-host-022" not in html and "/Users/someone" not in html


@pytest.mark.parametrize(
    "kw,needle", [({"shape_public": False}, "public set"), ({"impl_public": False}, "reproduce")]
)
def test_public_refuses(tmp_path, kw, needle):
    with pytest.raises(ValueError, match=needle):
        build_report([write(tmp_path, records(**kw))], public=True)


def test_public_refuses_without_exclusivity(tmp_path):
    recs = records()
    recs[2]["exclusivity"] = {"evidence": True, "other_processes_seen": True}
    with pytest.raises(ValueError, match="other compute processes"):
        build_report([write(tmp_path, recs)], public=True)


@pytest.mark.parametrize(
    "software,refused",
    [
        ({"in_container": True, "container_image": None}, True),
        ({"in_container": True, "container_image": "vendor/image:1"}, False),
        ({"in_container": False, "container_image": None}, False),  # bare metal
        ({}, False),  # recorded before etude told containers apart
    ],
)
def test_public_needs_the_image_of_a_containerized_run(tmp_path, software, refused):
    recs = records()
    for r in recs:
        r["software"] = software
    if refused:
        with pytest.raises(ValueError, match="image was not given"):
            build_report([write(tmp_path, recs)], public=True)
    else:
        build_report([write(tmp_path, recs)], public=True)


@pytest.mark.parametrize(
    "recipes,has_graph,has_profiler",
    [
        (["graph_l2flush_diff"], True, False),
        (["profiler_kernel_sum_l2flush"], False, True),
        (["graph_l2flush_diff", "profiler_kernel_sum_l2flush"], True, True),
    ],
)
def test_timing_method_follows_the_recipe(tmp_path, recipes, has_graph, has_profiler):
    recs = records()
    perf = recs.pop(2)
    for i, name in enumerate(recipes):
        p = copy.deepcopy(perf)
        p["timing"]["recipe"] = name
        p["case"] = dict(p["case"], id=f"case-{i}")
        recs.append(p)
    html, _ = build_report([write(tmp_path, recs)])
    assert ("两者之差除以 U" in html) is has_graph
    assert ("相邻两次清空之间" in html) is has_profiler


def test_invalid_case_shows_why_not_a_number(tmp_path):
    recs = records()
    recs[2]["integrity"] = {
        "valid": False,
        "checks": {},
        "problems": ["output did not change under any input perturbation"],
    }
    html, _ = build_report([write(tmp_path, recs)])
    assert "无效：output did not change" in html
    assert "<b>0 / 1</b> 个算子的全部用例测得有效" in html and "有无效用例的算子" in html


def test_public_comparison_gates_every_result(tmp_path):
    other = records()
    for r in other:
        r["exclusivity"] = {"evidence": True, "other_processes_seen": True}
    with pytest.raises(ValueError, match="other compute processes"):
        compare(tmp_path, records(), other, public=True)


@pytest.mark.parametrize("physical_sol_us,checked", [(1.2, True), (None, False)])
def test_bandwidth_guard_is_claimed_only_when_it_ran(tmp_path, physical_sol_us, checked):
    recs = records()
    recs[2]["integrity"]["checks"]["physical"] = {
        "physical_sol_us": physical_sol_us,
        "launch_floor_us": 2.0,
    }
    html, _ = build_report([write(tmp_path, recs)])
    assert ("也不快于按理论显存带宽算出的下限" in html) is checked
    assert ("没有做带宽下限检查" in html) is not checked


def test_software_merges_every_record_and_flags_mixed_environments(tmp_path):
    recs = records()
    recs[1]["software"] = {
        "torch": "2.14.1",
        "container_image": "img:1",
        "packages": {"a": "1", "b": "2"},
    }
    recs[2]["software"] = {
        "torch": "2.14.1",
        "container_image": "img:1",
        "packages": {"a": "1", "c": "3"},
    }
    html, _ = build_report([write(tmp_path, recs)])
    conditions = section(html, "conditions")
    assert "加载的第三方包（3 个）" in conditions and "c 3" in conditions
    assert "不同的环境" not in conditions
    recs[2]["software"]["packages"]["a"] = "2"
    html, _ = build_report([write(tmp_path, recs)])
    conditions = section(html, "conditions")
    assert "这些结果来自不同的环境（版本不一的包：a）" in conditions
    assert '<span class="warn">1 / 2</span>' in conditions


@pytest.mark.parametrize(
    "change,needle",
    [
        (lambda recs: recs.append(copy.deepcopy(recs[2])), "two perf records"),
        (
            lambda recs: recs[2]["device"].update(model="H200", name="NVIDIA H200"),
            "one device model",
        ),
    ],
)
def test_ambiguous_input_is_refused_with_or_without_a_baseline(tmp_path, change, needle):
    """Duplicates or two device models in one report: the baseline path refused them, the
    single-card path silently kept one; now both refuse."""
    recs = records()
    change(recs)
    with pytest.raises(ValueError, match=needle):
        build_report([write(tmp_path, recs)])


def test_the_command_tells_a_publish_refusal_from_unreadable_input(tmp_path, capsys):
    from maestro_etude.cli import main

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"kind": "perf"}\nnot json\n')
    assert main(["report", "html", str(bad), "--out", str(tmp_path / "r.html")]) == 2
    err = capsys.readouterr().err
    assert "bad.jsonl:2" in err and "refused" not in err
    unpublishable = records(shape_public=False)
    assert (
        main(
            [
                "report",
                "html",
                write(tmp_path, unpublishable),
                "--public",
                "--out",
                str(tmp_path / "r.html"),
            ]
        )
        == 2
    )
    assert "refused" in capsys.readouterr().err


def test_each_case_shows_the_errors_behind_its_verdict(tmp_path):
    """Per case, the largest over its three inputs of the error ratio (how far from passing
    outright), MERE and MARE; the operator row, its largest ratio."""
    recs = records()[:3]  # this test writes the case's three distributions itself
    prec = recs[1]
    other_case = dict(CASE, id="kimik3-decode-t64", dims={"num_tokens": 64, "hidden_size": 7168})
    recs.append(dict(copy.deepcopy(recs[2]), case=other_case))
    for dist, ratio, mere, mare in (
        ("basic", 0.21, 2.1e-3, 0.0078),
        ("outlier", 0.62, 3.4e-3, 0.031),
        ("boundary", 0.18, 0.0, 0.0),
    ):
        r = copy.deepcopy(prec)
        r["distribution"] = dist
        r["result"] = {
            "verdict": "pass",
            "ratio": ratio,
            "outputs": [{"mere": mere, "mare": mare}],
        }
        recs.append(r)
    recs.remove(prec)
    html, _ = build_report([write(tmp_path, recs)])
    details, table, conclusion = (section(html, s) for s in ("details", "operators", "conclusion"))

    def cells(case):
        row = re.search(rf'<tr><td class="id">{case}</td>(.*?)</tr>', details).group(1)
        return [re.sub(r"<[^>]+>", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row)]

    assert cells("kimik3-decode-t16") == [
        "16 × 7168",
        "过",
        "0.62",
        "3.4e-3",
        "3.1e-2",
        "3.100",
        "kernel 下发绑定",
    ]
    assert cells("kimik3-decode-t64") == [
        "64 × 7168",
        "未测精度",
        "—",
        "—",
        "—",
        "3.100",
        "kernel 下发绑定",
    ]
    assert '<td class="n">0.62</td>' in table
    assert "0.62" not in conclusion  # it names only what needs looking into
    assert "设备时间" not in html and "耗时 µs" in html
    assert "MERE" in details and "统计相对误差" in section(html, "conditions")
    assert "旧口径" not in html


def test_an_operator_judged_against_a_baseline_ruler_names_the_ruler(tmp_path):
    recs = records()
    recs[1] |= {
        "same_precision_device": "baseline",
        "baseline": {
            "device": "H20-3e",
            "impl": "sglang/UnquantizedLinearMethod",
            "torch": "2.14.1+cu130",
            "created_at": "2026-12-11T12:33:02+00:00",
        },
    }
    html, _ = build_report([write(tmp_path, recs)])
    rule = section(html, "conditions")
    assert "第 ③ 步不和 CPU 同精度参考比" in rule
    assert (
        "H20-3e 上 sglang/UnquantizedLinearMethod 的实测（torch 2.14.1+cu130，录于 2026-12-11）"
        in rule
    )
    plain, _ = build_report([write(tmp_path, records())])
    assert "基线卡" not in section(plain, "conditions")


def test_a_case_failing_only_the_row_permutation_check_says_so(tmp_path):
    recs = records()
    recs[1]["result"] = {  # as compare wrote it before it gave a reason
        "verdict": "fail",
        "ratio": 42.2,
        "flags": ["token_independence_failed"],
        "token_independence": {
            "checked": True,
            "passed": False,
            "max_diff": 0.0078125,
            "atol": 0.0,
        },
        "outputs": [{"name": "y", "verdict": "pass", "mere": 1e-3, "mare": 4e-3}],
    }
    html, _ = build_report([write(tmp_path, recs)])
    text = re.sub(r"<[^>]+>", "", html)
    assert "行独立性：把输入的行打乱顺序后，同一行的输出变了（最大差 0.00781），容差 0.0" in text
    assert "误差判定本身通过（误差比 42.20）" in text


def test_rows_judged_after_permutation_are_reported_either_way(tmp_path):
    recs = records()
    ti = {"checked": True, "bitwise": False, "max_diff": 0.03125, "max_ulps": 6.0}
    failed = ti | {"passed": False, "judged": {"verdict": "fail", "reason": "y: small_value"}}
    recs[1]["result"] = {
        "verdict": "fail",
        "ratio": 0.5,
        "flags": ["token_independence_failed"],
        "token_independence": failed,
        "reason": "token independence: ...",
        "outputs": [{"name": "y", "verdict": "pass", "mere": 1e-3, "mare": 4e-3}],
    }
    text = re.sub(r"<[^>]+>", "", build_report([write(tmp_path, recs)])[0])
    assert (
        "同一行的输出变了（最大差 0.0312，合 6 个最低位），按精度标准判不过：y: small_value" in text
    )
    recs[1]["result"] |= {"verdict": "pass", "token_independence": ti | {"passed": True}}
    del recs[1]["result"]["flags"], recs[1]["result"]["reason"]
    text = re.sub(r"<[^>]+>", "", build_report([write(tmp_path, recs)])[0])
    assert "行位置会改变结果、但在精度标准之内的：" in text and "没过的" not in text


def test_precision_records_judged_before_the_standard_are_flagged(tmp_path):
    recs = records()
    del recs[1]["standard"]  # a record from before the current standard
    recs[1]["result"] = {"verdict": "pass", "ratio": 0.17, "outputs": [{"err_impl": 0.03}]}
    html, _ = build_report([write(tmp_path, recs)])
    assert "按旧口径判定的精度记录" in section(html, "conditions")


def test_a_run_spread_over_cards_names_them_and_shows_when_they_differ(tmp_path):
    def on_cards(floors):
        recs = records()
        perf = [r for r in recs if r["kind"] == "perf"]
        out = [r for r in recs if r["kind"] != "perf"]
        for r in out:  # the precision records, measured on the first card
            r["device"] |= {"index": 0, "uuid": "GPU-00000000aaaa0000"}
        for i, floor in enumerate(floors):
            for r in copy.deepcopy(perf):
                r["device"] |= {"index": i, "uuid": f"GPU-0000000{i}aaaa000{i}"}
                r["case"] = dict(r["case"], id=f"{r['case']['id']}-c{i}")
                r.setdefault("roofline", {})["launch_floor_us"] = floor
                out.append(r)
        return section(build_report([write(tmp_path, out)])[0], "conditions")

    one = section(build_report([write(tmp_path, records())])[0], "conditions")
    assert "单卡" in one and "每个用例在其中一张上测" not in one
    alike = on_cards([1.60, 1.62, 1.58])
    assert "3 张卡（0 (aaaa0000)、1 (aaaa0001)、2 (aaaa0002)），每个用例在其中一张上测" in alike
    assert "各卡的下发地板 1.58 – 1.62 µs" in alike and "在哪张卡上测有关" not in alike
    apart = on_cards([1.75, 1.55])
    assert "相差 13%" in apart and "结果和它在哪张卡上测有关" in apart


def bandwidth_bound(
    time_us,
    peak=4.52e12,
    *,
    model="H20-3e",
    theoretical=4.814e12,
    missing=(),
    bytes_moved=2.68e8,
    flops_peak=1.4e14,
):
    """A prefill case bound by memory bandwidth on a card whose measured read peak is
    `peak`: its roofline time (the bytes over that peak) is far above the launch floor, so
    what it reached of the peak is the efficiency. `missing` names a peak the spec run did
    not measure, as on a card with no FP32 matmul switch."""
    out = []
    for r in records()[1:]:  # no spec record: the peaks come from the perf record itself
        r = copy.deepcopy(r)
        r["device"] = dict(
            BASE["device"], model=model, name=f"card {model}", memory_bandwidth_computed_Bps=None
        )
        if theoretical:
            r["device"]["memory_bandwidth_computed_Bps"] = theoretical
        r["case"] = dict(
            CASE,
            id="kimik3-prefill-t16384",
            stage="prefill",
            dims={"num_tokens": 16384, "hidden_size": 7168},
            W_flops={},
            Q_read_bytes=bytes_moved / 2,
            Q_write_bytes=bytes_moved / 2,
        )
        if r["kind"] == "perf":
            r["timing"]["device_time_us"]["median"] = time_us
            r["roofline"] = dict(
                ROOFLINE,
                terms={"memory": bytes_moved / peak * 1e6},
                missing=list(missing),
                peaks={
                    "hbm_read": {"value": peak, "unit": "B/s"},
                    "gemm_bf16": {"value": flops_peak, "unit": "FLOP/s"},
                },
            )
        out.append(r)
    return out


def spec_rows(html):
    """The specs table, as {项目: [cell, ...]} with the tags stripped."""
    rows = {}
    for row in re.findall(r"<tr>(<td.*?)</tr>", section(html, "specs"), re.S):
        cells = [re.sub(r"<[^>]+>", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row)]
        rows[cells[0]] = cells[1:]
    return rows


def test_specs_section_lists_the_measured_peaks(tmp_path):
    """The denominators of every efficiency, before the operators: measured bandwidth and
    compute, the launch floor, the balance point that says which shapes a card is
    bandwidth-bound on (H20-3e: 31 FLOP per byte), and the bandwidth the device reports,
    which the measured one is checked against. No vendor figures."""
    html, _ = build_report([write(tmp_path, operator_records("rms_norm_bf16", "norm"))])
    rows = spec_rows(html)
    assert rows["显存读带宽 TB/s"] == ["4.52"]
    assert rows["BF16 矩阵乘算力 TFLOPS"] == ["140.0"]
    assert rows["BF16 平衡点 FLOP/字节"] == ["31"]
    assert rows["单次 kernel 下发地板 µs"] == ["1.100"]
    assert rows["设备自报理论显存带宽 TB/s"] == ["4.81"]
    assert rows["实测读带宽 ÷ 理论带宽"] == ["0.94"]  # the measurement can be checked


def test_public_refuses_a_card_not_on_the_publishable_list(tmp_path):
    recs = bandwidth_bound(100.0, peak=1.85e12, model="Card-B", theoretical=2.05e12)
    with pytest.raises(ValueError, match="publishable_hardware.toml"):
        build_report([write(tmp_path, recs)], public=True)


def test_a_spec_file_that_is_not_the_one_the_bench_read_is_refused(tmp_path):
    """The table would show one denominator while every efficiency was computed against
    another: the report needs one snapshot of the peaks."""
    recs = records()
    specs = section(build_report([write(tmp_path, recs)])[0], "specs")
    assert "4.52" in specs  # the same value on both: shown once
    recs[0]["value"] = 4.0e12
    with pytest.raises(ValueError, match="two values of the measured peak hbm_read"):
        build_report([write(tmp_path / "other", recs)])


def test_two_spec_runs_of_one_card_are_refused_whatever_their_order(tmp_path):
    """Shares of one run all read the same spec file; two different files mixed would make
    the denominator depend on which line came last."""
    from maestro_etude import EtudeError, roofline

    spec = dict(records()[0], run_id="one-run")
    other = dict(copy.deepcopy(spec), value=4.3e12, run_id="other-run")
    model = spec["device"]["model"]
    for order in ([spec, other], [other, spec]):
        with pytest.raises(EtudeError, match="two measured values of hbm_read"):
            roofline.measured_peaks(order, model)
    assert roofline.measured_peaks([spec, copy.deepcopy(spec)], model)[0]["hbm_read"] == 4.52e12


def test_a_card_that_reports_no_theoretical_bandwidth_says_so(tmp_path):
    """A card whose torch reports neither bus width nor memory clock: the report says its
    measured peak is unchecked."""
    html, _ = build_report([write(tmp_path, bandwidth_bound(100.0, theoretical=None))])
    assert "设备不报位宽或显存频率" in section(html, "specs")


def test_a_bandwidth_bound_case_reports_what_it_reached_of_the_cards_peak(tmp_path):
    html, _ = build_report([write(tmp_path, bandwidth_bound(100.0))])
    # 268 MB over a 4.52 TB/s peak is 59.3 us; 100 us is 0.59 of it, at 2.68 TB/s
    assert '0.59<span class="muted">（2.68 TB/s）</span>' in section(html, "details")
    assert "显存带宽绑定 1 个用例，效率中位数 <b>0.59</b>" in section(html, "conclusion")
    assert "效率 0.59" in section(html, "operators")


def test_a_case_under_the_launch_floor_gets_no_efficiency(tmp_path):
    """A decode case whose roofline time is under the floor is limited by starting the
    kernel, not by any peak: an efficiency against a peak would be meaningless."""
    html, _ = build_report([write(tmp_path, records())])
    assert "kernel 下发绑定 1 个用例，不报效率" in section(html, "conclusion")
    assert "kernel 下发绑定" in section(html, "operators")


def test_a_peak_the_spec_run_missed_leaves_the_bottleneck_inferred(tmp_path):
    """No FP32 peak on a card without a verified FP32 matmul switch: the memory
    verdict is inferred, whatever the operator declares, until a measured lower bound of
    the FP32 rate rules FP32 out. 2.68e8 bytes at 4.52 TB/s is 59.3 us; 1.34e8 FP32 FLOPs
    would take longer only below 2.26 TFLOPS."""
    recs = bandwidth_bound(100.0, missing=["fp32_simt"])
    for r in recs:
        r["case"]["W_flops"] = {"fp32": 1.34e8}
        r["operator"] = dict(r["operator"], dominant_resource="hbm")  # a description only
    html, _ = build_report([write(tmp_path, recs)])
    assert "0.59*" in section(html, "details")
    conclusion = section(html, "conclusion")
    assert "1 个用例的瓶颈是推定的" in conclusion
    assert "fp32_simt 实测峰值高于 2.26 TFLOPS" in conclusion

    def with_lower_bound(value, where):
        for r in recs:
            if r["kind"] == "perf":
                r["roofline"]["peaks"]["fp32_fma"] = {"value": value, "unit": "FLOP/s"}
        return build_report([write(tmp_path / where, recs)])[0]

    html = with_lower_bound(2.0e13, "ruled-out")  # the card reached 20 TFLOPS in FMA chains
    assert "0.59*" not in section(html, "details") and "推定" not in section(html, "conclusion")
    html = with_lower_bound(1.0e12, "not-enough")  # below the flip value: proves nothing
    assert "0.59*" in section(html, "details")
    assert "FP32 FMA 实测下界" in section(html, "conclusion")  # it is fp32_simt that is missing
    # a peak item comes from the records: a crafted W_flops key is text, never markup
    for r in recs:
        r["case"]["W_flops"] = {"<script>x</script>": 1.34e8}
        if r["kind"] == "perf":
            r["roofline"]["missing"] = ["flops:<script>x</script>"]
    html = build_report([write(tmp_path / "crafted", recs)])[0]
    assert "<script>x</script>" not in html and "&lt;script&gt;" in html


def test_a_time_ratio_splits_into_the_specs_and_the_implementations(tmp_path):
    """Card-B against H20-3e on a bandwidth-bound operator: most of the gap is the cards'
    bandwidth (2.44x), the rest is what the two implementations reach of it (1.71x)."""
    base = bandwidth_bound(72.0, peak=4.52e12)
    target = bandwidth_bound(300.0, peak=1.85e12, model="Card-B", theoretical=2.05e12)
    html = compare(tmp_path, base, target)
    assert "规格比 2.44 × 效率比 1.71" in section(html, "operators")
    card_b = "card Card-B · nvidia/sglang"
    assert after(html, "conclusion", "快慢")[:6] == [card_b, "prefill", "0", "0", "1", "0"]
    split = after(html, "conclusion", "规格与效率")
    assert split[:6] == [card_b, "prefill", "显存带宽", "1", "2.44", "1.71"]
    # the target's read peak, and what it is of the reference's
    assert '1.85<span class="muted">（0.41）</span>' in section(html, "specs")


def compute_bound(time_us, flops_peak=1.4e14, *, model="H20-3e", flops=1.37e13, peak=4.52e12):
    """gemm_bf16 in the same prefill stage, bound by the tensor cores: its roofline time is
    the flops over this card's BF16 peak."""
    out = []
    for r in bandwidth_bound(time_us, peak, model=model, flops_peak=flops_peak):
        r["operator"] = dict(r["operator"], id="gemm_bf16", model_slot="gemm.x")
        r["impl"] = dict(
            r["impl"], name="sglang/gemm_bf16", repo_path="impls/nvidia/sglang/gemm_bf16.py"
        )
        r["case"] = dict(r["case"], W_flops={"bf16": flops}, Q_read_bytes=1e6, Q_write_bytes=0)
        if r["kind"] == "perf":
            r["roofline"]["terms"] = {"compute_bf16": flops / flops_peak * 1e6}
        out.append(r)
    return out


def test_the_conclusion_keeps_bandwidth_and_compute_spec_ratios_apart(tmp_path):
    """rms_norm (bandwidth, 2.44) and gemm (compute, 0.59) in one stage: each bottleneck
    gets its own row. One median over both would be a number neither operator has."""
    # one spec run per card: the bandwidth-bound records carry the same BF16 peak
    base = bandwidth_bound(72.0, peak=4.52e12, flops_peak=1.407e14)
    base += compute_bound(100.0, flops_peak=1.407e14)
    target = bandwidth_bound(300.0, peak=1.85e12, model="Card-B", flops_peak=2.4e14)
    target += compute_bound(66.0, flops_peak=2.4e14, model="Card-B", peak=1.85e12)
    html = compare(tmp_path, base, target)
    split = after(html, "conclusion", "规格与效率")
    assert split[1:6] == ["prefill", "显存带宽", "1", "2.44", "1.71"]
    assert split[7:11] == ["prefill", "张量核", "1", "0.59"]  # 140.7 / 240 TFLOPS


def test_specs_warn_when_the_two_memory_peaks_were_measured_differently(tmp_path):
    """One card ran `etude spec --extended` (read), the other did not (copy): their
    bandwidth-bound efficiencies are against different measurements."""
    base = bandwidth_bound(72.0, peak=4.52e12)
    for r in base:
        if r["kind"] == "perf":
            r["roofline"]["memory_peak_item"] = "hbm_copy"
            r["roofline"]["peaks"]["hbm_copy"] = r["roofline"]["peaks"].pop("hbm_read")
    target = bandwidth_bound(300.0, peak=1.85e12, model="Card-B")
    html = compare(tmp_path, base, target)
    assert "参照测了 拷贝，这份测了 读" in section(html, "specs")
    assert "规格比" not in section(html, "operators").split("</p>", 1)[1]


def test_compare_sets_several_results_against_one_reference(tmp_path):
    """H20-3e as the reference, Card-B and Card-C each against it: one column per result,
    every ratio to the reference, none between the two others."""
    ref = bandwidth_bound(72.0, peak=4.52e12)
    card_b = bandwidth_bound(300.0, peak=1.85e12, model="Card-B")
    card_c = bandwidth_bound(400.0, peak=0.9e12, model="Card-C")
    html = compare(tmp_path, ref, card_b, card_c)
    specs = section(html, "specs")
    assert "参照 card H20-3e · nvidia/sglang" in specs
    assert "card Card-B · nvidia/sglang" in specs and "card Card-C · nvidia/sglang" in specs
    ops = section(html, "operators")
    assert "<b>4.17</b>" in ops and "<b>5.56</b>" in ops  # 300 / 72, 400 / 72
    speed = after(html, "conclusion", "快慢")
    assert speed[0] == "card Card-B · nvidia/sglang" and speed[6] == "card Card-C · nvidia/sglang"
    assert "H20-3e / Card-B / Card-C 算子对比报告" in html


def test_a_single_cards_report_shows_only_its_own_measurements(tmp_path):
    """Nothing from another card: no ratios, no reference, one spec column."""
    html, _ = build_report([write(tmp_path, bandwidth_bound(100.0))])
    assert "耗时比" not in html and "参照" not in html and "规格比" not in html
    assert all(len(cells) == 1 for cells in spec_rows(html).values())


def test_the_compare_command_writes_the_report(tmp_path):
    from maestro_etude.cli import main

    out = tmp_path / "cmp.html"
    ref = write(tmp_path / "ref", bandwidth_bound(72.0))
    vs = write(tmp_path / "vs", bandwidth_bound(300.0, peak=1.85e12, model="Card-B"))
    assert main(["report", "compare", "--ref", ref, "--vs", vs, "--out", str(out)]) == 0
    assert "算子对比报告" in out.read_text(encoding="utf-8")


def test_a_stage_bound_by_two_resources_shows_each_ones_efficiency(tmp_path):
    """One prefill case short enough to be launch-bound beside one bandwidth-bound case: the
    bandwidth-bound case's efficiency still shows, each kind with how many cases it covers."""
    recs = bandwidth_bound(100.0)
    short = copy.deepcopy(next(r for r in recs if r["kind"] == "perf"))
    short["case"] = dict(short["case"], id="kimik3-prefill-t16", dims={"num_tokens": 16})
    short["roofline"]["terms"] = {"memory": 0.5}  # under the 1.1 us launch floor
    short["timing"]["device_time_us"]["median"] = 3.0
    ops = section(build_report([write(tmp_path, [*recs, short])])[0], "operators")
    assert "显存带宽 1 例：效率 0.59" in ops and "kernel 下发绑定 1 例" in ops


def test_a_comparison_without_perf_records_keeps_its_operators_section(tmp_path):
    """Precision results only: the section says nothing was timed instead of vanishing."""
    prec = [r for r in records() if r["kind"] == "precision"]
    html = compare(tmp_path, prec, copy.deepcopy(prec))
    assert "本次未测" in section(html, "operators")


def test_a_ratio_on_a_case_that_failed_precision_is_shown_but_counted_nowhere(tmp_path):
    """An implementation that computed wrong values and was 5.3x slower was listed as an
    ordinary 5.3x (2026-12-12). Now it is a grey diagnostic."""
    base = operator_records("good_op", "norm", time_us=2.0)
    base += operator_records("wrong_op", "norm", time_us=2.0)
    target = operator_records("good_op", "norm", time_us=4.0)
    target += operator_records("wrong_op", "norm", time_us=10.0, verdict="fail")
    html = compare(tmp_path, base, target)
    label = "NVIDIA H20-3e · nvidia/sglang（2）"
    # one operator slower, the other not counted in any band
    assert after(html, "conclusion", "快慢")[:6] == [label, "decode", "0", "0", "1", "1"]
    cover = after(html, "conclusion", "覆盖")[:7]
    assert cover[:4] == [label, "decode", "2", "2"] and "1" in cover[4]
    assert cover[5] == "<b>1</b>"
    assert "wrong_op</a> 5.00" not in section(html, "conclusion")
    details = section(html, "details")
    assert "不计入：这份结果精度不过" in details and "<b>5.00</b>" not in details
    assert "没有精度合格的用例" in section(html, "operators")


def test_a_case_judged_on_one_distribution_has_not_passed(tmp_path):
    recs = records()[:3]  # basic only
    html, _ = build_report([write(tmp_path, recs)])
    conclusion = section(html, "conclusion")
    assert "<b>0 / 1</b> 个算子的全部用例通过" in conclusion
    assert "缺分布" in conclusion and "outlier、boundary" in conclusion
    assert "缺分布" in section(html, "details")


def test_cases_planned_but_never_received_are_named(tmp_path):
    """A share that crashed writes nothing; the plan its parent handed every share still
    counts its cases."""
    from maestro_etude.results import plan_of

    recs = records()
    plan = plan_of(["kimik3-decode-t16", "kimik3-decode-t64", "kimik3-decode-t256"])
    for r in recs[1:]:
        r["plan"] = plan
    html, _ = build_report([write(tmp_path, recs)])
    conclusion = section(html, "conclusion")
    assert conclusion.count("计划 3 个用例、只收到 1 个") == 2  # precision and perf
    for r in recs[1:]:
        r["plan"] = plan_of(["kimik3-decode-t16"])
    html, _ = build_report([write(tmp_path, recs)])
    assert "只收到" not in html


def test_a_huge_ratio_is_written_short():
    from maestro_etude.report.html import f_ratio

    assert f_ratio(1519425667953.52) == "1.5e12"  # a wrong recurrence, 2026-12-12
    assert f_ratio(99999.0) == "99999.00" and f_ratio(2.5) == "2.50"
    assert f_ratio(float("inf")) == "∞" and f_ratio(None) == "—"
