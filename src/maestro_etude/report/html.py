"""Fixed-format HTML report of one result: one card, one code path.

The report shows what was measured, as measured: is each operator correct (precision pass /
fail, with the errors behind the verdict), how fast is it (its time per call on the card),
and how much of the card's own measured peaks it reached. Nothing from another card is
mixed in; setting results side by side is the comparison report's job (report/compare.py),
whose pages reuse the helpers here. It is read at two levels,
so it stays readable with many operators: the whole card first (a conclusion that names
only what needs looking into, then one row per operator), one operator's cases only when
looking into it (folded per operator). Everything else the harness measures stays in the
JSONL. Section order, ids and table columns are fixed and versioned by
REPORT_FORMAT_VERSION; a section with no data says so instead of disappearing.
"""

from __future__ import annotations

import hashlib
import html
import math
import pathlib
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from itertools import groupby
from typing import Any

from maestro_etude import __version__, compare_chips, repo_root, roofline
from maestro_etude.report import public as public_mod
from maestro_etude.results import (
    CARD_SPREAD_LIMIT,
    DISTRIBUTIONS,
    PARTIAL,
    RAISED_PREFILL,
    card_floors,
    card_name,
    device_time_us,
    impl_stack,
    precision_verdict,
    read_jsonl,
    received,
    recipe_family,
    summary_stage,
    under_test,
)

REPORT_FORMAT_VERSION = "9"
NOT_TESTED = "本次未测"
STAGE_ORDER = ("decode", "prefill", RAISED_PREFILL)

SECTIONS = [
    ("conclusion", "结论"),
    ("specs", "芯片规格"),
    ("operators", "算子总表"),
    ("details", "算子明细"),
    ("conditions", "测试条件与口径"),
]

# What a case's time is limited by, in words (roofline.efficiency -> "resource").
RESOURCE = {
    "hbm": "显存带宽",
    "tensor_core": "张量核",
    # FP32 arithmetic off the tensor cores, its peak measured by proxy (an FP32 matmul
    # without TF32): not the special function units, which that matmul does not exercise
    roofline.FP32: "FP32 算术",
    roofline.LAUNCH: "kernel 下发",
}
EFF_SHORT = (
    "效率 = 理论最短耗时 ÷ 实测耗时，分母是这张卡的实测峰值；受 kernel 下发限制的用例不报效率。"
)
EFF_RULE = (
    "效率 = 该用例在这张卡上的理论最短耗时 ÷ 实测耗时，分母是这张卡自己的实测峰值"
    "（显存取实测读 / 写 / 拷贝中最大的一项），所以 1 表示已经跑到这张卡的实测峰值，"
    "个别用例会略过 1——峰值本身是用方阵矩阵乘和拷贝测的，好的 kernel 可以比它快一点。"
    "理论最短耗时低于单次 kernel 下发地板的用例由下发决定，不报效率。"
)

VERDICT = {
    "pass": ("过", "good"),
    "fail": ("不过", "bad"),
    "error": ("出错", "bad"),
    "no_data": ("无数据", "muted"),
    # judged and passed on some of the input distributions, not on all three
    PARTIAL: ("缺分布", "muted"),
}

RECIPE_TEXT = {
    "graph": "图捕获差分：每次调用前读一遍两倍于 L2 的缓冲区把 L2 清空；把「清空 + 调用」和「只清空」"
    "各重复 U 次录成两张图交替回放，两者之差除以 U。两张图相减得到的是上界而不是某一步的独立测量"
    "：输出很大的用例里，算子写出的脏行回写和下一次清空的读重叠，这个差会少计"
    "至多一次 L2 刷出的时间（H20-3e 实测 2.5–12 µs，上界为 L2 容量 ÷ HBM 带宽 ≈ 13 µs）——对带宽"
    "受限的大输出用例相对误差可达约 5%，对大算力 GEMM 在 1–2% 以内。",
    "profiler": "profiler：每次调用前清空 L2，取相邻两次清空之间所有 kernel 的执行时间之和。"
    "比图捕获差分系统性偏小（不含 kernel 之间的设备侧间隙），两种配方的结果不能直接比。",
}

# report/style.css, inlined so the report is one self-contained file.
CSS = (resources.files("maestro_etude.report") / "style.css").read_text(encoding="utf-8")


# ---------------------------------------------------------------- formatting


def esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _num(x: Any) -> float | None:
    if isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x)):
        return float(x)
    return None


def f_us(v: Any) -> str:
    v = _num(v)
    if v is None:
        return "—"
    return f"{v:,.{3 if v < 10 else (2 if v < 100 else 1)}f}"


def f_val(v: Any, div: float = 1.0, decimals: int | None = None) -> str:
    """A measured peak, scaled to its display unit: 4.52, 140.8, 31."""
    v = _num(v)
    if v is None:
        return "—"
    v /= div
    return f"{v:,.{decimals if decimals is not None else (2 if abs(v) < 10 else 1)}f}"


def f_ratio(v: Any) -> str:
    """A ratio to two decimals; from 1e5 up in the notation f_err uses (1.5e12): an error
    ratio of a wrong kernel otherwise prints sixteen digits and widens its column."""
    v = _num(v)
    if v is None:
        return "—"
    if math.isinf(v):
        return "∞"
    if abs(v) >= 1e5:
        return f"{v:.1e}".replace("e+", "e")
    return f"{v:.2f}"


def f_err(v: Any) -> str:
    """An error to two significant digits, in one notation so a column reads at a glance:
    0, 3.1e-2, 4.5e-6; 1.5 and up as is; ∞."""
    v = _num(v)
    if v is None:
        return "—"
    if math.isinf(v):
        return "∞"
    if v == 0 or v >= 1:
        return f"{v:.3g}"
    m, e = f"{v:.1e}".split("e")
    return f"{m}e{int(e)}"


def f_dims(d: dict[str, Any]) -> str:
    return " × ".join(str(v) for v in d.values())


def verdict_cell(v: str | None) -> str:
    label, cls = VERDICT.get(v or "no_data", (v, "muted"))
    return f'<span class="dot {cls}"></span>{esc(label)}'


def kv(rows: list[tuple[str, str]]) -> str:
    return (
        '<div class="kv">'
        + "".join(f"<div>{esc(k)}</div><div>{v}</div>" for k, v in rows)
        + "</div>"
    )


def table(
    head: list[tuple[str, str]], rows: list[list[str]], empty: str = NOT_TESTED, cls: str = ""
) -> str:
    """head: (title, css class). A row ["<group>text"] is a full-width group header."""
    th = "".join(f'<th class="{c}">{esc(h)}</th>' for h, c in head)
    if not rows:
        rows = [[f'<span class="muted">{esc(empty)}</span>']]
    body = []
    for r in rows:
        if len(r) == 1 and r[0].startswith("<group>"):
            body.append(f'<tr class="group"><td colspan="{len(head)}">{r[0][7:]}</td></tr>')
        elif len(r) < len(head):  # the last cell spans the rest of the row
            cells = [f'<td class="{head[i][1]}">{c}</td>' for i, c in enumerate(r[:-1])]
            cells.append(f'<td colspan="{len(head) - len(r) + 1}">{r[-1]}</td>')
            body.append("<tr>" + "".join(cells) + "</tr>")
        else:
            body.append(
                "<tr>"
                + "".join(f'<td class="{head[i][1]}">{c}</td>' for i, c in enumerate(r))
                + "</tr>"
            )
    attr = f' class="{cls}"' if cls else ""
    return f"<table{attr}><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def link(op: str) -> str:
    return f'<a href="#op-{esc(op)}">{esc(op)}</a>'


def muted(text: str) -> str:
    return f'<span class="muted">{esc(text)}</span>'


def para(key: str, text: str) -> str:
    """A conclusion line: a short key, then what it says."""
    return f'<p class="lead"><span class="k">{esc(key)}</span>{text}</p>'


def sub(inner: str) -> str:
    """Indented under the conclusion line it belongs to."""
    return f'<div class="sub">{inner}</div>'


def split_line(text: str) -> str:
    """A second line under a cell's number: what it decomposes into."""
    return f'<span class="split">{text}</span>'


def median_of(vals: list[float]) -> float | None:
    vals = sorted(vals)
    return vals[len(vals) // 2] if vals else None


# ---------------------------------------------------------------- data


def _valid(r: dict[str, Any]) -> bool:
    return device_time_us(r) is not None


def _stage(r: dict[str, Any]) -> str:
    return summary_stage(r["case"])


def _case_order(c: dict[str, Any]) -> tuple:
    st = summary_stage(c)
    return (
        c.get("source", {}).get("model", ""),
        STAGE_ORDER.index(st) if st in STAGE_ORDER else len(STAGE_ORDER),
        tuple(c.get("dims", {}).values()),
    )


def _why_invalid(r: dict[str, Any]) -> str:
    why = r.get("error") or "；".join((r.get("integrity") or {}).get("problems", [])) or "无效"
    return why.strip().splitlines()[-1][:160]


def _not_passed(r: dict[str, Any]) -> str:
    """One precision record that did not pass: its case, input distribution and why."""
    res = r["result"]
    ratio = _num(res.get("ratio"))
    head = f"{r['case']['id']} / {r['distribution']}：{VERDICT.get(res.get('verdict'), ('?',))[0]}"
    ti = res.get("token_independence") or {}
    if ti.get("checked") and ti.get("passed") is False:  # the error statistics passed
        return (
            head
            + "，行独立性：把输入的行打乱顺序后，"
            + _moved(ti)
            + (
                f"，按精度标准判{VERDICT.get(ti['judged'].get('verdict'), ('?',))[0]}："
                f"{ti['judged'].get('reason') or ''}"
                if ti.get("judged")
                else (
                    f"，容差 {ti['ulps']} 个最低位"
                    if ti.get("ulps")
                    else f"，容差 {ti.get('atol', 0)}"
                )
            )
            + "；误差判定本身通过"
            + (f"（误差比 {f_ratio(ratio)}）" if ratio is not None else "")
        )
    return (
        head
        + (f"，误差比 {f_ratio(ratio)}" if ratio is not None else "")
        + (f"，{res.get('reason')}" if res.get("reason") else "")
    )


def _moved(ti: dict[str, Any]) -> str:
    """How far the rows moved under the row-permutation check."""
    diff, ulps = _num(ti.get("max_diff")), _num(ti.get("max_ulps"))
    if diff is None:
        return "同一行的输出变了"
    return f"同一行的输出变了（最大差 {diff:.3g}" + (
        f"，合 {ulps:.3g} 个最低位）" if ulps is not None else "）"
    )


def _row_dependent(r: dict[str, Any]) -> str:
    """A precision record that passed although its rows changed under permutation."""
    return f"{r['case']['id']} / {r['distribution']}：{_moved(r['result']['token_independence'])}"


@dataclass
class Op:
    """One operator's results: precision records by case (one per input distribution),
    the perf record by case."""

    id: str
    meta: dict[str, Any]
    prec: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    perf: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def category(self) -> str:
        """The group it is listed under: the first part of its model slot (norm, moe, ...)."""
        return (self.meta.get("model_slot") or "").partition(".")[0] or "未分类"

    @property
    def verdicts(self) -> dict[str, str | None]:
        return {c: precision_verdict(rs) for c, rs in self.prec.items()}

    @property
    def passed(self) -> int:
        return sum(v == "pass" for v in self.verdicts.values())

    def errors(self, case_id: str) -> tuple[float | None, float | None, float | None]:
        """The case's (误差比, MERE, MARE), each the largest over its input distributions
        and outputs; None where nothing was recorded (results judged before the current
        standard carry neither MERE nor MARE)."""
        recs = self.prec.get(case_id, [])
        outs = [o for r in recs for o in r["result"].get("outputs") or []]

        def largest(vals) -> float | None:
            vals = [v for v in vals if v is not None]
            return max(vals) if vals else None

        return (
            largest(_num(r["result"].get("ratio")) for r in recs),
            largest(_num(o.get("mere")) for o in outs),
            largest(_num(o.get("mare")) for o in outs),
        )

    def worst_ratio(self) -> float | None:
        ratios = [r for c in self.prec if (r := self.errors(c)[0]) is not None]
        return max(ratios) if ratios else None

    @property
    def row_dependent(self) -> list[dict[str, Any]]:
        """Passing precision records whose rows changed under the row-permutation check: the
        result depends on where a row sits in the batch, within the precision standard."""
        return [
            r
            for rs in self.prec.values()
            for r in rs
            if r["result"].get("verdict") == "pass"
            and (r["result"].get("token_independence") or {}).get("bitwise") is False
        ]

    @property
    def not_passed(self) -> list[dict[str, Any]]:
        """Precision records that did not pass, the worst first: errors, then by ratio."""
        recs = [r for rs in self.prec.values() for r in rs if r["result"].get("verdict") != "pass"]

        def worst(r: dict[str, Any]) -> tuple:
            ratio = _num(r["result"].get("ratio"))
            return (r["result"].get("verdict") != "error", -(ratio if ratio is not None else 0))

        return sorted(recs, key=worst)

    @property
    def invalid(self) -> list[dict[str, Any]]:
        return [r for r in self.perf.values() if not _valid(r)]

    def stages(self) -> set[str]:
        return {_stage(r) for r in self.perf.values()}

    def effs(self, stage: str | None = None) -> list[dict[str, Any]]:
        """What each validly timed case reached of this card's measured peaks, and what
        limited it (roofline.efficiency)."""
        return [
            e
            for r in self.perf.values()
            if (stage is None or _stage(r) == stage)
            and (e := roofline.efficiency(r, device_time_us(r)))
        ]

    def times(self, stage: str) -> list[float]:
        return [
            t
            for r in self.perf.values()
            if _stage(r) == stage and (t := device_time_us(r)) is not None
        ]

    def cases(self) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for r in [*(rs[0] for rs in self.prec.values()), *self.perf.values()]:
            seen.setdefault(r["case"]["id"], r["case"])
        return sorted(seen.values(), key=_case_order)

    def missing_distributions(self, case_id: str) -> list[str]:
        """The input distributions a case was not judged on."""
        have = {r.get("distribution") for r in self.prec.get(case_id, [])}
        return [d for d in DISTRIBUTIONS if d not in have]

    def issues(self) -> list[str]:
        """What to look into, in words; empty when every case passed and timed validly."""
        out = []
        counts = Counter(self.verdicts.values())
        for verdict in ("fail", "error", "no_data", PARTIAL):
            if counts[verdict]:
                out.append(f"精度 {counts[verdict]} 个用例{VERDICT[verdict][0]}")
        if self.invalid:
            out.append(f"性能 {len(self.invalid)} 个用例无效")
        return out


class Data:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.prec = under_test(records, "precision")
        self.perf = under_test(records, "perf")
        self.controls = [
            r for r in records if r["kind"] == "perf" and r["impl"]["role"] == "negative_control"
        ]
        ops: dict[str, Op] = {}
        for r in self.prec + self.perf:
            ops.setdefault(r["operator"]["id"], Op(r["operator"]["id"], r["operator"]))
        for r in self.prec:
            ops[r["operator"]["id"]].prec.setdefault(r["case"]["id"], []).append(r)
        for r in self.perf:
            ops[r["operator"]["id"]].perf[r["case"]["id"]] = r
        # grouped by category, then by id: the same order in every report, so two reports
        # can be read side by side
        self.ops = sorted(ops.values(), key=lambda o: (o.category, o.id))
        self.device = (self.prec + self.perf + records)[0]["device"]
        # the measured peaks: the spec records when given, else the peaks every perf record
        # carries (roofline.peaks_of)
        self.peaks = roofline.peaks_of(records)
        # one device model, one code path, one record per case (compare_chips.load_chip)
        self.chip = compare_chips.load_chip(records)


def _grouped(cases: list[dict[str, Any]], row) -> list[list[str]]:
    """Rows grouped by model. Nothing more about where a shape comes from: a shape set is the
    union over the engines' deployments and every code path runs all of it, so the report
    shows the shapes; their call sites and deployments are documented."""
    rows = []
    for m, group in groupby(cases, key=lambda c: c.get("source", {}).get("model")):
        rows.append([f"<group>{esc(m)}"])
        rows += [row(c) for c in group]
    return rows


def _display_name(o: Op) -> str:
    name = o.meta.get("display_name")
    return f' <span class="dn">{esc(name)}</span>' if name else ""


def repo_operators() -> list[str]:
    """Operator ids in the checkout building the report; empty outside a checkout."""
    try:
        root = repo_root()
    except RuntimeError:
        return []
    return sorted(p.parent.name for p in (root / "operators").glob("*/operator.toml"))


# ---------------------------------------------------------------- sections


def _stages(d: Data) -> list[str]:
    seen = {_stage(r) for r in d.perf}
    return [x for x in STAGE_ORDER if x in seen] + sorted(seen - set(STAGE_ORDER) - {""})


def _time_cell(o: Op, stage: str) -> str:
    """The stage's range of times, and under it what the cases reached of this card's peaks,
    per resource that limits them. Cases on both sides of the card's balance point or launch
    floor get a line per resource with how many cases it covers."""
    times = o.times(stage)
    if not times:
        return '<span class="warn">全部无效</span>'
    cell = f"{f_us(min(times))} – {f_us(max(times))}"
    by_res: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in o.effs(stage):
        by_res[e["resource"]].append(e)
    for res in sorted(by_res, key=resource_order):
        es = by_res[res]
        vals = [e["efficiency"] for e in es if e["efficiency"]]
        name = RESOURCE.get(res, res)
        if len(by_res) == 1:
            line = f"效率 {f_ratio(median_of(vals))}" if vals else f"{name}绑定"
        elif vals:
            line = f"{name} {len(es)} 例：效率 {f_ratio(median_of(vals))}"
        else:
            line = f"{name}绑定 {len(es)} 例"
        cell += split_line(line)
    return cell


def resource_order(res: str) -> int:
    """Resources in the order RESOURCE lists them: bandwidth, tensor cores, FP32, launch."""
    order = list(RESOURCE)
    return order.index(res) if res in order else len(order)


def _issues_cell(o: Op) -> str:
    issues = o.issues()
    return f'<span class="warn">{esc("；".join(issues))}</span>' if issues else ""


@dataclass
class SpecRow:
    """One row of a chip-spec table: a value of one card and how to show it. `ratio`: a
    ratio between two cards means something; `always`: shown even without a value, because
    its absence is itself what the reader needs to know."""

    name: str
    value: Any
    fmt: Callable[[Any], str]
    ratio: bool = True
    always: bool = False


SPEC_NOTE = (
    "实测值是这张卡自己测出来的，实测条件和被测算子一致；理论显存带宽由设备自报的位宽和"
    "显存频率算出（频率 × 位宽 ÷ 8 × 2），用来核对实测值。不收录厂商标称值。<br>" + EFF_SHORT
)


def spec_rows(d: Data) -> list[SpecRow]:
    """What the card measures, in a fixed order: the `etude spec` peaks, then the launch
    floor the bench run measured, the card's balance point, and the memory bandwidth the
    device reports, which is what its measured bandwidth can be checked against."""
    rows = [
        SpecRow(f"{name} {unit}", (d.peaks.get(item) or {}).get("value"), _scaled(div))
        for item, name, unit, div in roofline.SPEC_ITEMS
    ]
    rows.append(SpecRow("单次 kernel 下发地板 µs", roofline.launch_floor_us(d.records), f_us))
    # The card's balance point: above this many flops per byte, a case is limited by the
    # tensor cores rather than by bandwidth.
    flops = (d.peaks.get("gemm_bf16") or {}).get("value")
    read = (d.peaks.get("hbm_read") or {}).get("value")
    rows.append(
        SpecRow(
            "BF16 平衡点 FLOP/字节",
            flops / read if flops and read else None,
            lambda v: f_val(v, decimals=0),
        )
    )
    # Without the bandwidth the device reports (memory clock x bus width) a measured peak
    # cannot be checked against anything the card says about itself, and every efficiency
    # rests on the measurement alone.
    theo = d.device.get("memory_bandwidth_computed_Bps")
    rows.append(
        SpecRow(
            "设备自报理论显存带宽 TB/s",
            theo,
            lambda v: f_val(v, 1e12) if v else muted("设备不报位宽或显存频率"),
            always=True,
        )
    )
    rows.append(
        SpecRow("实测读带宽 ÷ 理论带宽", read / theo if read and theo else None, f_ratio, False)
    )
    return rows


def _scaled(div: float) -> Callable[[Any], str]:
    return lambda v: f_val(v, div)


def sec_specs(d: Data) -> str:
    """What the card measures: memory bandwidth, compute, launch floor, and the memory
    bandwidth the device reports about itself. The measured peaks are the denominators of
    every efficiency in the report, so they come before the operators. No vendor figures:
    everything here was measured on the card or read from it."""
    rows = [[r.name, r.fmt(r.value)] for r in spec_rows(d) if r.always or r.value is not None]
    return f'<p class="note">{SPEC_NOTE}</p>' + table(
        [("项目", "id"), ("实测", "n")], rows, cls="dense"
    )


def sec_conclusion(d: Data) -> str:
    """The whole card in one screen: what was covered; how many operators pass precision and
    time validly, naming only those that do not; what the cases reached of the card's
    peaks, by what limits them. No single score."""
    repo = repo_operators()
    cover = f"测了 <b>{len(d.ops)}</b> 个算子"
    cover += f"；本仓库已接入 {len(repo)} 个。" if repo else "。"
    out = para("覆盖", cover)
    tested = {o.id for o in d.ops}
    missing = [op for op in repo if op not in tested]
    if missing:
        out += (
            f'<details class="list"><summary>本仓库已接入、这次结果里没有的算子（{len(missing)} 个）'
            f"</summary><p>{'、'.join(esc(m) for m in missing)}</p></details>"
        )
    return out + _conclusion_precision(d) + _conclusion_perf(d)


def _conclusion_precision(d: Data) -> str:
    checked = [o for o in d.ops if o.prec]
    if not checked:
        return para("精度", muted(NOT_TESTED))
    bad = [o for o in checked if o.passed < len(o.prec)]
    text = (
        f"<b>{len(checked) - len(bad)} / {len(checked)}</b> 个算子的全部用例通过"
        f"（每个用例 {len(DISTRIBUTIONS)} 档输入分布都测了、都过）。"
    )
    if len(checked) < len(d.ops):
        text += f"另有 {len(d.ops) - len(checked)} 个算子没有精度结果。"
    # precision on fewer cases than were timed: what passed speaks for part of the shapes
    fewer = [o for o in checked if o.perf and len(set(o.perf) - set(o.prec))]
    if fewer:
        text += (
            "精度只测了部分用例的："
            + "、".join(
                f"{link(o.id)} {len(set(o.prec) & set(o.perf))} / {len(o.perf)}" for o in fewer
            )
            + "（其余用例只有耗时）。"
        )
    text += _short_of_plan(d, "precision")
    out = para("精度", text)
    if bad:
        rows = [
            [
                link(o.id),
                f"{len(o.prec) - o.passed} / {len(o.prec)}",
                esc(_not_passed(o.not_passed[0])) if o.not_passed else esc(_partial(o)),
            ]
            for o in bad
        ]
        out += sub(table([("没全过的算子", "id"), ("没过 / 用例", "n"), ("最差的一条", "")], rows))
    return out


def _short_of_plan(d: Data, kind: str) -> str:
    """Operators whose run planned more cases than came back (results.received): a share
    that crashed or never started leaves no record of its own, so only the plan shows it."""
    short = []
    for o in d.ops:
        got, planned = received(d.records, o.id, kind)
        if planned is not None and got < planned:
            short.append(f"{link(o.id)} 计划 {planned} 个用例、只收到 {got} 个")
    if not short:
        return ""
    return f'<span class="warn">{"；".join(short)}</span>：有分片没跑完或没有交回结果，没收到的用例不在上面的计数里。'


def _partial(o: Op) -> str:
    """Why an operator whose every record passed has not passed: cases judged on part of
    the input distributions."""
    short = [c for c, v in o.verdicts.items() if v == PARTIAL]
    if not short:
        return ""
    return f"{len(short)} 个用例缺分布，如 {short[0]} 没测 {'、'.join(o.missing_distributions(short[0]))}"


def _conclusion_perf(d: Data) -> str:
    timed = [o for o in d.ops if o.perf]
    if not timed:
        return para("性能", muted(NOT_TESTED))
    bad = [o for o in timed if o.invalid]
    text = f"<b>{len(timed) - len(bad)} / {len(timed)}</b> 个算子的全部用例测得有效的耗时。"
    if len(timed) < len(d.ops):
        text += f"另有 {len(d.ops) - len(timed)} 个算子没有性能结果。"
    text += _short_of_plan(d, "perf")
    out = para("性能", text)
    if bad:
        rows = [
            [link(o.id), f"{len(o.invalid)} / {len(o.perf)}", esc(_why_invalid(o.invalid[0]))]
            for o in bad
        ]
        out += sub(
            table([("有无效用例的算子", "id"), ("无效 / 用例", "n"), ("第一条的原因", "")], rows)
        )
    return out + _conclusion_efficiency(d)


def _conclusion_efficiency(d: Data) -> str:
    """How much of the card's own measured peaks the implementation reached, counted by what
    limits the case. Bandwidth-bound and compute-bound cases are not mixed: they are divided
    by different peaks, and a card's two peaks are not in the same proportion as another's."""
    effs = [e for o in d.ops for e in o.effs()]
    if not effs:
        return ""
    parts = []
    for res in ("hbm", "tensor_core", roofline.FP32):
        vals = [e["efficiency"] for e in effs if e["resource"] == res and e["efficiency"]]
        if vals:
            parts.append(
                f"{RESOURCE[res]}绑定 {len(vals)} 个用例，效率中位数 <b>{f_ratio(median_of(vals))}</b>"
                f"（{f_ratio(min(vals))} – {f_ratio(max(vals))}）"
            )
    n_launch = sum(e["resource"] == roofline.LAUNCH for e in effs)
    if n_launch:
        parts.append(f"{RESOURCE[roofline.LAUNCH]}绑定 {n_launch} 个用例，不报效率")
    if not parts:
        return ""
    text = "；".join(parts) + "。" + inferred_note(effs)
    return para("效率", text)


def inferred_note(effs: list[dict[str, Any]]) -> str:
    """The cases whose bottleneck was inferred (roofline.efficiency `certain` false): which
    peak is missing, and the value it would have to fall below for any of them to change,
    the highest flip value over those cases, so a reader who knows the card can judge it."""
    open_ = [m for e in effs if not e["certain"] for m in e["unmeasured"] if not m["excluded"]]
    if not open_:
        return ""
    n = sum(not e["certain"] for e in effs)
    by_item: dict[str, float] = {}
    for m in open_:
        by_item[m["item"]] = max(by_item.get(m["item"], 0.0), m["flips_below"])
    parts = []
    for item, flips in sorted(by_item.items()):
        unit, div = ("TB/s", 1e12) if item.startswith("hbm") else ("TFLOPS", 1e12)
        parts.append(f"{esc(item)} 实测峰值高于 {f_val(flips, div)} {unit} 就都成立")
    return (
        f'<span class="warn">其中 {n} 个用例的瓶颈是推定的</span>（效率带 *）：'
        f"缺 {esc('、'.join(sorted(by_item)))} 的实测峰值，按测了的资源判定，没有拆规格比 × 效率比；"
        + "；".join(parts)
        + "。补测这项峰值"
        # only FP32 has a measured lower bound that can stand in (roofline.LOWER_BOUND_ITEM)
        + ("，或 FP32 FMA 实测下界（etude spec --extended）" if "fp32_simt" in by_item else "")
        + "后可以定下来。"
    )


def sec_operators(d: Data) -> str:
    """One row per operator, grouped by category; the operator links to its cases."""
    stages = _stages(d)
    note = (
        "每个算子一行，按类别（model_slot 的第一段）分组；点算子名看逐个用例。"
        "耗时：该阶段各用例的最小 – 最大值，下方小字是这些用例的效率中位数；"
        "用例的瓶颈不止一种时按瓶颈分行，各写几例；受 kernel 下发限制的不报效率。"
    )
    head = [(f"{st} 耗时 µs", "n") for st in stages]
    note += (
        "最大误差比：该算子所有用例里误差比的最大值，小于 1 即直接通过（误差比的含义见算子明细）。"
    )
    head = [("算子", "id"), ("精度：通过 / 用例", "n"), ("最大误差比", "n"), *head, ("待查", "")]
    rows = []
    for category, ops in groupby(d.ops, key=lambda o: o.category):
        rows.append([f"<group>{esc(category)}"])
        rows += [_operator_row(o, stages) for o in ops]
    return f'<p class="note">{note}</p>' + table(head, rows, cls="dense")


def _operator_row(o: Op, stages: list[str]) -> list[str]:
    cells = [
        link(o.id) + _display_name(o),
        f'<span class="dot {"good" if o.passed == len(o.prec) else "bad"}"></span>'
        f"{o.passed} / {len(o.prec)}"
        if o.prec
        else muted(NOT_TESTED),
        f_ratio(o.worst_ratio()) if o.prec else muted("—"),
    ]
    for st in stages:
        cells.append(_time_cell(o, st) if st in o.stages() else muted(NOT_TESTED))
    return [*cells, _issues_cell(o)]


def sec_details(d: Data) -> str:
    """Per operator, folded: every case with its precision verdict and device time."""
    note = (
        "每个算子一块，默认折叠，点开看逐个用例。<br>"
        "<b>精度</b>：每个用例用三种输入（常规、含离群值、含边界值）各测一次，三种都过才算过，"
        "表里的数取三种输入中最大的。MERE、MARE 是被测输出相对金标的平均、最大相对误差；"
        "误差比 = max(MERE ÷ 阈值, MARE ÷ 10 倍阈值)，小于 1 直接通过，越小离判定线越远；"
        "不小于 1 的用例再和同精度参考做三方比对，过不过看「精度」一列。判定规则见「测试条件与口径」。<br>"
        "<b>耗时</b>：算子单次调用在卡上执行的时间，不含 CPU 发起调用的开销；每次调用前清空 L2，"
        "取多次采样的中位数，越小越快。<br>"
        "<b>效率</b>：" + EFF_RULE + "括号里是这个用例实际跑出的带宽或算力；"
        "带 * 的用例缺某一项实测峰值，瓶颈类型未定。"
    )
    head = [
        ("用例", "id"),
        ("维度", "n"),
        ("精度", ""),
        ("误差比", "n"),
        ("MERE", "n"),
        ("MARE", "n"),
        ("耗时 µs", "n"),
        ("效率", "n"),
    ]
    out = f'<p class="note">{note}</p>'
    if not d.ops:
        return out + table(head, [])
    for category, ops in groupby(d.ops, key=lambda o: o.category):
        out += f"<h3>{esc(category)}</h3>" + "".join(_op_details(o, head) for o in ops)
    return out


def _eff_cell(rec: dict[str, Any], time_us: float) -> str:
    """One case's efficiency: how much of this card's measured peak it reached, and the rate
    it ran at. A case under the launch floor says so instead: nothing about the card's peaks
    limits it."""
    e = roofline.efficiency(rec, time_us)
    if not e:
        return muted("—")
    if e["resource"] == roofline.LAUNCH:
        return muted(f"{RESOURCE[roofline.LAUNCH]}绑定")
    if not e["efficiency"]:
        return muted("—")
    rate = ""
    if e["achieved"]:
        unit = "TB/s" if e["unit"] == "B/s" else "TFLOPS"
        rate = f'<span class="muted">（{f_val(e["achieved"], 1e12)} {unit}）</span>'
    return f_ratio(e["efficiency"]) + ("" if e["certain"] else "*") + rate


def _op_details(o: Op, head: list[tuple[str, str]]) -> str:
    verdicts = o.verdicts

    def row(c: dict[str, Any]) -> list[str]:
        cells = [esc(c["id"]), esc(f_dims(c["dims"]))]
        if c["id"] in verdicts:
            ratio, mere, mare = o.errors(c["id"])
            cells += [
                verdict_cell(verdicts[c["id"]]),
                f_ratio(ratio),
                f_err(mere),
                f_err(mare),
            ]
        else:
            cells += [muted("未测精度"), muted("—"), muted("—"), muted("—")]
        r = o.perf.get(c["id"])
        if r is None:
            return [*cells, muted("—")]
        t = device_time_us(r)
        if t is None:  # the reason spans the time columns
            return [*cells, f'<span class="warn">无效：{esc(_why_invalid(r))}</span>']
        return [*cells, f_us(t), _eff_cell(r, t)]

    summary = (
        f'<span class="id">{esc(o.id)}</span>'
        + _display_name(o)
        + f'<span class="count">{len(o.prec)} 个精度用例 · {len(o.perf)} 个性能用例</span>'
        + _issues_cell(o)
    )
    body = table(head, _grouped(o.cases(), row))
    if o.not_passed:
        body += (
            '<p class="note"><b>没过的：</b>'
            + "；".join(esc(_not_passed(r)) for r in o.not_passed)
            + "</p>"
        )
    if partial := _partial(o):
        body += (
            f'<p class="note"><b>缺分布的：</b>{esc(partial)}。'
            f"每个用例要在 {'、'.join(DISTRIBUTIONS)} 三档输入分布上都测过、都过，才算这个用例通过。</p>"
        )
    if o.row_dependent:
        body += (
            '<p class="note"><b>行位置会改变结果、但在精度标准之内的：</b>'
            + "；".join(esc(_row_dependent(r)) for r in o.row_dependent)
            + "。把输入的行打乱顺序后结果不逐位相同，按精度标准判仍然通过：同一个 token 和不同的请求拼在一起时，结果会有这么大的差别。</p>"
        )
    return f'<details class="op" id="op-{esc(o.id)}"><summary>{summary}</summary>{body}</details>'


def _precision_rule(d: Data) -> str:
    """The acceptance standard in words; a warning when some records predate it."""
    text = (
        "按统计相对误差判定，阈值只随输出数据类型变，不分算子。"
        "参考实现在 CPU 上以 fp64 算出金标，再按被测精度在 CPU 上算一份同精度参考；"
        "金标先舍入到输出类型再比。相对误差 = |输出 − 金标| ÷ (|金标| + 1e-7)，MERE 是平均值，MARE 是最大值。<br>"
        "① NaN 的位置必须和金标一致；只有一边是 Inf 时按该类型的最大有限值比。"
        "② MERE &lt; T 且 MARE &lt; 10T 直接通过（bf16 的 T = 2⁻⁷，fp16 2⁻¹⁰，fp32 2⁻¹³）。"
        "③ 否则分三类位置，三类都过才算过：小值（|金标| 低于小值阈值，且输出没有越过相消边界）和相消位置数超限的元素个数，"
        "被测不得超过同精度参考的 2 倍（参考为 0 时按 1 算）；其余位置要么 MERE、MARE 达标，"
        "要么 MARE 不超过同精度参考的 5 倍且 MERE 不超过 1.5 倍。"
        "同精度参考自身不可用时记为出错，不算被测实现不过。"
    )
    rulers: dict[str, set[str]] = {}  # operators judged against a baseline ruler, by ruler
    for r in d.prec:
        if r.get("same_precision_device") == "baseline":
            b = r.get("baseline") or {}
            ruler = (
                f"{b.get('device')} 上 {b.get('impl')} 的实测（torch {b.get('torch')}，"
                f"录于 {str(b.get('created_at') or '')[:10]}）"
                if b
                else "基线卡的实测（这批记录里没有可用的尺子）"
            )
            rulers.setdefault(ruler, set()).add(r["operator"]["id"])
    for ruler, ops in sorted(rulers.items()):
        text += (
            f"<br>矩阵单元上的归约（{esc('、'.join(sorted(ops)))}）第 ③ 步不和 CPU 同精度参考比，"
            f"改和基线卡在同一份输入上的误差统计比：{esc(ruler)}；比值上限相同。"
            "张量核的累加误差比 CPU 的 fp32 累加大得多，拿 CPU 当尺子连基线卡自己都不过。"
        )
    bench = sorted({r["operator"]["id"] for r in d.prec if r.get("same_precision") == "bench"})
    if bench:
        text += (
            f"<br>由几个 kernel 串成的算子（{esc('、'.join(bench))}）的同精度参考，"
            "在 kernel 之间按被测精度传递的中间结果处同样舍入，金标不变；"
            "不舍入的参考比任何不融合的实现都准，标准会把 kernel 边界的取整判成不过。"
            "原地更新的状态池只比本次调用写的槽，其余的槽必须逐位不变。"
        )
    if any(not r.get("standard") for r in d.prec):
        text += '<br><span class="warn">这批结果里有按旧口径判定的精度记录（没有 MERE、MARE），需要重跑。</span>'
    return text


def _hardware(dev: dict[str, Any], records: list[dict[str, Any]]) -> str:
    return (
        f"{esc(dev.get('name'))}（型号 {esc(dev.get('model'))}），{_cards(records)}；"
        f"驱动 {esc(dev.get('driver_version'))}"
    )


def _cards(records: list[dict[str, Any]]) -> str:
    """How many cards the records were measured on. A run spread over several cards takes
    them to be alike; their launch floors are shown, in red when they are not."""
    cards = {
        (d.get("index", 0), str(d.get("uuid") or "")): card_name(d)
        for r in records
        if (d := r.get("device"))
    }
    if len(cards) <= 1:
        return "单卡"
    text = f"{len(cards)} 张卡（{esc('、'.join(cards[k] for k in sorted(cards)))}），每个用例在其中一张上测"
    floors = [c["floor_us"] for c in card_floors(records)]
    if len(floors) > 1:
        lo, hi = min(floors), max(floors)
        text += f"；各卡的下发地板 {lo:.2f} – {hi:.2f} µs"
        if hi / lo - 1 > CARD_SPREAD_LIMIT:
            text += (
                f'，<span class="warn">相差 {100 * (hi / lo - 1):.0f}%：只有几微秒的小用例，'
                "结果和它在哪张卡上测有关</span>"
            )
    return text


def _software(records: list[dict[str, Any]]) -> str:
    """The environment of every record, merged: PyTorch and the image in the open, the loaded
    packages folded away. A package, PyTorch or image seen with more than one value means the
    records come from different environments, and is shown in red outside the fold."""
    seen: dict[str, set[str]] = defaultdict(set)
    torch_v: set[str] = set()
    images: set[str] = set()
    for r in records:
        sw = r.get("software") or {}
        if sw.get("torch"):
            torch_v.add(str(sw["torch"]))
        if sw.get("container_image"):
            images.add(str(sw["container_image"]))
        for k, v in (sw.get("packages") or {}).items():
            seen[k].add(str(v))

    def values(vs: set[str]) -> str:
        text = esc(" / ".join(sorted(vs)))
        return f'<span class="warn">{text}</span>' if len(vs) > 1 else text

    out = f"PyTorch {values(torch_v)}" if torch_v else ""
    if images:
        out += f"；镜像 {values(images)}"
    mixed = [k for k in sorted(seen) if len(seen[k]) > 1]
    if len(torch_v) > 1 or len(images) > 1 or mixed:
        out += '<br><span class="warn">这些结果来自不同的环境'
        out += f"（版本不一的包：{esc('、'.join(mixed))}）" if mixed else ""
        out += "</span>"
    if seen:
        pkgs = "、".join(f"{esc(k)} {values(seen[k])}" for k in sorted(seen))
        out += (
            f'<details class="pkgs"><summary>加载的第三方包（{len(seen)} 个）</summary>'
            f"{pkgs}</details>"
        )
    return out or NOT_TESTED


def _impls(records: list[dict[str, Any]]) -> str:
    """The code path, then each operator's implementation on it, folded once there are
    several (one per operator)."""
    names = sorted(
        {
            (r["impl"]["name"], r["impl"].get("note") or "", r["impl"].get("compute_format") or "")
            for r in records
        }
    )
    if not names:
        return NOT_TESTED
    stacks = "、".join(sorted({impl_stack(r) for r in records}))
    # The declared format is the peak the efficiency was divided by, so it belongs with the
    # implementation it describes.
    each = "<br>".join(
        f"<b>{esc(n)}</b>：{esc(note)}" + (f"（计算格式 {esc(fmt)}）" if fmt else "")
        for n, note, fmt in names
    )
    if len(names) == 1:
        return f"代码路径 <b>{esc(stacks)}</b><br>{each}"
    return (
        f"代码路径 <b>{esc(stacks)}</b>"
        f'<details class="pkgs"><summary>各算子的实现（{len(names)} 个）</summary>{each}</details>'
    )


def sec_conditions(d: Data, public: bool) -> str:
    r0 = (d.perf + d.prec + d.records)[0]
    excl = [r.get("exclusivity") or {} for r in d.prec + d.perf]
    if excl and all(e.get("evidence") for e in excl):
        alone = (
            "测量前后读取设备进程列表，除本进程外没有其他计算进程。"
            if not any(e.get("other_processes_seen") for e in excl)
            else "<b>测量期间设备上有其他计算进程</b>，结果可能受干扰。"
        )
    else:
        alone = "<b>拿不到可信的设备进程列表，无法证明测量期间独占设备。</b>"
    n_valid = sum(_valid(r) for r in d.perf)
    physical = [
        ((r.get("integrity") or {}).get("checks") or {}).get("physical") or {} for r in d.perf
    ]
    bandwidth_checked = bool(physical) and all(
        c.get("physical_sol_us") is not None for c in physical
    )
    integrity = (
        f"{n_valid} / {len(d.perf)} 个性能用例通过：计时路径的输出与计时前一致；改动输入后输出随之变化；"
        "耗时不快于单个 kernel 的下发地板"
        + (
            "，也不快于按理论显存带宽算出的下限。"
            if bandwidth_checked
            else "。拿不到这张卡的理论显存带宽，没有做带宽下限检查。"
        )
    )
    if d.controls:
        caught = sum(not _valid(r) for r in d.controls)
        integrity += f"故意不依赖输入的对照实现 {caught} / {len(d.controls)} 次被判无效。"
    recipes = sorted({f for r in d.perf if (f := recipe_family(r))})
    rows = [
        ("被测硬件", _hardware(d.device, d.prec + d.perf)),
        ("软件", _software(d.prec + d.perf)),
        ("被测实现", _impls(d.prec + d.perf)),
    ]
    rows += [
        ("独占", alone),
        ("有效性检查", integrity),
        (
            "耗时口径",
            "算子单次调用在卡上执行的时间，不含 CPU 发起调用的开销。<br>"
            + ("<br>".join(RECIPE_TEXT[f] for f in recipes) or NOT_TESTED),
        ),
        (
            "效率与规格",
            "规格只用实测值和设备自报的理论显存带宽，不收录厂商标称值："
            "峰值是这张卡自己测出来的，实测条件和被测算子一致。" + EFF_RULE,
        ),
        (
            "精度判定",
            _precision_rule(d),
        ),
        (
            "输入",
            "在 CPU 上按固定种子生成后拷到设备，每张卡拿到逐位相同的输入。三档分布（常规、离群、边界）是合成的，不覆盖真实模型跑出来的激活分布，这是已知没有覆盖的一项。",
        ),
        (
            "注意",
            "几微秒的小用例，同一张卡上不同进程测得的耗时可相差一成以上。",
        ),
    ]
    if not public:
        rows.append(("主机（内部）", esc((r0.get("host") or {}).get("hostname"))))
    return kv(rows)


# ---------------------------------------------------------------- page


def page(
    title: str,
    meta: str,
    sections: list[tuple[str, str]],
    body: dict[str, str],
    sources: list[tuple[str, list[str]]],
    public: bool,
) -> str:
    """The self-contained HTML page both reports share: header, numbered sections, and a
    footer naming every file the numbers came from, with its hash."""
    html_sections = "".join(
        f'<section id="{sid}"><h2><span class="num">{i:02d}</span>{esc(t)}</h2>{body[sid]}</section>'
        for i, (sid, t) in enumerate(sections, 1)
    )
    badge = (
        '<span class="badge">对外发布版</span>'
        if public
        else '<span class="badge internal">内部版</span>'
    )
    files = "；".join(
        f"{esc(tag)}{esc(pathlib.Path(p).name)}"
        f"（sha256 {hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:12]}…）"
        for tag, group in sources
        for p in group
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="generator" content="etude {esc(__version__)}; report_format_version {REPORT_FORMAT_VERSION}">
<title>{esc(title)}</title><style>
{CSS}</style></head>
<body><div class="page">
<header><div class="kicker">etude · 大模型推理算子测试</div>
<h1>{esc(title)}{badge}</h1>
<div class="meta">{meta}
<span>etude <b>{esc(__version__)}</b></span><span>报告格式 <b>v{REPORT_FORMAT_VERSION}</b></span></div></header>
{html_sections}
<footer>每个数都出自这些结构化结果：{files}。工具、公开 shape 集和命令全部公开，可在任何人的机器上复现。</footer>
</div></body></html>
"""


def dates_span(records: list[dict[str, Any]]) -> str:
    dates = sorted({r["created_at"][:10] for r in records})
    return " – ".join(dict.fromkeys([dates[0], dates[-1]]))


def build_report(paths: list[str], public: bool = False) -> tuple[str, list[str]]:
    records = read_jsonl(paths)
    if not records:
        raise ValueError("no records")
    if public:
        reasons = public_mod.gate(records)
        if reasons:
            raise public_mod.Unpublishable("cannot publish:\n  " + "\n  ".join(reasons))
        records = public_mod.redact(records)
    d = Data(records)
    body = {
        "conclusion": sec_conclusion(d),
        "specs": sec_specs(d),
        "operators": sec_operators(d),
        "details": sec_details(d),
        "conditions": sec_conditions(d, public),
    }
    dev = d.device
    n_repo = len(repo_operators())
    title = f"{dev.get('vendor') or ''} {dev.get('model')} 算子测试报告".strip()
    meta = (
        f"<span>算子 <b>{len(d.ops)}{f' / {n_repo}' if n_repo else ''}</b></span>"
        f"<span>代码路径 <b>{esc(d.chip.stack or '—')}</b></span>"
        f"<span>测量日期 <b>{esc(dates_span(records))}</b></span>"
    )
    doc = page(title, meta, SECTIONS, body, [("", paths)], public)
    notes = ["public: host details and local paths removed"] if public else []
    return doc, notes
