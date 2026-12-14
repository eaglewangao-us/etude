"""Fixed-format comparison report: one reference result and any number of others, side by
side.

Each result is one card running one code path (compare_chips.load_chip), and has its own
single-card report showing what was measured. This page only sets them against the
reference: per stage how many operators each is faster or slower on, how much of a gap the
two cards' measured peaks explain and how much the implementations, and case by case. It
reads the same whether two results differ in card or in
code path (vLLM against SGLang on one H20-3e).

Every ratio is against the reference, never between two of the others: a ratio has one
denominator, and the reader chooses it by choosing the reference.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any

from maestro_etude import compare_chips, roofline
from maestro_etude.report import public as public_mod
from maestro_etude.report.html import (
    EFF_RULE,
    NOT_TESTED,
    RECIPE_TEXT,
    RESOURCE,
    SPEC_NOTE,
    STAGE_ORDER,
    Data,
    Op,
    _case_order,
    _display_name,
    _grouped,
    _hardware,
    _impls,
    _software,
    _time_cell,
    dates_span,
    esc,
    f_dims,
    f_ratio,
    f_us,
    kv,
    link,
    median_of,
    muted,
    page,
    para,
    resource_order,
    spec_rows,
    split_line,
    sub,
    table,
)
from maestro_etude.results import device_time_us, read_jsonl, recipe_family, summary_stage

SECTIONS = [
    ("conclusion", "结论"),
    ("specs", "芯片规格"),
    ("operators", "算子对比"),
    ("details", "逐用例对比"),
    ("conditions", "测试条件与口径"),
]

# Bands for an operator's median ratio to the reference. Within a tenth of 1 counts as on
# par: microsecond cases measured in two processes on the same card differ by that much.
PAR = 0.1
BANDS = (
    ("faster", "快一成以上（比值 < 0.9）"),
    ("par", "相差一成以内"),
    ("slower", "慢一成以上（比值 > 1.1）"),
)
NAMED = 3  # operators the conclusion names per comparison, stage and direction

NO_RATIO = {
    compare_chips.MISSING_BASELINE: "参照没有这个用例",
    compare_chips.MISSING_TARGET: "这份结果没有这个用例",
    compare_chips.BASELINE_INVALID: "参照结果无效",
    compare_chips.TARGET_INVALID: "这份结果无效",
    compare_chips.SHAPE_DIFFERS: "两边 shape 不同",
    compare_chips.RECIPE_DIFFERS: "计时配方不同，不能直接比",
    compare_chips.SEMANTICS_DIFFERS: "两边算的不是同一个东西（参考实现、阶段或 dtype 不同）",
}

# A side's precision on a case it timed (compare_chips.precision_of), in words.
PRECISION_STATUS = {
    "fail": "精度不过",
    "error": "精度出错",
    "no_data": "精度无数据",
    "partial": "精度缺分布",
    compare_chips.NOT_JUDGED: "没测精度",
    compare_chips.OTHER_IMPL: "精度测的是另一版实现",
}

QUALIFY_RULE = (
    "只有两边都测得有效耗时、并且两边三档输入分布的精度都测了、都过的用例才计入"
    "各档的算子计数、中位数和规格比 × 效率比：算得不对的结果，耗时没有可比的意义。不计入的用例耗时比照样列在逐用例对比里，"
    "灰字标明原因。"
)

SPLIT_RULE = (
    "耗时比 = 规格比 × 效率比。规格比是同一份计算在两张卡各自实测峰值下的理论耗时之比，"
    "效率比是参照的效率 ÷ 这份结果的效率；两者都大于 1 表示这份结果因为这一项比参照慢："
    "规格比小于 1 是这张卡这项硬件比参照强，效率比大于 1 是这份实现用到自家峰值的比例比参照低。"
    "同一张卡上比两条代码路径时规格比约为 1，耗时比就是效率比。"
    "只拆计入的用例里两边瓶颈是同一种资源、该资源的峰值两边都测了、瓶颈都是确定的（不是缺峰值推定的）、"
    "都不是下发绑定、测的显存峰值相同、两边记的计算量和字节数相同、两边实现声明的计算格式也相同的；"
    "按瓶颈分开取中位数，显存带宽之比和算力之比不是一回事，不放在一起。"
)


def band(ratio: float) -> str:
    if ratio < 1 - PAR:
        return "faster"
    if ratio > 1 + PAR:
        return "slower"
    return "par"


# ---------------------------------------------------------------- data


@dataclass
class Side:
    """One result: the records of one card running one code path, and the files they came
    from."""

    label: str
    paths: list[str]
    d: Data
    # against the reference (empty on the reference itself): compare_chips.compare's rows
    cases: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    groups: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)


class Comparison:
    def __init__(self, ref: Side, others: list[Side]) -> None:
        self.ref = ref
        self.others = others
        for s in others:
            cmp = compare_chips.compare(ref.d.chip, s.d.chip)
            s.cases = {(c["operator"], c["case"]): c for c in cmp["cases"]}
            s.groups = {(g["operator"], g["stage"] or ""): g for g in cmp["groups"]}

    @property
    def sides(self) -> list[Side]:
        return [self.ref, *self.others]

    def ops(self) -> list[str]:
        """Every operator any result has, in the single-card report's order."""
        meta: dict[str, Op] = {}
        for s in self.sides:
            for o in s.d.ops:
                meta.setdefault(o.id, o)
        return sorted(meta, key=lambda i: (meta[i].category, i))

    def op(self, op_id: str) -> Op:
        return next(o for s in self.sides for o in s.d.ops if o.id == op_id)

    def stages(self) -> list[str]:
        seen = {summary_stage(r["case"]) for s in self.sides for r in s.d.perf}
        return [x for x in STAGE_ORDER if x in seen] + sorted(seen - set(STAGE_ORDER) - {""})


def _op_of(s: Side, op_id: str) -> Op | None:
    return next((o for o in s.d.ops if o.id == op_id), None)


def _labels(chips: list[compare_chips.Chip]) -> list[str]:
    """Card and code path; a result that repeats another's (the same card and path measured
    twice) is numbered, so every column has its own name."""
    out: list[str] = []
    for c in chips:
        label, n = c.label, 2
        while label in out:
            label, n = f"{c.label}（{n}）", n + 1
        out.append(label)
    return out


# ---------------------------------------------------------------- sections


def sec_conclusion(c: Comparison) -> str:
    """Who is compared with whom; each result's precision in one line; per comparison and
    stage, how many operators are faster, on par or slower, naming the furthest; and per
    stage and bottleneck, what the cards' peaks and the implementations each account for.
    No single score."""
    out = para(
        "对比",
        f"参照 <b>{esc(c.ref.label)}</b>；"
        + "、".join(f"<b>{esc(s.label)}</b>" for s in c.others)
        + "。比值 = 这份结果的耗时 ÷ 参照的耗时，小于 1 表示比参照快；每份只和参照比，不两两互比。",
    )
    lines = []
    for s in c.sides:
        checked = [o for o in s.d.ops if o.prec]
        if not checked:
            lines.append(f"{esc(s.label)}：{muted('未测精度')}")
            continue
        bad = [o.id for o in checked if o.passed < len(o.prec)]
        line = f"{esc(s.label)}：<b>{len(checked) - len(bad)} / {len(checked)}</b> 个算子全部通过"
        if bad:
            line += "，没全过的 " + "、".join(link(b) for b in bad)
        lines.append(line)
    out += para("精度", "<br>".join(lines) + "<br>" + muted("没过的用例和误差见各自的单卡报告。"))
    return out + _conclusion_coverage(c) + _conclusion_speed(c) + _conclusion_split(c)


def _conclusion_coverage(c: Comparison) -> str:
    """Per comparison and stage, how many cases got how far: in either result, timed validly
    on both sides, qualified on precision (the ones every number below speaks for), and
    split into the cards and the implementations."""
    rows = []
    for s in c.others:
        for st in c.stages():
            gs = [g for (_, stage), g in s.groups.items() if stage == st]
            if not gs:
                continue
            n = {
                k: sum(g.get(k) or 0 for g in gs)
                for k in ("cases", "timed", "compared", "decomposed")
            }
            dropped = sum((g.get("excluded") or {}).get(compare_chips.PRECISION, 0) for g in gs)
            rows.append(
                [
                    esc(s.label),
                    esc(st),
                    str(n["cases"]),
                    str(n["timed"]),
                    f'<span class="warn">{dropped}</span>' if dropped else "0",
                    f"<b>{n['compared']}</b>",
                    str(n["decomposed"]),
                ]
            )
    if not rows:
        return ""
    head = [
        ("对比对象", "id"),
        ("阶段", ""),
        ("用例", "n"),
        ("两边耗时有效", "n"),
        ("其中精度不合格", "n"),
        ("计入", "n"),
        ("可拆规格 × 效率", "n"),
    ]
    return para("覆盖", QUALIFY_RULE) + sub(table(head, rows))


def _conclusion_speed(c: Comparison) -> str:
    rows, named = [], []
    for s in c.others:
        for st in c.stages():
            placed: dict[str, list[tuple[float, str]]] = defaultdict(list)
            for (op, stage), g in s.groups.items():
                if stage != st:
                    continue
                if g["compared"]:
                    placed[band(g["median_ratio"])].append((g["median_ratio"], op))
                else:
                    placed["none"].append((float("nan"), op))
            if not any(placed.values()):
                continue
            rows.append(
                [
                    esc(s.label),
                    esc(st),
                    *(str(len(placed[b])) for b, _ in BANDS),
                    str(len(placed["none"])),
                ]
            )
            parts = [
                f"{what}：" + "、".join(f"{link(op)} {f_ratio(r)}" for r, op in ops[:NAMED])
                for what, ops in (
                    ("慢得最多", sorted(placed["slower"], key=lambda x: (-x[0], x[1]))),
                    ("快得最多", sorted(placed["faster"])),
                )
                if ops
            ]
            if parts:
                named.append(f"<b>{esc(s.label)} · {esc(st)}</b>　" + "；".join(parts))
    head = [
        ("对比对象", "id"),
        ("阶段", ""),
        *((label, "n") for _, label in BANDS),
        ("无法比较", "n"),
    ]
    out = para(
        "快慢",
        "每个算子在每个阶段取各用例耗时比的中位数，按下表数算子；decode、prefill 分开数，"
        "不合成一个数。",
    ) + sub(table(head, rows))
    if named:
        out += sub('<p class="note">' + "<br>".join(named) + "</p>")
    return out


def _conclusion_split(c: Comparison) -> str:
    rows = []
    for s in c.others:
        for st in c.stages():
            by_res: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for (_, stage), g in s.groups.items():
                if stage == st:
                    for res, split in (g.get("splits") or {}).items():
                        by_res[res].append(split)
            for res in sorted(by_res, key=resource_order):
                ss = by_res[res]
                rows.append(
                    [
                        esc(s.label),
                        esc(st),
                        esc(RESOURCE.get(res, res)),
                        str(len(ss)),
                        f_ratio(median_of([x["median_spec_ratio"] for x in ss])),
                        f_ratio(median_of([x["median_efficiency_ratio"] for x in ss])),
                    ]
                )
    if not rows:
        return para("规格与效率", muted("没有能拆开的用例。") + " " + SPLIT_RULE)
    head = [
        ("对比对象", "id"),
        ("阶段", ""),
        ("瓶颈", ""),
        ("拆开的算子", "n"),
        ("规格比中位数", "n"),
        ("效率比中位数", "n"),
    ]
    return para("规格与效率", SPLIT_RULE) + sub(table(head, rows))


def sec_specs(c: Comparison) -> str:
    """Each result's measured peaks in its own column, every other column with its ratio to
    the reference's. Two results on the same card each keep their own column: they may come
    from different spec runs, and each result's efficiencies are against its own."""
    per_side = [spec_rows(s.d) for s in c.sides]
    rows = []
    for i, ref_row in enumerate(per_side[0]):
        cells = [r[i] for r in per_side]
        if not any(x.always or x.value is not None for x in cells):
            continue
        row = [ref_row.name, ref_row.fmt(ref_row.value)]
        for x in cells[1:]:
            cell = x.fmt(x.value)
            if x.ratio and x.value and ref_row.value:
                cell += f'<span class="muted">（{f_ratio(x.value / ref_row.value)}）</span>'
            row.append(cell)
        rows.append(row)
    note = (
        SPEC_NOTE + "<br>括号里是这一列 ÷ 参照：带宽和算力大于 1 表示这一项比参照高，下发地板相反。"
    )
    ref_mem = _memory_peaks(c.ref.d)
    for s in c.others:
        mem = _memory_peaks(s.d)
        if ref_mem and mem and mem != ref_mem:
            note += (
                f'<br><span class="warn">{esc(s.label)} 测的显存峰值和参照不同</span>'
                f"（参照测了 {_mem_names(ref_mem)}，这份测了 {_mem_names(mem)}）："
                "显存带宽绑定的用例不拆规格比 × 效率比，两边的效率也不能直接横比。"
                "两边都跑 etude spec --extended 后可比。"
            )
    head = [("项目", "id"), (f"参照 {c.ref.label}", "n"), *((s.label, "n") for s in c.others)]
    return f'<p class="note">{note}</p>' + table(head, rows, cls="dense")


def _memory_peaks(d: Data) -> frozenset[str]:
    """The memory peaks a result's perf records were computed from (roofline.decompose)."""
    return frozenset().union(*(roofline.memory_peaks_measured(r) for r in d.perf))


def _mem_names(items: frozenset[str]) -> str:
    names = {"hbm_read": "读", "hbm_write": "写", "hbm_copy": "拷贝"}
    return "、".join(names[k] for k in roofline.MEMORY_PEAK_ITEMS if k in items)


def sec_operators(c: Comparison) -> str:
    """One table per stage, one row per operator: the reference's times, and each other
    result's ratios to them, split into the cards and the implementations."""
    note = (
        "每个阶段一张表，每个算子一行，按类别（model_slot 的第一段）分组；点算子名看逐个用例。"
        "参照一列是该阶段各用例耗时的最小 – 最大值，小字是效率中位数；其余每份一列，"
        "是该阶段各用例耗时比的中位数（最小 – 最大），小字把它拆成规格比 × 效率比"
        "（含义见结论；用例的瓶颈不止一种时按瓶颈分行）。"
    )
    head = [
        ("算子", "id"),
        (f"参照 {c.ref.label} 耗时 µs", "n"),
        *((f"{s.label} 耗时比", "n") for s in c.others),
    ]
    out = f'<p class="note">{note}</p>'
    ops = c.ops()
    if not c.stages():  # no perf records on any side: the section stays, and says so
        return out + table(head, [])
    for st in c.stages():
        rows = []
        for category, ids in groupby(ops, key=lambda i: c.op(i).category):
            group = []
            for op_id in ids:
                ref_op = _op_of(c.ref, op_id)
                if not any((o := _op_of(s, op_id)) and st in o.stages() for s in c.sides):
                    continue
                cells = [link(op_id) + _display_name(c.op(op_id))]
                cells.append(
                    _time_cell(ref_op, st)
                    if ref_op and st in ref_op.stages()
                    else muted(NOT_TESTED)
                )
                cells += [_ratio_cell(s.groups.get((op_id, st))) for s in c.others]
                group.append(cells)
            if group:
                rows += [[f"<group>{esc(category)}"], *group]
        out += f"<h3>{esc(st)}</h3>" + table(head, rows, cls="dense")
    return out


def _ratio_cell(g: dict[str, Any] | None) -> str:
    if not g or not g.get("compared"):
        if g and g.get("timed"):  # ratios exist, none of them on cases that qualified
            return muted("没有精度合格的用例")
        return muted("无法比较")
    cell = (
        f"<b>{f_ratio(g['median_ratio'])}</b>"
        f'<span class="muted">（{f_ratio(g["min_ratio"])} – {f_ratio(g["max_ratio"])}）</span>'
    )
    splits = g.get("splits") or {}
    for res in sorted(splits, key=resource_order):
        s = splits[res]
        # "比" on both factors: an efficiency ratio of 1.06 is this result reaching less of
        # its card than the reference does, not more
        prefix = f"{RESOURCE.get(res, res)}：" if len(splits) > 1 else ""
        cell += split_line(
            f"{prefix}规格比 {f_ratio(s['median_spec_ratio'])}"
            f" × 效率比 {f_ratio(s['median_efficiency_ratio'])}"
        )
    return cell


def sec_details(c: Comparison) -> str:
    """Per operator, folded: every case with each result's time and its ratio to the
    reference's."""
    note = (
        "每个算子一块，默认折叠，点开看逐个用例。参照只有耗时；其余每份两列：耗时和对参照的耗时比。"
        "耗时下方小字是效率（受 kernel 下发限制的写明），比值下方小字是规格比 × 效率比。"
        "精度见各自的单卡报告。"
    )
    head = [("用例", "id"), ("维度", "n"), ("参照 µs", "n")]
    for s in c.others:
        head += [(f"{s.label} µs", "n"), ("耗时比", "n")]
    out = f'<p class="note">{note}</p>'
    ops = c.ops()
    if not ops:
        return out + table(head, [])
    for category, ids in groupby(ops, key=lambda i: c.op(i).category):
        out += f"<h3>{esc(category)}</h3>" + "".join(_op_details(c, i, head) for i in ids)
    return out


def _op_details(c: Comparison, op_id: str, head: list[tuple[str, str]]) -> str:
    cases: dict[str, dict[str, Any]] = {}
    for s in c.sides:
        if o := _op_of(s, op_id):
            for case in o.cases():
                cases.setdefault(case["id"], case)

    def perf(s: Side, case_id: str) -> dict[str, Any] | None:
        o = _op_of(s, op_id)
        return o.perf.get(case_id) if o else None

    def row(case: dict[str, Any]) -> list[str]:
        cells = [esc(case["id"]), esc(f_dims(case["dims"])), _time_eff(perf(c.ref, case["id"]))]
        for s in c.others:
            cells.append(_time_eff(perf(s, case["id"])))
            cells.append(_case_ratio(s.cases.get((op_id, case["id"]))))
        return cells

    summary = f'<span class="id">{esc(op_id)}</span>' + _display_name(c.op(op_id))
    body = table(head, _grouped(sorted(cases.values(), key=_case_order), row))
    return f'<details class="op" id="op-{esc(op_id)}"><summary>{summary}</summary>{body}</details>'


def _time_eff(rec: dict[str, Any] | None) -> str:
    if rec is None:
        return muted("—")
    t = device_time_us(rec)
    if t is None:
        return '<span class="warn">无效</span>'
    e = roofline.efficiency(rec, t)
    if not e:
        return f_us(t)
    if e["resource"] == roofline.LAUNCH:
        return f_us(t) + split_line(f"{RESOURCE[roofline.LAUNCH]}绑定")
    if not e["efficiency"]:
        return f_us(t)
    return f_us(t) + split_line(f"效率 {f_ratio(e['efficiency'])}{'' if e['certain'] else '*'}")


def _case_ratio(cc: dict[str, Any] | None) -> str:
    cc = cc or {}
    if cc.get("ratio") is None:
        return muted(NO_RATIO.get(str(cc.get("reason")), "—"))
    if not cc.get("qualified"):  # a diagnostic: shown, counted nowhere
        return muted(f_ratio(cc["ratio"])) + split_line(esc("不计入：" + _unqualified(cc)))
    cell = f"<b>{f_ratio(cc['ratio'])}</b>"
    if cc.get("spec_ratio") is not None:
        cell += split_line(
            f"规格比 {f_ratio(cc['spec_ratio'])} × 效率比 {f_ratio(cc['efficiency_ratio'])}"
        )
    elif cc.get("split_refused") == compare_chips.FORMAT_DIFFERS:
        cell += split_line("两边的计算格式不同，不拆")
    elif cc.get("split_refused") == compare_chips.WORKLOAD_DIFFERS:
        cell += split_line("两边记的计算量或字节数不同，不拆")
    elif cc.get("split_refused") == compare_chips.INFERRED:
        cell += split_line("有一边的瓶颈是推定的（缺实测峰值），不拆")
    return cell


def _unqualified(cc: dict[str, Any]) -> str:
    """Which side's precision kept a ratio out, in words."""
    prec = cc.get("precision") or {}
    parts = [
        f"{who}{PRECISION_STATUS.get(str(prec.get(side)), str(prec.get(side)))}"
        for side, who in (("baseline", "参照"), ("target", "这份结果"))
        if prec.get(side) != "pass"
    ]
    return "，".join(parts)


def sec_conditions(c: Comparison, public: bool) -> str:
    rows = []
    for i, s in enumerate(c.sides):
        tested = s.d.prec + s.d.perf
        rows.append(
            (
                "参照" if i == 0 else f"对比 {i}",
                f"<b>{esc(s.label)}</b><br>{_hardware(s.d.device, tested)}<br>"
                f"{_software(tested)}<br>{_impls(tested)}",
            )
        )
    recipes = sorted({f for s in c.sides for r in s.d.perf if (f := recipe_family(r))})
    rows += [
        (
            "耗时口径",
            "算子单次调用在卡上执行的时间，不含 CPU 发起调用的开销。<br>"
            + ("<br>".join(RECIPE_TEXT[f] for f in recipes) or NOT_TESTED),
        ),
        (
            "比值",
            "比值 = 这份结果的耗时 ÷ 参照的耗时，只在两边算的是同一个东西（参考实现、阶段、dtype、shape 相同）、"
            "计时配方相同、两边都测得有效时给，否则写明原因。"
            + QUALIFY_RULE
            + "规格比 × 效率比还要求两边记的计算量和字节数相同。",
        ),
        ("效率与规格", EFF_RULE + SPLIT_RULE),
        (
            "注意",
            "几微秒的小用例，同一张卡上不同进程测得的耗时可相差一成以上；比值接近 1 时不足以判断快慢。",
        ),
    ]
    if not public:
        hosts = [
            f"{esc(s.label)}：{esc((s.d.records[0].get('host') or {}).get('hostname'))}"
            for s in c.sides
        ]
        rows.append(("主机（内部）", "<br>".join(hosts)))
    return kv(rows)


# ---------------------------------------------------------------- page


def build_compare(
    ref: list[str], others: list[list[str]], public: bool = False
) -> tuple[str, list[str]]:
    """The comparison report of `others` against `ref`, each a list of JSONL files of one
    card running one code path."""
    if not others:
        raise ValueError("nothing to compare the reference with")
    groups = [read_jsonl(ref), *(read_jsonl(p) for p in others)]
    if not all(groups):
        raise ValueError("no records")
    if public:  # every result's numbers are published, so every result passes the gate
        reasons = [x for g in groups for x in public_mod.gate(g)]
        if reasons:
            raise public_mod.Unpublishable("cannot publish:\n  " + "\n  ".join(reasons))
        groups = [public_mod.redact(g) for g in groups]
    data = [Data(g) for g in groups]
    labels = _labels([d.chip for d in data])
    sides = [Side(lb, p, d) for lb, p, d in zip(labels, [ref, *others], data, strict=True)]
    c = Comparison(sides[0], sides[1:])
    body = {
        "conclusion": sec_conclusion(c),
        "specs": sec_specs(c),
        "operators": sec_operators(c),
        "details": sec_details(c),
        "conditions": sec_conditions(c, public),
    }
    models = list(dict.fromkeys(str(d.device.get("model")) for d in data))
    title = f"{' / '.join(models)} 算子对比报告"
    meta = (
        f"<span>参照 <b>{esc(c.ref.label)}</b></span>"
        f"<span>对比 <b>{esc('、'.join(s.label for s in c.others))}</b></span>"
        f"<span>算子 <b>{len(c.ops())}</b></span>"
        f"<span>测量日期 <b>{esc(dates_span([r for g in groups for r in g]))}</b></span>"
    )
    sources = [("参照 ", ref), *((f"{s.label} ", s.paths) for s in c.others)]
    doc = page(title, meta, SECTIONS, body, sources, public)
    notes = ["public: host details and local paths removed"] if public else []
    return doc, notes
