"""spec / compare / bench end to end on the CPU through a fake backend (tests/fakes.py).

What runs for real: the session, provenance, record assembly and schema check, the
precision comparison, the integrity checks and the negative control. Timing numbers are
host-clock noise and are not asserted.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from fakes import IMPL_SOURCE, CpuBackend  # noqa: E402
from maestro_etude import EtudeError, perf, precision, spec  # noqa: E402
from maestro_etude.impls import load_impl, negative_control, reference_impl  # noqa: E402
from maestro_etude.operators import load_operator  # noqa: E402
from maestro_etude.results import read_jsonl  # noqa: E402
from maestro_etude.session import Session  # noqa: E402

CASES = ["kimik3-decode-t32", "glm53flash-decode-t1"]


@pytest.fixture
def impl(tmp_path):
    p = tmp_path / "impl.py"
    p.write_text(IMPL_SOURCE)
    return load_impl(p)


def test_compare_writes_one_passing_record_per_case_and_distribution(tmp_path, impl):
    op = load_operator("rms_norm_bf16")
    cases = [c for c in op.shapes.cases if c["id"] in CASES]
    with Session(CpuBackend()) as s:
        precision.run(s, op, impl, cases, ("basic", "outlier", "boundary"))
    out = tmp_path / "precision.jsonl"
    assert s.write(out) == 6  # the writer raises if a record fails the schema
    recs = read_jsonl([out])
    assert {r["result"]["verdict"] for r in recs} == {"pass"}
    assert all(r["seed"] is not None and r["golden_device"] == "cpu" for r in recs)
    # the row-permutation check ran once, on the first basic case with enough rows
    assert sum("token_independence" in r["result"] for r in recs) == 1
    assert all(r["exclusivity"]["evidence"] for r in recs)


def test_bench_times_the_impl_and_catches_the_negative_control(tmp_path, impl):
    op = load_operator("rms_norm_bf16")
    impls = [impl, reference_impl(op), negative_control(op)]
    cfg = perf.BenchConfig(samples=4, rounds=2, cooldown_s=0, host_samples=3, control_cases=1)
    with Session(CpuBackend()) as s:
        perf.run(s, op, impls, case_patterns=CASES[:1], config=cfg)
    out = tmp_path / "perf.jsonl"
    assert s.write(out) == 3
    by_role = {r["impl"]["role"]: r for r in read_jsonl([out])}
    for role in ("under_test", "reference"):
        checks = by_role[role]["integrity"]["checks"]
        assert by_role[role]["error"] is None
        assert checks["replay_matches_eager"] and checks["input_responsive"], role
        assert by_role[role]["timing"]["recipe"] == "graph_l2flush_diff"
    ctl = by_role["negative_control"]["integrity"]
    assert not ctl["valid"]
    assert "output did not change under any input perturbation" in ctl["problems"]
    assert by_role["negative_control"]["derived"] == {}


def test_spec_records_skipped_items_with_their_reason(tmp_path):
    items = ["gemm_tf32", "fp32_simt", "hbm_read", "p2p_unidirectional", "launch_graph"]
    with Session(CpuBackend()) as s:
        spec.run(s, items=items, cooldown_s=0)
    out = tmp_path / "spec.jsonl"
    assert s.write(out) == len(items)
    by_item = {r["item"]: r for r in read_jsonl([out])}
    assert by_item["gemm_tf32"]["status"] == "not_implemented"
    assert "TF32" in by_item["fp32_simt"]["reason"]
    assert by_item["hbm_read"]["status"] == "not_implemented"
    assert by_item["p2p_unidirectional"]["status"] == "not_measured"  # no peer device
    assert by_item["launch_graph"]["status"] == "measured"


def test_session_refuses_a_backend_without_a_device():
    with pytest.raises(EtudeError, match="no usable device"):
        Session(CpuBackend(usable=False))


def test_blind_process_list_is_not_exclusivity_evidence(tmp_path, impl):
    op = load_operator("rms_norm_bf16")
    case = [c for c in op.shapes.cases if c["id"] == CASES[1]]
    with Session(CpuBackend(list_processes=False)) as s:
        precision.run(s, op, impl, case, ("basic",))
    s.write(tmp_path / "p.jsonl")
    (rec,) = read_jsonl([tmp_path / "p.jsonl"])
    assert rec["exclusivity"]["evidence"] is False
    assert "process list unavailable" in rec["exclusivity"]["reasons"][0]


def test_bench_refuses_a_backend_it_cannot_time_on():
    class NoTiming(CpuBackend):
        def supports_graph(self, dev):
            return False

    with Session(NoTiming()) as s, pytest.raises(EtudeError, match="cannot time"):
        perf.Bench(s.backend, s.device, perf.BenchConfig())


def test_a_pdl_launch_floor_lowers_the_guard_floor(tmp_path, impl):
    # A kernel launched with PDL overlaps the one ahead and can beat the ordinary floor
    # (sgl_kernel.rmsnorm on H20-3e), so where the backend can launch that way the guard uses
    # the lower of the two floors, and the record keeps both.
    class WithPdl(CpuBackend):
        def pdl_noop(self, dev):
            tiny = torch.zeros(1, device=dev)

            def call():
                return tiny.add_(1.0)

            return call

    cfg = perf.BenchConfig(samples=4, rounds=2, cooldown_s=0, host_samples=3)
    with Session(WithPdl()) as s:
        bench = perf.Bench(s.backend, s.device, cfg)
        assert bench.floor_pdl_us is not None
        assert bench.guard_floor_us == min(bench.floor_us, bench.floor_pdl_us)
        perf.run(s, load_operator("rms_norm_bf16"), [impl], case_patterns=CASES[:1], config=cfg)
    out = tmp_path / "perf.jsonl"
    s.write(out)
    rec = read_jsonl([out])[0]
    assert rec["roofline"]["launch_floor_pdl_us"] is not None
    guard = rec["integrity"]["checks"]["physical"]["launch_floor_us"]
    assert guard == min(rec["roofline"]["launch_floor_us"], rec["roofline"]["launch_floor_pdl_us"])


def test_without_pdl_the_guard_uses_the_ordinary_floor():
    with Session(CpuBackend()) as s:
        bench = perf.Bench(s.backend, s.device, perf.BenchConfig(samples=4, rounds=2))
    assert bench.floor_pdl_us is None
    assert bench.guard_floor_us == bench.floor_us


INPLACE_REFERENCE = """
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x):
        return x.mul_(2.0).add_(1.0)
"""
INPLACE_INPUTS = """
import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")


def make_inputs(dims, *, dist, generator, device="cpu"):
    return {"x": torch.randn((dims["t"], dims["h"]), generator=generator).to(device)}
"""


def inplace_operator(root, tokens='tokens = ["x"]'):
    """An operator that writes its input in place and returns it."""
    d = root / "scale_inplace_f32"
    d.mkdir()
    (d / "operator.toml").write_text(
        'id = "scale_inplace_f32"\nprecision_class = "reduction"\ndominant_resource = "hbm"\n'
        f'token_independent = true\n[io]\ninputs = ["x"]\n{tokens}\noutputs = ["y"]\n'
        'mutates = ["x"]\n'
    )
    (d / "reference.py").write_text(INPLACE_REFERENCE)
    (d / "inputs.py").write_text(INPLACE_INPUTS)
    case = {"id": "c", "stage": "decode", "dims": {"t": 8, "h": 16}, "init": {}}
    (d / "shapes.json").write_text(json.dumps({"shape_set": "public", "cases": [case]}))
    impl = root / "impl.py"
    impl.write_text(INPLACE_REFERENCE + 'ETUDE_STATE = "native"\nETUDE_NOTE = "x"\n')
    return load_operator("scale_inplace_f32", [root]), load_impl(impl)


def test_an_in_place_operator_hands_every_run_the_same_inputs(tmp_path):
    """The references and the implementation each get their own copy: run on one shared
    copy, the implementation would start from what the reference left (2x + 1 twice)."""
    op, impl = inplace_operator(tmp_path)
    with Session(CpuBackend()) as s:
        precision.run(s, op, impl, op.shapes.cases, ("basic",))
    s.write(tmp_path / "p.jsonl")
    (rec,) = read_jsonl([tmp_path / "p.jsonl"])
    assert rec["result"]["verdict"] == "pass", rec["result"]
    assert rec["result"]["token_independence"]["passed"]


STATE_REFERENCE = """
import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x, s):
        s.mul_(0.5).add_(x)
        return x * 2.0
"""


def state_operator(root, impl_body):
    """An operator that returns one tensor and writes a state input in place, as KDA's decode
    step returns its output and writes the recurrent state back."""
    d = root / "state_inplace_f32"
    d.mkdir()
    (d / "operator.toml").write_text(
        'id = "state_inplace_f32"\nprecision_class = "reduction"\ndominant_resource = "hbm"\n'
        'token_independent = true\n[io]\ninputs = ["x", "s"]\ntokens = ["x", "s"]\n'
        'outputs = ["y"]\nmutates = ["s"]\n'
    )
    (d / "reference.py").write_text(STATE_REFERENCE)
    (d / "inputs.py").write_text(
        INPLACE_INPUTS.replace(
            'return {"x": torch.randn((dims["t"], dims["h"]), generator=generator).to(device)}',
            'x = torch.randn((dims["t"], dims["h"]), generator=generator)\n'
            '    s = torch.randn((dims["t"], dims["h"]), generator=generator)\n'
            '    return {"x": x.to(device), "s": s.to(device)}',
        )
    )
    case = {"id": "c", "stage": "decode", "dims": {"t": 8, "h": 16}, "init": {}}
    (d / "shapes.json").write_text(json.dumps({"shape_set": "public", "cases": [case]}))
    impl = root / "impl.py"
    impl.write_text(
        "import torch.nn as nn\n\n\nclass Model(nn.Module):\n    def forward(self, x, s):\n"
        f"        {impl_body}\n        return x * 2.0\n"
        'ETUDE_STATE = "native"\nETUDE_NOTE = "x"\n'
    )
    return load_operator("state_inplace_f32", [root]), load_impl(impl)


@pytest.mark.parametrize(
    "body, verdict", [("s.mul_(0.5).add_(x)", "pass"), ("s.mul_(0.5).add_(x * 1.01)", "fail")]
)
def test_the_state_an_operator_writes_in_place_is_judged_like_an_output(tmp_path, body, verdict):
    """The returned tensor is right either way; only the state written back tells them
    apart. It is compared under its io.mutates name."""
    op, impl = state_operator(tmp_path, body)
    with Session(CpuBackend()) as s:
        precision.run(s, op, impl, op.shapes.cases, ("basic",))
    s.write(tmp_path / "p.jsonl")
    (rec,) = read_jsonl([tmp_path / "p.jsonl"])
    res = rec["result"]
    assert res["verdict"] == verdict, res
    assert [o["name"] for o in res["outputs"]] == ["y", "s"]
    if verdict == "fail":
        assert res["reason"].startswith("s:")
    else:
        assert res["token_independence"]["passed"]


POOL_REFERENCE = """
import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x, s, i):
        i = i.long()
        s.index_copy_(0, i, s.index_select(0, i) * 0.5 + x)
        return x * 2.0


class Bench(Model):
    calls = 0

    def forward(self, x, s, i):
        Bench.calls += 1
        return super().forward(x, s, i)
"""


def pool_operator(root, impl_body):
    """An operator whose state sits in a pool of slots (slot 0 unused, as vLLM's null block),
    each request's named by an index input, as KDA's decode step keeps its states."""
    d = root / "pool_inplace_f32"
    d.mkdir()
    (d / "operator.toml").write_text(
        'id = "pool_inplace_f32"\nprecision_class = "reduction"\ndominant_resource = "hbm"\n'
        'token_independent = true\n[io]\ninputs = ["x", "s", "i"]\ntokens = ["x", "i"]\n'
        'outputs = ["y"]\nmutates = ["s"]\n[io.pools]\ns = "i"\n'
        '[precision]\nsame_precision = "bench"\nsame_precision_reason = "test"\n'
    )
    (d / "reference.py").write_text(POOL_REFERENCE)
    (d / "inputs.py").write_text(
        INPLACE_INPUTS.replace(
            'return {"x": torch.randn((dims["t"], dims["h"]), generator=generator).to(device)}',
            'x = torch.randn((dims["t"], dims["h"]), generator=generator)\n'
            '    s = torch.randn((dims["t"] + 1, dims["h"]), generator=generator)\n'
            '    i = torch.arange(1, dims["t"] + 1, dtype=torch.int32)\n'
            '    return {"x": x.to(device), "s": s.to(device), "i": i.to(device)}',
        )
    )
    case = {"id": "c", "stage": "decode", "dims": {"t": 8, "h": 16}, "init": {}}
    (d / "shapes.json").write_text(json.dumps({"shape_set": "public", "cases": [case]}))
    impl = root / "impl.py"
    impl.write_text(
        "import torch.nn as nn\n\n\nclass Model(nn.Module):\n    def forward(self, x, s, i):\n"
        f"        i = i.long()\n        {impl_body}\n        return x * 2.0\n"
        'ETUDE_STATE = "native"\nETUDE_NOTE = "x"\n'
    )
    return load_operator("pool_inplace_f32", [root]), load_impl(impl)


GOOD_POOL = "s.index_copy_(0, i, s.index_select(0, i) * 0.5 + x)"


def test_a_pool_is_judged_on_its_named_slots_against_the_bench_reference(tmp_path):
    """The written slots are compared in request order, so the row-permutation check moves
    them with the index; the same-precision run goes through reference.py's Bench."""
    op, impl = pool_operator(tmp_path, GOOD_POOL)
    with Session(CpuBackend()) as s:
        precision.run(s, op, impl, op.shapes.cases, ("basic",))
    s.write(tmp_path / "p.jsonl")
    (rec,) = read_jsonl([tmp_path / "p.jsonl"])
    res = rec["result"]
    assert res["verdict"] == "pass", res
    assert [o["name"] for o in res["outputs"]] == ["y", "s"]
    assert res["outputs"][1]["total"] == 8 * 16  # the named slots, not the pool
    assert res["token_independence"]["passed"] and res["token_independence"]["bitwise"]
    assert rec["same_precision"] == "bench" and op.reference.Bench.calls == 1


def test_a_slot_the_index_does_not_name_must_come_back_unchanged(tmp_path):
    """Slot 0 belongs to no request (vLLM's null block): writing it fails the case even
    when every named slot is right."""
    op, impl = pool_operator(tmp_path, GOOD_POOL + "\n        s[0].mul_(0.5)")
    with Session(CpuBackend()) as s:
        precision.run(s, op, impl, op.shapes.cases, ("basic",))
    s.write(tmp_path / "p.jsonl")
    (rec,) = read_jsonl([tmp_path / "p.jsonl"])
    res = rec["result"]
    assert res["verdict"] == "fail"
    assert res["flags"] == ["unwritten_slots_changed"]
    assert res["reason"] == "wrote slots its index does not name: s: 1 slots"


def test_an_index_below_zero_names_no_slot_to_hold_unchanged():
    """A padded choice is -1, not the last slot: a run is not charged with the slot at the
    end of the pool because the index ends in -1, and the slots it does name are exempt
    however the index is shaped."""
    import types

    import torch

    op = types.SimpleNamespace(pools={"s": "i"})
    before = {
        "s": torch.arange(5 * 2, dtype=torch.float32).reshape(5, 2),
        "i": torch.tensor([[-1, 0], [1, -1]], dtype=torch.int32),
    }
    after = {"s": before["s"].clone(), "i": before["i"]}
    assert precision.unwritten_slots_changed(op, before, after) == []

    after["s"][0] = -1.0  # a slot the index names: its own request's state
    assert precision.unwritten_slots_changed(op, before, after) == []

    after["s"][4] = -1.0  # the last slot, which -1 does not name
    assert precision.unwritten_slots_changed(op, before, after) == ["s: 1 slots"]


def test_writing_an_input_the_operator_does_not_declare_fails(tmp_path):
    """vLLM's convolution update writes its output over its input unless given `out`: right
    once, but the timed calls would each start from the previous call's output."""
    # written and put back, not quite: the output still passes, the input is not the same bits
    op, impl = pool_operator(tmp_path, GOOD_POOL + "\n        x.add_(0.5).sub_(0.5)")
    with Session(CpuBackend()) as s:
        precision.run(s, op, impl, op.shapes.cases, ("basic",))
    s.write(tmp_path / "p.jsonl")
    (rec,) = read_jsonl([tmp_path / "p.jsonl"])
    res = rec["result"]
    assert res["verdict"] == "fail" and "undeclared_input_written" in res["flags"]
    assert res["reason"] == "wrote inputs the operator does not declare in io.mutates: x"


def test_each_failed_check_keeps_its_reason(tmp_path):
    """Wrong numbers and an input written: the record says both, not only the last."""
    op, impl = pool_operator(tmp_path, GOOD_POOL + "\n        x.add_(0.5)")
    with Session(CpuBackend()) as s:
        precision.run(s, op, impl, op.shapes.cases, ("basic",))
    s.write(tmp_path / "p.jsonl")
    (rec,) = read_jsonl([tmp_path / "p.jsonl"])
    res = rec["result"]
    assert res["verdict"] == "fail" and "undeclared_input_written" in res["flags"]
    first, second = res["reason"].split("; ")
    assert first.startswith("y: ") and second.endswith("io.mutates: x")


def test_a_token_independent_operator_must_name_its_token_inputs(tmp_path):
    op, impl = inplace_operator(tmp_path, tokens="")
    with Session(CpuBackend()) as s, pytest.raises(EtudeError, match="io.tokens"):
        precision.run(s, op, impl, op.shapes.cases, ("basic",))


def test_an_index_operator_is_judged_without_a_same_precision_reference(tmp_path):
    """Two different reasons leave a case without a CPU reference, and only one of them makes
    it an error. The index class runs none because a selection is exact in every width; the
    ruler mode runs none because the baseline card is the reference, and then a case with no
    ruler entry has nothing to check its dtype and shape against. Reading the first as the
    second turned every record of this operator into an error once."""
    op = load_operator("indexer_topk_fp32")
    smallest = min(op.shapes.cases, key=lambda c: c["dims"]["num_rows"] * c["dims"]["num_keys"])
    with Session(CpuBackend()) as s:
        precision.run(s, op, reference_impl(op), [smallest], ("basic",))
    out = tmp_path / "precision.jsonl"
    assert s.write(out) == 1
    (rec,) = read_jsonl([out])
    assert rec["result"]["verdict"] == "pass", rec["result"].get("reason")
    o = rec["result"]["outputs"][0]
    assert o["overlap"] == 1.0 and o["rows_differing"] == 0 and o["out_of_window"] == 0
