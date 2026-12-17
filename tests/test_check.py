import pytest

pytest.importorskip("torch")

from maestro_etude.checklist import check_operator  # noqa: E402


def test_rms_norm_passes_automatic_checks():
    rows = check_operator("rms_norm_bf16", byte_check_max_elems=1 << 20)
    failed = [r for r in rows if r["ok"] is False]
    assert not failed, failed
    assert any(r["ok"] is None and not r["auto"] for r in rows)  # manual items are listed


def test_gemm_passes_automatic_checks_and_its_bytes_are_checked_though_every_shape_is_large():
    rows = {r["item"]: r for r in check_operator("gemm_bf16")}
    failed = [r for r in rows.values() if r["ok"] is False]
    assert not failed, failed
    # every shape's dims multiply past the CPU limit; the smallest of each init (a bf16 and
    # an fp32 output) is checked all the same
    assert rows["byte counts match what the reference reads and writes"]["detail"].startswith("2/")


def test_kda_passes_automatic_checks_with_its_pools_and_bench_reference():
    rows = {r["item"]: r for r in check_operator("fused_recurrent_kda_bf16")}
    failed = [r for r in rows.values() if r["ok"] is False]
    assert not failed, failed
    pools = "pools name their slots by an index, and the reference leaves the others alone"
    assert rows[pools]["ok"] and rows[pools]["detail"] == "conv_state, ssm_state"
    bench = "the bench reference rounds only below fp64: identical to Model on the golden inputs"
    assert rows[bench]["ok"]


def test_chunk_kda_passes_automatic_checks_with_its_pool_and_bench_reference():
    rows = {r["item"]: r for r in check_operator("chunk_kda_bf16")}
    failed = [r for r in rows.values() if r["ok"] is False]
    assert not failed, failed
    pools = "pools name their slots by an index, and the reference leaves the others alone"
    assert rows[pools]["ok"] and rows[pools]["detail"] == "ssm_state"
    bench = "the bench reference rounds only below fp64: identical to Model on the golden inputs"
    assert rows[bench]["ok"]


def test_the_fp8_block_gemm_passes_automatic_checks_with_its_quantized_weight():
    """The weight and its block scales are inputs, and the operator quantizes the
    activations itself, so the byte counts and the reference's own precision both have to
    hold with a checkpoint's quantized weight on one side."""
    rows = {r["item"]: r for r in check_operator("gemm_fp8_block128")}
    failed = [r for r in rows.values() if r["ok"] is False]
    assert not failed, failed
    assert rows["reference accumulates in the declared precision and meets the standard itself"][
        "ok"
    ]


def _pooled(
    reference: str,
    *,
    indices=None,
    slots: int | None = None,
    tokens=("x", "i"),
    written: bool = True,
):
    """A fake operator with a pool `s` addressed by the index input `i`. `written=False`
    makes it a read-only bank the call picks from, as a MoE layer's expert weights are."""
    import types

    import torch

    ns: dict = {}
    exec("import torch\nimport torch.nn as nn\n" + reference, ns)

    def make_inputs(case, dist, seed, device):
        g = torch.Generator().manual_seed(seed)
        n = 4
        return {
            "x": torch.randn(n, 8, generator=g),
            "s": torch.randn(slots or n + 1, 8, generator=g),
            "i": torch.tensor(indices or list(range(1, n + 1)), dtype=torch.int32),
        }

    return types.SimpleNamespace(
        meta={"precision": {"accumulate": "fp32"}},
        io={"inputs": ["x", "s", "i"], "pools": {"s": "i"}},
        reference=types.SimpleNamespace(Model=ns["Model"], Bench=ns.get("Bench")),
        inputs=types.SimpleNamespace(DISTRIBUTIONS=("basic",)),
        make_inputs=make_inputs,
        outputs=["y"],
        mutates=("s",) if written else (),
        pools={"s": "i"},
        same_precision="cpu",
        tokens=tokens,
        token_independent=True,
    )


POOLED = """
class Model(nn.Module):
    def forward(self, x, s, i):
        i = i.long()
        s.index_copy_(0, i, s.index_select(0, i) * 0.5 + x)
        return x * 2.0
"""


def test_the_topk_indexer_passes_automatic_checks_with_its_ranked_values():
    rows = {r["item"]: r for r in check_operator("indexer_topk_fp32")}
    failed = [r for r in rows.values() if r["ok"] is False]
    assert not failed, failed
    # The two rows the index precision class adds: the inputs its positions rank, and a
    # reference whose own selection does not move between the working precision and fp64.
    named = next(r for k, r in rows.items() if k.startswith("index_over names"))
    assert named["ok"] is True and "logits" in named["detail"]
    same = next(r for k, r in rows.items() if "selects the same values" in k)
    assert same["ok"] is True and "1.0000" in same["detail"]


def test_a_pool_index_must_name_distinct_slots_and_leave_one_out():
    from maestro_etude.checklist import _pool_problems

    assert _pool_problems(_pooled(POOLED), {"init": {}}) == []
    probs = _pool_problems(_pooled(POOLED, indices=[1, 1, 2, 3]), {"init": {}})
    assert any("names a slot twice" in p for p in probs)
    probs = _pool_problems(_pooled(POOLED, indices=[0, 1, 2, 3], slots=4), {"init": {}})
    assert any("none is left to stay unchanged" in p for p in probs)
    probs = _pool_problems(_pooled(POOLED, tokens=("x", "s")), {"init": {}})
    assert any("rows move with their slots" in p for p in probs)
    sloppy = POOLED.replace("return x * 2.0", "s[0].zero_()\n        return x * 2.0")
    probs = _pool_problems(_pooled(sloppy), {"init": {}})
    assert probs == ["the reference writes s: 1 slots outside its index"]


def test_a_bench_reference_may_differ_from_model_only_below_fp64():
    from maestro_etude.checklist import _bench_reference

    rounds = POOLED + (
        "\n\nclass Bench(Model):\n    def forward(self, x, s, i):\n"
        "        return super().forward(x.to(torch.bfloat16).to(x.dtype), s, i)\n"
    )
    # x is fp32 here: rounding it to bf16 is a change even at fp64, so this Bench is refused
    _, ok, detail = _bench_reference(_pooled(rounds), {"init": {}})
    assert not ok and "differs from Model at fp64" in detail
    same = POOLED + "\n\nclass Bench(Model):\n    pass\n"
    _, ok, _ = _bench_reference(_pooled(same), {"init": {}})
    assert ok
    _, ok, detail = _bench_reference(_pooled(POOLED), {"init": {}})
    assert not ok and "defines no Bench" in detail


@pytest.mark.parametrize("gone", ["reference.py", "inputs.py"])
def test_a_missing_file_fails_its_rows_without_crashing(tmp_path, monkeypatch, gone):
    import shutil

    from maestro_etude import repo_root

    shutil.copytree(repo_root() / "schema", tmp_path / "schema")
    shutil.copytree(
        repo_root() / "operators" / "rms_norm_bf16", tmp_path / "operators" / "rms_norm_bf16"
    )
    shutil.copy(repo_root() / "operators" / "deployments.toml", tmp_path / "operators")
    (tmp_path / "operators" / "rms_norm_bf16" / gone).unlink()
    monkeypatch.setenv("ETUDE_ROOT", str(tmp_path))
    rows = check_operator("rms_norm_bf16", byte_check_max_elems=1 << 20)
    failed = {r["item"]: r["detail"] for r in rows if r["ok"] is False}
    assert any(gone in d for d in failed.values()), failed
    assert "byte counts match what the reference reads and writes" in failed
    assert any(
        r["item"] == "semantics source cited" and r["ok"] for r in rows
    )  # the rest still ran


DEPLOYMENTS = {
    "m-vllm": {
        "id": "m-vllm",
        "model": "m",
        "max_prefill_tokens": 4096,
        "max_decode_batch": 5,
        "raised_prefill": False,
    },
    "m-sglang": {
        "id": "m-sglang",
        "model": "m",
        "max_prefill_tokens": 8192,
        "raised_prefill": True,
    },
}


def _case(stage, *entries):
    return {"id": "c", "stage": stage, "source": {"model": "m", "deployments": list(entries)}}


def test_a_shape_must_come_from_a_tier_its_deployment_reaches():
    from maestro_etude.operators import source_problems

    ok = [
        _case("decode", {"deployment": "m-vllm", "tier": 4, "calls_per_step": 1}),
        _case("prefill", {"deployment": "m-sglang", "tier": 8192, "calls_per_step": 1}),
        _case(
            "prefill",
            {"deployment": "m-sglang", "tier": 32768, "raised_prefill": True, "calls_per_step": 1},
        ),
    ]
    assert source_problems(ok, DEPLOYMENTS) == []
    bad = {
        "decode above max_num_seqs": _case(
            "decode", {"deployment": "m-vllm", "tier": 8, "calls_per_step": 1}
        ),
        "prefill above the limit, not marked raised": _case(
            "prefill", {"deployment": "m-sglang", "tier": 16384, "calls_per_step": 1}
        ),
        "raised where the deployment lowers its limit on purpose": _case(
            "prefill",
            {"deployment": "m-vllm", "tier": 16384, "raised_prefill": True, "calls_per_step": 1},
        ),
        "unknown deployment": _case("decode", {"deployment": "x", "tier": 1, "calls_per_step": 1}),
        "no calls per step": _case("decode", {"deployment": "m-vllm", "tier": 1}),
        "no source": {"id": "c", "stage": "decode", "source": {"model": "m"}},
    }
    for why, case in bad.items():
        assert source_problems([case], DEPLOYMENTS), why


def _copy_of_rms_norm(tmp_path, monkeypatch):
    import shutil

    from maestro_etude import repo_root

    shutil.copytree(repo_root() / "schema", tmp_path / "schema")
    op = tmp_path / "operators" / "rms_norm_bf16"
    shutil.copytree(repo_root() / "operators" / "rms_norm_bf16", op)
    shutil.copy(repo_root() / "operators" / "deployments.toml", tmp_path / "operators")
    monkeypatch.setenv("ETUDE_ROOT", str(tmp_path))
    return op


ACCUMULATE_ITEM = "reference accumulates in the declared precision and meets the standard itself"


def test_a_reference_that_accumulates_in_the_working_precision_is_refused(tmp_path, monkeypatch):
    # A bf16 reference that sums in bf16 is a looser yardstick than the fp32 accumulation the
    # operator declares: everything judged against it would get more room than it should.
    op = _copy_of_rms_norm(tmp_path, monkeypatch)
    ref = op / "reference.py"
    src = ref.read_text()
    assert "acc = torch.promote_types(x.dtype, torch.float32)" in src
    ref.write_text(
        src.replace("acc = torch.promote_types(x.dtype, torch.float32)", "acc = x.dtype")
    )
    rows = {r["item"]: r for r in check_operator("rms_norm_bf16", byte_check_max_elems=1 << 20)}
    assert rows[ACCUMULATE_ITEM]["ok"] is False


def test_the_accumulation_precision_must_be_declared(tmp_path, monkeypatch):
    op = _copy_of_rms_norm(tmp_path, monkeypatch)
    toml = op / "operator.toml"
    toml.write_text(toml.read_text().replace('accumulate = "fp32"\n', ""))
    rows = {r["item"]: r for r in check_operator("rms_norm_bf16", byte_check_max_elems=1 << 20)}
    assert rows[ACCUMULATE_ITEM]["ok"] is False and "accumulate" in rows[ACCUMULATE_ITEM]["detail"]


def test_an_operators_own_threshold_needs_a_reason(tmp_path, monkeypatch):
    op = _copy_of_rms_norm(tmp_path, monkeypatch)
    toml = op / "operator.toml"
    base = toml.read_text()
    item = "an operator's own precision threshold is positive and says why"
    toml.write_text(base + "threshold = 0.001\n")
    rows = {r["item"]: r for r in check_operator("rms_norm_bf16", byte_check_max_elems=1 << 20)}
    assert rows[item]["ok"] is False
    toml.write_text(base + 'threshold = 0.001\nthreshold_reason = "stricter for a test"\n')
    rows = {r["item"]: r for r in check_operator("rms_norm_bf16", byte_check_max_elems=1 << 20)}
    assert rows[item]["ok"] is True


def test_the_accumulation_check_takes_scalar_inputs_and_matching_nans(monkeypatch):
    import types

    import torch

    from maestro_etude.checklist import _reference_precision

    class Model(torch.nn.Module):
        def forward(self, x, scale):  # a NaN wherever x is zero, in every precision
            acc = torch.promote_types(x.dtype, torch.float32)
            return (x.to(acc) * scale / x.to(acc).abs().sign()).to(x.dtype)

    def make_inputs(case, dist, seed, device):
        x = torch.linspace(1, 2, 64).to(torch.bfloat16)
        x[3] = 0.0
        return {"x": x, "scale": 1.5}

    op = types.SimpleNamespace(
        meta={"precision": {"accumulate": "fp32"}},
        reference=types.SimpleNamespace(Model=Model),
        inputs=types.SimpleNamespace(DISTRIBUTIONS=("basic",)),
        make_inputs=make_inputs,
        outputs=["y"],
        mutates=(),
        pools={},
        same_precision="cpu",
    )
    item, ok, detail = _reference_precision(op, {"init": {}})
    assert ok, detail

    # the reference is held to the threshold the operator is judged by, not the dtype's
    from maestro_etude import precision

    seen = []
    real = precision.compare_reduction
    monkeypatch.setattr(
        precision,
        "compare_reduction",
        lambda *a, **kw: seen.append(kw["threshold"]) or real(*a, **kw),
    )
    _reference_precision(op, {"init": {}})
    op.meta["precision"] |= {"threshold": 0.25}
    _reference_precision(op, {"init": {}})
    assert seen == [None, 0.25]
    op.meta["precision"]["threshold"] = -1
    item, ok, detail = _reference_precision(op, {"init": {}})
    assert not ok and "positive number" in detail


def test_the_reference_check_hands_each_run_its_own_state():
    """A state already in the accumulation precision (KDA's fp32 recurrent state) is not
    copied by a cast to that precision. Had the widened run written the caller's tensor, the
    golden would start one step on and the reference would fail against it."""
    import types

    import torch

    from maestro_etude.checklist import _reference_precision

    class Model(torch.nn.Module):
        def forward(self, x, s):  # s: fp32 state, decayed and fed in place
            acc = torch.promote_types(x.dtype, torch.float32)
            s.mul_(0.5).add_(x.to(s.dtype))
            return (s.to(acc) * 2.0 + x.to(acc)).to(x.dtype)

    def make_inputs(case, dist, seed, device):
        g = torch.Generator().manual_seed(seed)
        return {
            "x": torch.randn(64, generator=g).to(torch.bfloat16),
            "s": torch.randn(64, generator=g),
        }

    op = types.SimpleNamespace(
        meta={"precision": {"accumulate": "fp32"}},
        reference=types.SimpleNamespace(Model=Model),
        inputs=types.SimpleNamespace(DISTRIBUTIONS=("basic",)),
        make_inputs=make_inputs,
        outputs=["y"],
        mutates=("s",),
        pools={},
        same_precision="cpu",
    )
    item, ok, detail = _reference_precision(op, {"init": {}})
    assert ok, detail


def _gemm_reference(error: float = 0.0, out_fp32: bool = False, inputs=None):
    """An operator whose reference is a GEMM: outputs near zero (the sums cancel) send the
    standard to its three regions. `error` skews the working-precision result."""
    import types

    import torch

    class Model(torch.nn.Module):
        def forward(self, x, w):
            acc = torch.promote_types(x.dtype, torch.float32)
            y = x.to(acc) @ w.to(acc).T
            y = y if x.dtype == torch.float64 else y * (1 + error)
            return y if out_fp32 else y.to(x.dtype)

    def make_inputs(case, dist, seed, device):
        g = torch.Generator().manual_seed(seed)
        if inputs is not None:
            return inputs(g)
        x = torch.randn((256, 4096), generator=g)
        w = torch.randn((2048, 4096), generator=g) / 64
        return {"x": x.to(torch.bfloat16), "w": w.to(torch.bfloat16)}

    return types.SimpleNamespace(
        meta={"precision": {"accumulate": "fp32"}},
        reference=types.SimpleNamespace(Model=Model),
        inputs=types.SimpleNamespace(DISTRIBUTIONS=("basic",)),
        make_inputs=make_inputs,
        outputs=["y"],
        mutates=(),
        pools={},
        same_precision="cpu",
    )


def test_a_reference_whose_sums_cancel_is_held_to_the_normal_regions_thresholds():
    import torch

    from maestro_etude import precision
    from maestro_etude.checklist import _reference_precision

    good = _gemm_reference()
    inp = good.make_inputs({}, "basic", 1234, "cpu")
    with torch.no_grad():
        same = [good.reference.Model()(**inp)]
        gold = [good.reference.Model()(**precision.to_golden(inp, device="cpu"))]
    o = precision.compare_reduction(same, same, gold, names=["y"])["outputs"][0]
    assert o["basis"] == "three_way"  # the case this is about
    item, ok, detail = _reference_precision(good, {"init": {}})
    assert ok, detail

    # 2% off in the working precision misses the normal region's own thresholds; set
    # against itself the standard's fallback ratio would be 1 and pass it. It is refused.
    _, ok, detail = _reference_precision(_gemm_reference(error=0.02), {"init": {}})
    assert not ok and "misses the thresholds" in detail


def test_an_output_in_the_accumulation_precision_is_not_held_to_its_thresholds():
    """bf16 x bf16 summed in fp32 into an fp32 output: where the sums cancel, the fp32
    accumulation's own rounding is at the scale of fp32's thresholds and the standard judges
    against the reference (its ratio fallback). Only the accumulation check holds there."""
    import torch

    from maestro_etude import precision
    from maestro_etude.checklist import _reference_precision
    from maestro_etude.operators import load_operator

    gemm = load_operator("gemm_bf16")  # its outlier inputs: sums that cancel against large terms
    dims = {"num_tokens": 512, "in_features": 5120, "out_features": 1024}

    def outlier(g):
        i = gemm.inputs.make_inputs(dims, dist="outlier", generator=g)
        return {"x": i["x"], "w": i["weight"]}

    ref = _gemm_reference(out_fp32=True, inputs=outlier)
    inp = ref.make_inputs({}, "basic", 1234, "cpu")
    with torch.no_grad():
        same = [ref.reference.Model()(**inp)]
        gold = [ref.reference.Model()(**precision.to_golden(inp, device="cpu"))]
    o = precision.compare_reduction(same, same, gold, names=["y"])["outputs"][0]
    assert same[0].dtype == torch.float32 and "mare_ratio" in o["normal"]  # the case
    _, ok, detail = _reference_precision(ref, {"init": {}})
    assert ok, detail
    # still refused when it does not accumulate as declared
    ref.meta["precision"]["accumulate"] = "fp64"
    _, ok, detail = _reference_precision(ref, {"init": {}})
    assert not ok and "differs from accumulating in fp64" in detail


def test_no_operator_may_loosen_the_row_permutation_check(tmp_path, monkeypatch):
    op = _copy_of_rms_norm(tmp_path, monkeypatch)
    toml = op / "operator.toml"
    item = "no per-operator tolerance for the row-permutation check"
    assert item not in {r["item"] for r in check_operator("rms_norm_bf16")}
    toml.write_text(
        toml.read_text().replace(
            "[precision]\n", '[precision]\nindep_atol = 1e-3\nindep_reason = "measured"\n'
        )
    )
    row = next(r for r in check_operator("rms_norm_bf16") if r["item"] == item)
    assert row["ok"] is False and "no longer reads" in row["detail"]


READ_ONLY_POOL = """
class Model(nn.Module):
    def forward(self, x, s, i):
        picked = s[i.long().clamp(min=0)]
        if picked.dim() == 3:
            picked = picked.sum(1)
        return x * 0.5 + picked
"""

PADDED_POOL = """
class Model(nn.Module):
    def forward(self, x, s, i):
        named = i.long() >= 0
        j = i.long()[named]
        s.index_copy_(0, j, s.index_select(0, j) * 0.5 + x[named])
        return x * 2.0
"""

NARROW_OUT = """
class Model(nn.Module):
    def forward(self, x, s, i):
        i = i.long()
        s.index_copy_(0, i, s.index_select(0, i) * 0.5 + x)
        return (x * 2.0).to(torch.bfloat16)
"""


def test_a_read_only_pool_may_share_slots_and_name_every_one():
    """An expert bank is read, not written: rows routed to the same expert name the same
    slot, a row names several at once, and a call may touch all of them. The rules that
    hold for a written pool -- one slot a row, each named once, one left out -- are about
    other requests' state, and a bank has none."""
    from maestro_etude.checklist import _pool_problems

    two_d = [[0, 1], [1, 2], [2, 3], [3, 0]]
    assert _pool_problems(_pooled(READ_ONLY_POOL, indices=two_d, written=False), {"init": {}}) == []
    every = _pooled(READ_ONLY_POOL, indices=[0, 1, 2, 3], slots=4, written=False)
    assert _pool_problems(every, {"init": {}}) == []
    # the same index under a written pool: its slots are state, and the rules come back
    probs = _pool_problems(_pooled(POOLED, indices=two_d), {"init": {}})
    assert any("1-D, one slot a row" in p for p in probs)


def test_an_index_below_zero_names_no_slot():
    """Engines pad an unused choice with -1 (a top-k wider than the experts a card holds).
    It names no slot, so two of them are not a slot named twice, and -1 is not the last."""
    from maestro_etude.checklist import _pool_problems

    assert _pool_problems(_pooled(PADDED_POOL, indices=[-1, -1, 1, 2]), {"init": {}}) == []
    bank = _pooled(READ_ONLY_POOL, indices=[[-1, 0], [-1, -1], [1, 2], [3, 3]], written=False)
    assert _pool_problems(bank, {"init": {}}) == []


def test_only_a_ruler_lets_the_reference_leave_its_maximum_behind(monkeypatch):
    """When the standard falls back to the ratio in the normal region, who carries the
    maximum depends on which reference judges the operator. A ruler on the baseline card
    does (`same_precision = "baseline"`); a CPU reference is the yardstick itself and has
    to meet the threshold, whether it is reference.py's Model (`cpu`) or its Bench
    (`bench`)."""
    from maestro_etude import checklist, precision

    def fell_back(mere: float) -> dict:
        return {
            "verdict": "pass",
            "outputs": [
                {
                    "name": "y",
                    "basis": "three_way",
                    "threshold": 1e-2,
                    "normal": {"mare_ratio": 3.0, "mere": mere, "mare": 3e-2},
                }
            ],
        }

    def item(same_precision: str, mere: float = 1e-3):
        monkeypatch.setattr(precision, "compare_reduction", lambda *a, **k: fell_back(mere))
        op = _pooled(NARROW_OUT)
        op.same_precision = same_precision
        return checklist._reference_precision(op, {"id": "c", "init": {}})

    _, ok, detail = item("baseline")
    assert ok and "left to the ruler" in detail
    for judged_on_the_cpu in ("cpu", "bench"):
        _, ok, detail = item(judged_on_the_cpu)
        assert not ok and "misses the thresholds" in detail
    # A ruler carries the maximum, never the mean: a reference whose mean relative error
    # in the normal region is itself over the threshold is merely wrong, and still fails.
    _, ok, detail = item("baseline", mere=2e-2)
    assert not ok and "misses the thresholds" in detail
