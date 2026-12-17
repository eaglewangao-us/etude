"""Precision comparators (the reduction standard and the index class), golden policy, case
selection, row independence."""

import math

import pytest

torch = pytest.importorskip("torch")

from maestro_etude import precision  # noqa: E402
from maestro_etude.operators import load_operator  # noqa: E402

BF16, F16, F32, F64 = torch.bfloat16, torch.float16, torch.float32, torch.float64


def _three(dist="basic"):
    op = load_operator("rms_norm_bf16")
    case = op.shapes.cases[3]
    inp = op.make_inputs(case, dist, 7, "cpu")
    ref = op.reference.Model(**case["init"])
    return ref(**precision.to_golden(inp, device="cpu")), ref(**inp), inp


def _one(impl, same, golden, **kw):
    r = precision.compare_reduction(impl, same, golden, names=["y"], **kw)
    return r, (r.get("outputs") or [{}])[0]


def _normal(n=4096, seed=0):
    """A golden of ordinary magnitudes (none near zero) and its bf16 rounding."""
    g = torch.Generator().manual_seed(seed)
    x = (1.0 + torch.rand(n, generator=g, dtype=F64)) * (
        torch.randint(0, 2, (n,), generator=g) * 2 - 1
    )
    return x, x.to(BF16)


@pytest.mark.parametrize("dist", ["basic", "outlier", "boundary"])
def test_reference_against_itself_passes(dist):
    golden, same, _ = _three(dist)
    r, o = _one(same.clone(), same, golden)
    assert r["verdict"] == "pass" and o["basis"] == "overall"


def test_the_golden_is_fp64_whatever_the_input_width():
    for d in (BF16, F16, F32, F64):
        assert precision.golden_dtype(d) == F64
    assert precision.golden_dtype(torch.int32) == torch.int32
    golden, same, _ = _three()
    assert golden.dtype == F64 and same.dtype == BF16


def test_thresholds_are_those_of_the_standard_per_output_dtype():
    want = {
        F16: (2**-10, 2**-11, 2**-16, 2**-5),
        BF16: (2**-7, 2**-8, 2**-16, 2**-3),
        F32: (2**-13, 2**-14, 2**-30, 2**-8),
        F64: (2**-13, 2**-14, 2**-30, 2**-8),
    }
    for d, (t, s, e, c) in want.items():
        std = precision.DTYPE_STANDARD[d]
        assert (std["threshold"], std["small_value"], std["small_error"], std["cancel"]) == (
            t,
            s,
            e,
            c,
        )
    assert (precision.MARE_MULTIPLIER, precision.MARE_RATIO_LIMIT, precision.MERE_RATIO_LIMIT) == (
        10,
        5,
        1.5,
    )
    assert precision.COUNT_RATIO_LIMIT == 2


def test_overall_passes_below_the_dtype_threshold_alone():
    g, s = _normal()
    r, o = _one((g * 1.004).to(BF16), s, g)  # MERE about half a bf16 threshold
    assert r["verdict"] == "pass" and o["basis"] == "overall" and o["ratio"] < 1
    assert o["mere"] < 2**-7 and o["mare"] < 10 * 2**-7


def test_a_single_wrong_element_and_a_systematic_bias_are_caught():
    g, s = _normal()
    bad = s.clone()
    bad[5] = bad[5] + 0.9  # one element of magnitude 1 - 2 off by 0.9
    r, o = _one(bad, s, g)
    assert r["verdict"] == "fail" and o["basis"] == "three_way" and not o["normal"]["passed"]
    r, o = _one((g * 1.025).to(BF16), s, g)  # every element 2.5% off
    assert r["verdict"] == "fail" and o["normal"]["mere_ratio"] > precision.MERE_RATIO_LIMIT


def test_an_outlier_does_not_widen_the_tolerance_of_the_other_elements():
    # the tensor-peak ULP floor this standard replaced let the second element through
    g, _ = _normal()
    g[0] = 256.0
    bad = g.clone()
    bad[5] += 0.9
    assert _one(bad.to(BF16), g.to(BF16), g)[0]["verdict"] == "fail"


def test_normal_region_allows_what_the_same_precision_reference_itself_shows():
    g, _ = _normal()
    noise = torch.randn(g.shape, generator=torch.Generator().manual_seed(1), dtype=F64)
    same = (g * (1 + 0.02 * noise)).to(BF16)  # a reference that is itself above the threshold
    impl = (g * (1 + 0.02 * noise.roll(1))).to(BF16)  # as noisy, differently
    r, o = _one(impl, same, g)
    assert r["verdict"] == "pass" and o["basis"] == "three_way"
    assert o["normal"]["mare_ratio"] <= 5 and o["normal"]["mere_ratio"] <= 1.5
    worse = (g * (1 + 0.04 * noise.roll(1))).to(BF16)  # twice the reference's error
    r, o = _one(worse, same, g)
    assert r["verdict"] == "fail" and o["normal"]["mere_ratio"] > 1.5


def test_small_values_are_judged_by_error_count_against_the_reference():
    g, s = _normal(64)
    g[:8], s[:8] = 0.0, 0.0  # |golden| below 2^-8: the small-value region

    def with_errors(n):
        a = s.clone()
        a[:n] = 1e-3  # absolute error above 2^-16
        return _one(a, s, g)

    # the reference has no small-value error: the denominator is 1, so two errors pass
    for n, verdict in ((1, "pass"), (2, "pass"), (3, "fail")):
        r, o = with_errors(n)
        assert (r["verdict"], o["small_value"]["errors"], o["small_value"]["total"]) == (
            verdict,
            n,
            8,
        )
    noisy = s.clone()
    noisy[:2] = 1e-3  # a reference with two errors of its own allows four
    a = s.clone()
    a[2:6] = 1e-3
    assert _one(a, noisy, g)[0]["verdict"] == "pass"
    a[6] = 1e-3
    r, o = _one(a, noisy, g)
    assert r["verdict"] == "fail" and o["small_value"]["errors_same_precision"] == 2


def test_a_huge_output_where_the_golden_is_near_zero_is_not_a_small_value_error():
    # |golden| < S alone would count it as one small-value error, and allow two: 1e30 or Inf
    # would pass.
    g, s = _normal(64)
    g[:8], s[:8] = 0.0, 0.0
    for wrong in (1.0, 1e30, float("inf")):
        a = s.clone()
        a[0] = wrong
        r, o = _one(a, s, g)
        assert r["verdict"] == "fail", wrong
        assert o["small_value"]["errors"] == 0 and not o["normal"]["passed"]


def test_nothing_to_compare_is_an_error_not_a_pass():
    # an operator that only writes its inputs returns no tensor
    r = precision.compare_reduction(None, None, None, names=["y"])
    assert r == {"verdict": "error", "reason": "no tensor output to compare"}


def test_an_operators_own_threshold_must_be_a_positive_number():
    from maestro_etude import EtudeError

    assert precision.declared_threshold({}) is None
    assert precision.declared_threshold({"precision": {"accumulate": "fp32"}}) is None
    assert precision.declared_threshold({"precision": {"threshold": 0.001}}) == 0.001
    for bad in (0, -1.0, float("inf"), float("nan"), "0.001", True):
        with pytest.raises(EtudeError, match="positive number"):
            precision.declared_threshold({"precision": {"threshold": bad}})


def test_cancellation_positions_are_judged_by_error_count_too():
    g, s = _normal(64)
    g[:6] = 0.05  # between the small-value threshold and the bf16 cancellation boundary 2^-3
    s[:6] = g[:6].to(BF16)

    def zeroed(n):
        a = s.clone()
        a[:n] = 0.0  # cancelled to zero: relative error 1, above 10 T
        return _one(a, s, g)

    for n, verdict in ((2, "pass"), (3, "fail")):
        r, o = zeroed(n)
        assert (r["verdict"], o["cancellation"]["errors"]) == (verdict, n)
        assert o["small_value"]["total"] == 0


def test_nan_positions_must_match_the_golden():
    g, s = _normal(16)
    g[3] = float("nan")
    s = g.to(BF16)
    assert _one(s.clone(), s, g)[0]["verdict"] == "pass"
    extra = s.clone()
    extra[4] = float("nan")
    r, o = _one(extra, s, g)
    assert (r["verdict"], r["ratio"], o["nan_mismatch"]) == ("fail", math.inf, 1)
    missing = s.clone()
    missing[3] = 1.0
    assert _one(missing, s, g)[0]["verdict"] == "fail"


def test_intentional_neginf_pattern():
    g = torch.tensor([1.0, float("-inf"), 2.0, float("-inf")], dtype=F64)
    s = g.to(F32)
    assert _one(s.clone(), s, g)[0]["verdict"] == "pass"
    bad = torch.tensor([1.0, -1e9, 2.0, float("-inf")], dtype=F32)  # a finite value for -inf
    assert _one(bad, s, g)[0]["verdict"] == "fail"
    flipped = torch.tensor([1.0, float("inf"), 2.0, float("-inf")], dtype=F32)
    r, _ = _one(flipped, s, g)
    assert r["verdict"] == "fail" and "Inf signs differ" in r["reason"]
    allinf = torch.full((3, 5), float("-inf"), dtype=BF16)
    r, o = _one(allinf.clone(), allinf, allinf.double())
    assert r["verdict"] == "pass" and o["basis"] == "non_finite_match"


def test_overflow_at_the_edge_of_the_dtype_is_compared_saturated():
    g = torch.tensor([1.0, 2.0, 70000.0, 3.0], dtype=F64)  # 70000 is beyond fp16
    s = g.to(F16)
    assert torch.isinf(s[2])
    r, o = _one(s.clone(), s, g)  # inf where the golden rounds to inf
    assert r["verdict"] == "pass"
    sat = s.clone()
    sat[2] = torch.finfo(F16).max  # the largest finite value instead: saturating arithmetic
    r, o = _one(sat, s, g)
    assert r["verdict"] == "pass" and o["inf_saturated"] == 1
    early = torch.tensor([1.0, float("inf"), 70000.0, 3.0], dtype=F16)  # inf where 2.0 belongs
    assert _one(early, s, g)[0]["verdict"] == "fail"


def test_an_unusable_same_precision_reference_is_an_error_not_a_pass():
    g = torch.ones(32, dtype=F64) * 1.5
    g[0] = -1.7e308
    impl = g * 1.5  # far off everywhere else
    impl[0] = g[0]
    same = g.clone()
    same[0] = 1.7e308  # finite, but its error against the golden overflows fp64
    r, o = _one(impl, same, g)
    assert r["verdict"] == "error" and "same-precision reference is not usable" in r["reason"]
    # an Inf in the reference does not void the check either: the wrong output still fails
    g2, s2 = _normal()
    s2[3] = float("inf")
    assert _one((g2 * 1.5).to(BF16), s2, g2)[0]["verdict"] == "fail"


def test_where_the_reference_is_nan_the_implementation_faces_the_golden_alone():
    g, s = _normal()
    noise = torch.randn(g.shape, generator=torch.Generator().manual_seed(2), dtype=F64)
    same = (g * (1 + 0.02 * noise)).to(BF16)
    same[7] = float("nan")
    impl = (g * (1 + 0.02 * noise.roll(1))).to(BF16)
    impl[7] = g[7].to(BF16)  # right at the NaN position
    r, o = _one(impl, same, g)
    assert r["verdict"] == "pass" and o["normal"]["reference_nan"] == 1
    impl[7] = impl[7] * 2  # wrong there: no ratio to hide behind
    r, o = _one(impl, same, g)
    assert r["verdict"] == "fail" and "reference is NaN" in r["reason"]


def test_an_operator_may_declare_a_stricter_threshold():
    g, s = _normal()
    impl = (g * 1.004).to(BF16)
    assert _one(impl, s, g)[0]["verdict"] == "pass"
    r, o = _one(impl, s, g, threshold=1e-3)
    assert r["verdict"] == "fail" and o["threshold"] == 1e-3 and o["basis"] == "three_way"


def test_all_zero_golden():
    z = torch.zeros(4, 6, dtype=BF16)
    r, o = _one(z.clone(), z, z.double())
    assert (r["verdict"], o["mere"], o["mare"]) == ("pass", 0.0, 0.0)
    bad = z.clone()
    bad.view(-1)[:3] = 0.05  # all small-value positions: three errors against none
    r, o = _one(bad, z, z.double())
    assert r["verdict"] == "fail" and o["small_value"]["errors"] == 3


def test_the_classes_with_a_comparator_are_the_ones_written_so_far():
    assert set(precision.COMPARATORS) == {"reduction", "index"}


# ---------------------------------------------------------------- the index class


def _sel(logits, ks, ke, over=("logits", "ks", "ke")):
    """A golden selection and the pieces compare_index needs to judge another against it."""
    inputs = {"logits": logits, "ks": ks, "ke": ke}
    return inputs, list(over)


def _ramp(rows=3, keys=16, k=4):
    """Rows of distinct descending values, so the golden's selection is the only one: row r
    holds keys - j at column j, and the top k are columns 0..k-1."""
    logits = (keys - torch.arange(keys, dtype=F32)).repeat(rows, 1)
    ks = torch.zeros(rows, dtype=torch.int32)
    ke = torch.full((rows,), keys, dtype=torch.int32)
    golden = torch.arange(k, dtype=torch.int32).repeat(rows, 1)
    return logits, ks, ke, golden


def _judge(impl, golden, inputs, over):
    r = precision.compare_index(
        [impl], None, [golden], names=["topk_indices"], inputs=inputs, index_over=over
    )
    return r, (r.get("outputs") or [{}])[0]


def test_an_index_output_passes_when_it_selects_the_same_positions():
    logits, ks, ke, golden = _ramp()
    inputs, over = _sel(logits, ks, ke)
    r, o = _judge(golden.clone(), golden, inputs, over)
    assert r["verdict"] == "pass" and r["ratio"] == 0.0
    assert o["overlap"] == 1.0 and o["rows_differing"] == 0 and o["value_shortfall"] == 0.0


def test_the_order_within_a_row_is_not_compared():
    logits, ks, ke, golden = _ramp()
    inputs, over = _sel(logits, ks, ke)
    shuffled = golden.flip(1).contiguous()
    r, o = _judge(shuffled, golden, inputs, over)
    assert r["verdict"] == "pass" and o["overlap"] == 1.0


def test_a_selection_that_swaps_equal_values_passes_and_is_not_an_overlap_of_one():
    # Two keys tie at the k-th largest value; either completes a correct selection.
    logits = torch.tensor([[9.0, 5.0, 5.0, 1.0]], dtype=F32)
    ks, ke = torch.zeros(1, dtype=torch.int32), torch.full((1,), 4, dtype=torch.int32)
    golden = torch.tensor([[0, 1]], dtype=torch.int32)
    inputs, over = _sel(logits, ks, ke)
    r, o = _judge(torch.tensor([[0, 2]], dtype=torch.int32), golden, inputs, over)
    assert r["verdict"] == "pass"
    assert o["overlap"] == 0.5  # recorded, and judging nothing
    assert o["rows_differing"] == 0


def test_a_selection_that_misses_a_larger_value_fails_with_its_shortfall():
    logits, ks, ke, golden = _ramp(rows=1, keys=16, k=4)
    inputs, over = _sel(logits, ks, ke)
    worse = torch.tensor([[0, 1, 2, 9]], dtype=torch.int32)  # 7 where the golden takes 13
    r, o = _judge(worse, golden, inputs, over)
    assert r["verdict"] == "fail" and r["ratio"] == math.inf
    assert o["rows_differing"] == 1 and o["worst_row"] == 0
    assert o["value_shortfall"] == pytest.approx(6 / 58)  # (16+15+14+13) - (16+15+14+7)
    assert "0.7500 of its positions shared" in r["reason"]


def test_a_position_outside_the_rows_window_fails_even_when_its_value_would_do():
    # The row's window is columns 2..4, and the larger values sit on either side of it.
    logits = torch.tensor([[100.0, 90.0, 10.0, 20.0, 30.0, 80.0]], dtype=F32)
    ks, ke = torch.tensor([2], dtype=torch.int32), torch.tensor([5], dtype=torch.int32)
    inputs, over = _sel(logits, ks, ke)
    golden = torch.tensor([[2, 1]], dtype=torch.int32)  # the window's 30 and 20
    # Position 3 is one past the window and holds 80, which would outrank everything in it.
    r, o = _judge(torch.tensor([[3, 1]], dtype=torch.int32), golden, inputs, over)
    assert r["verdict"] == "fail" and o["out_of_window"] == 1
    assert "past the 3 its window [2, 5) holds" in r["reason"]


def test_a_position_is_an_offset_into_the_window_not_a_column():
    """Two rows whose windows start at different columns, arranged so that reading the
    positions as columns instead of offsets would pass this case rather than fail it."""
    logits = torch.tensor([[5.0, 1.0, 1.0, 1.0], [9.0, 9.0, 2.0, 7.0]], dtype=F32)
    ks = torch.tensor([0, 2], dtype=torch.int32)
    ke = torch.tensor([4, 4], dtype=torch.int32)
    inputs, over = _sel(logits, ks, ke)
    golden = torch.tensor([[0], [1]], dtype=torch.int32)  # the 5, and the second row's 7
    # Row 1 offset 0 is the 2, not the 7; as a column it would be the 9 the golden's own
    # position also reads as, and the two would agree.
    r, o = _judge(torch.tensor([[0], [0]], dtype=torch.int32), golden, inputs, over)
    assert r["verdict"] == "fail" and o["rows_differing"] == 1 and o["worst_row"] == 1


def test_padding_is_minus_one_and_no_other_negative_value():
    logits, ks, ke, golden = _ramp(rows=1, keys=16, k=4)
    inputs, over = _sel(logits, ks, ke)
    r, _ = _judge(torch.tensor([[0, 1, 2, -7]], dtype=torch.int32), golden, inputs, over)
    assert r["verdict"] == "fail" and "holds -7" in r["reason"]


def test_an_empty_window_at_the_end_of_the_matrix_is_judged_not_raised():
    """The row selects nothing and its window starts one past the last column, so reading the
    value a padded slot would name goes off the end unless the read is held inside."""
    logits, _, _, _ = _ramp(rows=1, keys=16, k=4)
    ks = torch.tensor([16], dtype=torch.int32)
    ke = torch.tensor([16], dtype=torch.int32)
    inputs, over = _sel(logits, ks, ke)
    golden = torch.full((1, 4), -1, dtype=torch.int32)
    r, o = _judge(golden.clone(), golden, inputs, over)
    assert r["verdict"] == "pass" and o["selected_total"] == 0 and o["padded_total"] == 4


def test_an_index_output_with_no_slots_passes():
    """k == 0: nothing to select and nothing to compare, rather than an index error."""
    logits, ks, ke, _ = _ramp(rows=2, keys=16, k=4)
    inputs, over = _sel(logits, ks, ke)
    empty = torch.zeros((2, 0), dtype=torch.int32)
    r, o = _judge(empty.clone(), empty, inputs, over)
    assert r["verdict"] == "pass" and o["k"] == 0


def test_a_position_selected_twice_fails():
    logits, ks, ke, golden = _ramp(rows=1, keys=16, k=4)
    inputs, over = _sel(logits, ks, ke)
    r, o = _judge(torch.tensor([[0, 1, 2, 2]], dtype=torch.int32), golden, inputs, over)
    assert r["verdict"] == "fail" and o["duplicates"] == 1
    assert "selects position 2 twice" in r["reason"]


def test_the_padding_count_must_match_but_not_where_it_sits():
    # A row shorter than k: two real positions and two -1.
    logits, _, _, _ = _ramp(rows=1, keys=16, k=4)
    ks = torch.zeros(1, dtype=torch.int32)
    ke = torch.tensor([2], dtype=torch.int32)
    inputs, over = _sel(logits, ks, ke)
    golden = torch.tensor([[0, 1, -1, -1]], dtype=torch.int32)
    r, o = _judge(torch.tensor([[-1, 1, -1, 0]], dtype=torch.int32), golden, inputs, over)
    assert r["verdict"] == "pass" and o["padded_total"] == 2

    r2, _ = _judge(torch.tensor([[0, 1, 1, -1]], dtype=torch.int32), golden, inputs, over)
    assert r2["verdict"] == "fail" and "selects 3 positions, the golden 2" in r2["reason"]


def test_an_empty_window_selects_nothing():
    logits, _, _, _ = _ramp(rows=1, keys=16, k=4)
    ks = torch.tensor([7], dtype=torch.int32)
    ke = torch.tensor([7], dtype=torch.int32)
    inputs, over = _sel(logits, ks, ke)
    golden = torch.full((1, 4), -1, dtype=torch.int32)
    r, o = _judge(golden.clone(), golden, inputs, over)
    assert r["verdict"] == "pass" and o["selected_total"] == 0 and o["overlap"] == 0.0


def test_a_whole_row_selection_needs_no_window():
    logits, ks, ke, golden = _ramp()
    inputs, _ = _sel(logits, ks, ke)
    r, _ = _judge(golden.clone(), golden, inputs, ["logits"])
    assert r["verdict"] == "pass"


def test_an_index_operator_must_name_what_its_positions_rank():
    logits, ks, ke, golden = _ramp()
    inputs, _ = _sel(logits, ks, ke)
    with pytest.raises(Exception, match="index_over"):
        _judge(golden.clone(), golden, inputs, [])
    with pytest.raises(Exception, match="1 or 3 names"):
        _judge(golden.clone(), golden, inputs, ["logits", "ks"])
    with pytest.raises(Exception, match="no"):
        _judge(golden.clone(), golden, inputs, ["scores", "ks", "ke"])


def test_an_index_output_of_the_wrong_shape_or_dtype_fails():
    logits, ks, ke, golden = _ramp()
    inputs, over = _sel(logits, ks, ke)
    r, _ = _judge(golden[:, :2].contiguous(), golden, inputs, over)
    assert r["verdict"] == "fail" and "shape" in r["reason"]
    r2, _ = _judge(golden.to(torch.int64), golden, inputs, over)
    assert r2["verdict"] == "fail" and "dtype" in r2["reason"]


def test_default_precision_cases_include_the_largest_of_each_group():
    from maestro_etude.operators import select_precision_cases

    op = load_operator("rms_norm_bf16")
    picked = {c["id"] for c in select_precision_cases(op, None)}
    groups = {}
    for c in op.shapes.cases:
        groups.setdefault((c["source"]["model"], c["stage"]), []).append(c)
    for grp in groups.values():
        biggest = max(grp, key=lambda c: c["dims"]["num_tokens"])
        smallest = min(grp, key=lambda c: c["dims"]["num_tokens"])
        assert biggest["id"] in picked and smallest["id"] in picked


def test_token_independence():
    op = load_operator("rms_norm_bf16")
    case = op.shapes.cases[2]  # num_tokens >= 4
    inp = op.make_inputs(case, "basic", 11, "cpu")
    m = op.reference.Model(**case["init"])
    ok = precision.check_token_independence(lambda d: m(**d), inp, batch_keys=op.tokens)
    assert ok["checked"] and ok["passed"]

    # A buggy kernel that leaks row 0 into every row must fail
    bad = precision.check_token_independence(
        lambda d: m(**d) + d["x"][:1], inp, batch_keys=op.tokens
    )
    assert bad["checked"] and not bad["passed"] and not bad["bitwise"]

    # the token inputs are the operator's to name: none of these is one
    skipped = precision.check_token_independence(lambda d: m(**d), inp, batch_keys=("hidden",))
    assert not skipped["checked"] and "hidden" in skipped["reason"]


def test_mismatched_outputs_fail_with_the_reason():
    s = torch.randn(8, 16).to(BF16)
    g = s.double()
    cases = [
        ((s, s), (s,), (g,), "output count differs: impl 2, reference 1"),
        (s.reshape(16, 8), s, g, "y: shape (16, 8) != (8, 16)"),
        (s.to(F16), s, g, "y: dtype torch.float16 != torch.bfloat16"),
        (s, s, g[:4], "y: golden shape (4, 16) != (8, 16)"),
        (s.to(torch.int32), s.to(torch.int32), g, "y: no precision standard for dtype torch.int32"),
    ]
    for impl, same, golden, reason in cases:
        r = precision.compare_reduction(impl, same, golden, names=["y"])
        assert r == {"verdict": "fail", "ratio": float("inf"), "reason": reason}


# ---------------------------------------------------------------- the baseline ruler


def _own(impl, golden):
    """An output's own statistics, as a baseline ruler keeps them."""
    o = _one(impl, impl, golden)[1]
    return {"name": "y", "shape": o["shape"], "dtype": o["dtype"], "threshold": o["threshold"]} | o[
        "own"
    ]


def test_every_output_records_its_own_statistics_whatever_the_verdict():
    g, s = _normal(64)
    g[:8], s[:8] = 0.0, 0.0
    o = _one(s, s, g)[1]
    assert o["basis"] == "overall"  # passes outright: the regions are recorded all the same
    assert o["own"] | {"normal_mere": 0, "normal_mare": 0} == {
        "small_value_total": 8,
        "small_value_errors": 0,
        "cancellation_total": 0,
        "cancellation_errors": 0,
        "normal_total": 56,
        "normal_mere": 0,
        "normal_mare": 0,
    }


def test_against_a_baseline_the_counts_are_the_baselines_own():
    g, s = _normal(64)
    g[:8], s[:8] = 0.0, 0.0

    def with_errors(n):
        a = s.clone()
        a[:n] = 1e-3  # absolute error above 2^-16 in the small-value region
        return a

    ruler = [_own(with_errors(3), g)]  # the baseline card itself has three
    for n, verdict in ((6, "pass"), (7, "fail")):
        r, o = _one(with_errors(n), None, g, baseline=ruler)
        assert (r["verdict"], o["small_value"]["errors_same_precision"]) == (verdict, 3)
    assert "of the baseline" in r["reason"]
    # the same seven errors against a CPU reference with none
    assert _one(with_errors(7), s, g)[0]["verdict"] == "fail"


def test_against_a_baseline_the_normal_region_ratio_is_against_its_errors():
    g, _ = _normal()
    noise = torch.randn(g.shape, generator=torch.Generator().manual_seed(1), dtype=F64)
    ruler = [_own((g * (1 + 0.02 * noise)).to(BF16), g)]
    r, o = _one((g * (1 + 0.02 * noise.roll(1))).to(BF16), None, g, baseline=ruler)
    assert r["verdict"] == "pass" and o["normal"]["mare_same_precision"] == ruler[0]["normal_mare"]
    r, o = _one((g * (1 + 0.04 * noise.roll(1))).to(BF16), None, g, baseline=ruler)
    assert r["verdict"] == "fail" and "against the baseline" in r["reason"]


def test_an_output_unlike_the_baselines_fails_and_another_threshold_is_an_error():
    g, s = _normal(64)
    ruler = [_own(s, g)]
    assert "dtype" in _one(s.float(), None, g, baseline=ruler)[0]["reason"]
    assert "shape" in _one(s[:32], None, g[:32], baseline=ruler)[0]["reason"]
    r = _one(s, None, g, baseline=ruler, threshold=2**-8)[0]
    assert r["verdict"] == "error" and "threshold" in r["reason"]


def test_with_no_reference_at_all_only_the_first_two_steps_are_judged():
    g, s = _normal(64)
    assert _one(s, None, g)[0]["verdict"] == "pass"  # passes outright
    worse = (g * 1.05).to(BF16)
    r, o = _one(worse, None, g)
    assert r["verdict"] == "error" and "no same-precision reference" in r["reason"]
    assert "own" in o  # what a ruler is built from


def test_rows_that_differ_are_judged_by_the_precision_standard():
    op = load_operator("rms_norm_bf16")
    case = op.shapes.cases[2]  # num_tokens >= 4
    inp = op.make_inputs(case, "basic", 11, "cpu")
    m = op.reference.Model(**case["init"])
    golden, same = m(**precision.to_golden(inp, device="cpu")), m(**inp)

    def judge(out):
        return precision.compare_reduction(out, same, golden, names=["y"])

    def by_position(d):  # the last row of the batch, wherever it came from, two ulps up
        y = m(**d)
        last = y[-1:].double()
        return torch.cat([y[:-1], (last + 2 * precision._ulp(last, y.dtype)).to(y.dtype)])

    bitwise_only = precision.check_token_independence(by_position, inp, batch_keys=op.tokens)
    assert not bitwise_only["passed"] and not bitwise_only["bitwise"]
    judged = precision.check_token_independence(by_position, inp, batch_keys=op.tokens, judge=judge)
    assert judged["passed"] and not judged["bitwise"] and judged["judged"]["verdict"] == "pass"
    assert 1 < judged["max_ulps"] <= 2

    def leaks(d):  # every row reads row 0
        return m(**d) + d["x"][:1]

    bad = precision.check_token_independence(leaks, inp, batch_keys=op.tokens, judge=judge)
    assert not bad["passed"] and bad["judged"]["verdict"] == "fail" and bad["max_ulps"] > 100


def test_ulp_is_the_spacing_of_the_output_dtype_at_each_magnitude():
    v = torch.tensor([1.0, 1.5, 4.0, 0.0, 1e-40], dtype=F64)
    assert precision._ulp(v, BF16).tolist()[:3] == [2**-7, 2**-7, 2**-5]
    assert precision._ulp(v, F32)[0] == 2**-23
    assert precision._ulp(v, BF16)[3] == torch.finfo(BF16).tiny * 2**-7  # below the normals


def test_numerics_read_the_same_on_every_card_and_judge_nothing():
    """Relative L2 against the rounded and the unrounded golden, absolute error quantiles,
    and a near-zero region fixed by the golden alone."""
    import torch

    from maestro_etude.precision import compare_tensor

    golden = torch.tensor([1.0, -2.0, 4.0, 1e-9, 3.0], dtype=torch.float64)
    impl = torch.tensor([1.0, -2.0, 4.0, 1e-3, -3.0], dtype=torch.float32)
    res = compare_tensor(impl, None, golden)
    n = res["numerics"]
    assert n["sign_flips"] == 1  # -3 against 3
    assert n["near_zero_total"] == 1 and n["near_zero_errors"] == 1
    assert n["abs_err_max"] == pytest.approx(6.0) and n["abs_err_p50"] == 0.0
    assert n["rel_l2"] == pytest.approx(6.0 / float(golden.float().double().norm()), rel=1e-6)
    assert n["made_non_finite"] == 0
    same = compare_tensor(golden.float(), None, golden)
    assert same["numerics"]["rel_l2"] == 0.0 and same["verdict"] == "pass"
    inf = compare_tensor(
        torch.tensor([float("inf"), 1.0]), None, torch.tensor([1.0, 1.0], dtype=torch.float64)
    )
    assert inf["numerics"]["made_non_finite"] == 1


def test_relative_l2_against_a_zero_or_saturated_golden():
    """All-zero golden: 0 when the output is zero too, infinite otherwise, against the
    rounded and the unrounded golden alike. A golden beyond the dtype's range (saturated
    when rounded) has no finite error against its unrounded value and is left out there."""
    import torch

    from maestro_etude.precision import compare_tensor

    zero = torch.zeros(4, dtype=torch.float64)
    n = compare_tensor(torch.zeros(4), None, zero)["numerics"]
    assert n["rel_l2"] == n["rel_l2_exact"] == 0.0
    n = compare_tensor(torch.tensor([0.0, 0.0, 0.0, 1.0]), None, zero)["numerics"]
    assert n["rel_l2"] == n["rel_l2_exact"] == float("inf")
    top = torch.finfo(torch.float32).max
    out = torch.tensor([top, 1.0, 2.0])
    inf = torch.tensor([float("inf"), 1.0, 2.0], dtype=torch.float64)
    n = compare_tensor(out, None, inf)["numerics"]
    assert n["rel_l2_exact"] == 0.0  # the in-range positions agree; the infinite one is out
    big = torch.tensor([1e300, 1.0, 2.0], dtype=torch.float64)  # finite, beyond fp32
    n = compare_tensor(out, None, big)["numerics"]
    assert n["rel_l2_exact"] == pytest.approx(1.0)  # all but nothing of 1e300 is lost
