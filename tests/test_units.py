"""Pure pieces of the layers: record payloads, derived numbers, peaks, telemetry summaries."""

from __future__ import annotations

import pytest

from maestro_etude import EtudeError, roofline
from maestro_etude.backends.telemetry import SampledTelemetry
from maestro_etude.results import recipe_family

CASE = {
    "calls_per_step": 61,
    "cost_sharing": "per_call",
    "Q_read_bytes": 3_000,
    "Q_write_bytes": 1_000,
}


def test_derived_metrics_only_for_a_valid_measurement():
    perf = pytest.importorskip("maestro_etude.perf")
    assert perf.derived_metrics(CASE, 2.0, False, 1.0, 1.5) == {}
    assert perf.derived_metrics(CASE, None, True, 1.0, 1.5) == {}
    d = perf.derived_metrics(CASE, 2.0, True, 1.0, 1.5)
    assert d["sol_attainment"] == pytest.approx(0.75)  # the floor bounds the SOL from below
    assert d["per_step_us"] == {"": {"": pytest.approx(122.0)}}  # an older shape set
    assert d["achieved_bandwidth_Bps"] == pytest.approx(4_000 / 2e-6)
    shared = perf.derived_metrics(dict(CASE, cost_sharing="per_step"), 2.0, True, None, 1.5)
    assert shared["per_step_us"] == {"": {"": 2.0}} and shared["sol_attainment"] is None


def test_step_time_is_per_deployment():
    """A shape from several deployments costs a step in each of them; one deployment's target
    and draft calls add up."""
    perf = pytest.importorskip("maestro_etude.perf")
    case = {
        "cost_sharing": "per_call",
        "Q_read_bytes": 3_000,
        "Q_write_bytes": 1_000,
        "source": {
            "model": "glm53",
            "deployments": [
                {
                    "deployment": "glm53-sglang-ll",
                    "tier": 4,
                    "path": "verify",
                    "calls_per_step": 78,
                },
                {"deployment": "glm53-sglang-ll", "tier": 4, "path": "draft", "calls_per_step": 5},
                {"deployment": "glm53-vllm", "tier": 16, "calls_per_step": 1},
            ],
        },
    }
    d = perf.derived_metrics(case, 2.0, True, None, 1.5)
    assert d["per_step_us"] == {"glm53-sglang-ll": {"4": 166.0}, "glm53-vllm": {"16": 2.0}}


def test_calls_at_exclusive_tiers_do_not_add_up():
    """The review's two cases: an RMSNorm shape called 40 times at each of three prefill
    tiers of one deployment was costed at 120 calls a step; a GLM lm_head shape that one
    deployment reaches at B=4 on its main path and at B=8 in draft_extend was costed twice."""
    from maestro_etude.deployments import calls_per_step

    rms = {
        "source": {
            "deployments": [
                {
                    "deployment": "dsv41flash-sglang-ll",
                    "tier": t,
                    "path": "replay_tail",
                    "calls_per_step": 40,
                }
                for t in (8192, 16384, 32768)
            ]
        }
    }
    assert calls_per_step(rms) == {"dsv41flash-sglang-ll": {"8192": 40, "16384": 40, "32768": 40}}
    head = {
        "source": {
            "deployments": [
                {"deployment": "glm53-sglang-ht", "tier": 4, "calls_per_step": 1},
                {
                    "deployment": "glm53-sglang-ht",
                    "tier": 8,
                    "path": "draft_extend",
                    "calls_per_step": 1,
                },
            ]
        }
    }
    assert calls_per_step(head) == {"glm53-sglang-ht": {"4": 1, "8": 1}}


@pytest.mark.parametrize(
    "result,status",
    [
        (None, "not_implemented"),
        ({"value": None, "error": "RuntimeError()"}, "error"),
        ({"value": 3.9e12, "stats": {}}, "measured"),
    ],
)
def test_spec_record_status(result, status):
    spec = pytest.importorskip("maestro_etude.spec")
    item = next(i for i in spec.ITEMS if i.id == "hbm_read")
    info = {"model": "X", "memory_bandwidth_computed_Bps": 4.8e12}
    rec = spec.record_payload(item, result, info)
    assert rec["status"] == status
    assert (rec["reason"] is not None) is (result is None)
    assert rec["computed"]["value"] == 4.8e12  # driver-computed, read at run time
    assert not {"nominal", "hardware_file", "achieved_over_nominal"} & set(rec)
    if status == "measured":
        assert rec["achieved_over_computed"] == pytest.approx(3.9 / 4.8)


def test_a_spec_item_without_a_skip_reason_is_not_measured():
    spec = pytest.importorskip("maestro_etude.spec")
    item = next(i for i in spec.ITEMS if i.id == "p2p_unidirectional")
    assert spec.record_payload(item, None, {"model": "X"})["status"] == "not_measured"


def _spec(model, item, value):
    return {"kind": "spec", "device": {"model": model}, "item": item, "value": value,
            "unit": "B/s", "run_id": "r"}  # fmt: skip


def test_measured_peaks_come_from_this_device_model_only():
    peaks, src = roofline.measured_peaks(
        [_spec("H20-3e", "hbm_copy", 3.9e12), _spec("H20-3e", "hbm_read", None)], "H20-3e"
    )
    assert peaks == {"hbm_copy": 3.9e12} and set(src) == {"hbm_copy"}
    with pytest.raises(EtudeError, match="measured on H200"):
        roofline.measured_peaks([_spec("H200", "hbm_copy", 4.0e12)], "H20-3e")


def test_recipe_family_knows_the_renamed_graph_recipe():
    def rec(r):
        return {"timing": {"recipe": r}}

    assert recipe_family(rec("graph_l2flush_diff")) == "graph"
    assert recipe_family(rec("cuda_graph_l2flush_diff")) == "graph"
    assert recipe_family(rec("profiler_kernel_sum_l2flush")) == "profiler"
    assert recipe_family(rec("something_new")) is None
    assert recipe_family({"timing": None}) is None


class _Fixed(SampledTelemetry):
    source = "fixed"

    def sample(self):
        return (1500.0, 300.0, 60.0)


def test_sampled_telemetry_summarises_its_window():
    t = _Fixed(period=0.01)
    t.boost_mhz, t.power_limit_w = 2000.0, 500.0
    t.samples = [(1.0, 1400.0, 250.0, 55.0), (2.0, 1500.0, 300.0, 60.0), (9.0, 100.0, 1.0, 1.0)]
    s = t.summary(0.5, 2.5)
    assert s["available"] and s["source"] == "fixed" and s["n_samples"] == 2
    assert s["sm_clock_mhz"]["max"] == 1500.0 and s["power_w"]["max"] == 300.0
    assert s["sustained_over_boost"] == pytest.approx(0.75)
    assert s["power_over_limit_max"] == pytest.approx(0.6)


def test_unavailable_telemetry_says_why_and_never_samples():
    t = _Fixed(period=0.01, unavailable="tool not found")
    t.start()
    t.stop()
    assert t.summary() == {"available": False, "reason": "tool not found"}
    assert t.samples == []


def test_bottleneck_is_launch_only_for_an_operator_without_work():
    """Missing peaks leave the bottleneck unknown; they do not make every case launch-bound."""
    no_peaks = roofline.sol_us(CASE, {}, floor_us=1.1)
    assert no_peaks["sol_us"] is None and no_peaks["dynamic_resource"] is None
    assert no_peaks["missing"] == ["hbm_copy"]
    no_work = roofline.sol_us({"Q_read_bytes": 0, "Q_write_bytes": 0}, {}, floor_us=1.1)
    assert no_work["dynamic_resource"] == "launch"
    tiny = roofline.sol_us(CASE, {"hbm_copy": 4e12}, floor_us=1.1)
    assert tiny["dynamic_resource"] == "launch"  # 1 ns of traffic under a 1.1 us floor
    big = roofline.sol_us(dict(CASE, Q_read_bytes=4e9), {"hbm_copy": 4e12}, floor_us=1.1)
    assert big["dynamic_resource"] == "hbm"


def test_sol_takes_the_slowest_resource_at_the_best_measured_peaks():
    case = {"Q_read_bytes": 8e9, "Q_write_bytes": 2e9, "W_flops": {"fp32": 1e12, "bf16": 4e13}}
    peaks = {
        "hbm_copy": 3.8e12,
        "hbm_read": 4.5e12,
        "hbm_write": 2e12,
        "fp32_simt": 4e13,
        "gemm_bf16": 1.4e14,
    }
    r = roofline.sol_us(case, peaks, floor_us=2.0)
    # memory at the best peak (read), but no faster than writing at the write peak
    assert r["memory_peak_item"] == "hbm_read"
    assert r["terms"]["memory"] == pytest.approx(max(1e10 / 4.5e12, 2e9 / 2e12) * 1e6)
    assert r["terms"]["compute_bf16"] == pytest.approx(4e13 / 1.4e14 * 1e6)
    assert (r["bound"], r["dynamic_resource"], r["missing"]) == ("compute", "tensor_core", [])
    assert r["sol_us"] == r["terms"]["compute_bf16"]
    fp32 = roofline.sol_us(dict(case, W_flops={"fp32": 1e14}), peaks)
    assert fp32["dynamic_resource"] == "fp32_alu"  # FP32 arithmetic, not the special function units
    no_bf16 = roofline.sol_us(case, {k: v for k, v in peaks.items() if k != "gemm_bf16"})
    assert no_bf16["sol_us"] is None and no_bf16["missing"] == ["gemm_bf16"]


def test_physical_bound_is_the_bytes_at_the_theoretical_bandwidth():
    assert roofline.physical_sol_us(CASE, 4e12) == 4_000 / 4e12 * 1e6
    assert roofline.physical_sol_us(CASE, None) is None
    assert roofline.physical_sol_us({"Q_read_bytes": 0, "Q_write_bytes": 0}, 4e12) is None
