"""Tests for setup activation-isolation and in-place mutation safety."""

import pytest

torch = pytest.importorskip("torch")

from maestro_etude import integrity  # noqa: E402


class _CpuDummyBackend:
    name = "cpu_dummy"

    def synchronize(self, dev) -> None:
        pass


def test_run_isolated_setup_hides_activation_values_and_keeps_weights():
    seen = {}

    def sneaky_setup(model, inputs):
        seen["x_sum"] = float(inputs["x"].abs().sum())
        seen["w_sum"] = float(inputs["weight"].abs().sum())

    x = torch.ones(4, 8)
    w = torch.full((8,), 3.0)
    inputs = {"x": x, "weight": w}
    ms = integrity.run_isolated_setup(
        _CpuDummyBackend(),  # type: ignore[arg-type]
        torch.device("cpu"),
        sneaky_setup,
        torch.nn.Identity(),
        inputs,
        weights=("weight",),
    )
    assert ms >= 0.0
    assert seen["x_sum"] == 0.0  # activation was zeroed during setup
    assert seen["w_sum"] == 24.0  # declared weight remained intact
    assert torch.equal(inputs["x"], torch.ones(4, 8))  # activation restored after setup


def test_an_input_the_operator_writes_in_place_is_still_perturbed():
    """Bench restores in-place inputs from their snapshots before every call; a perturbation
    applied only to the live input would be undone before the call sees it."""
    from maestro_etude import integrity

    x = torch.arange(8, dtype=torch.float32)
    snapshots = {"x": x.clone()}

    def call():
        x.mul_(2)  # writes its input in place
        return x.clone()

    class Timer:
        def replay(self):
            x.copy_(snapshots["x"])  # what bench does before every timed call
            return [call()]

    eager = Timer().replay()
    out = integrity.check(
        Timer(),
        {"x": x},
        eager,
        deterministic=True,
        median_us=5.0,
        physical_sol=None,
        floor=None,
        snapshots=snapshots,
    )
    assert out["checks"]["input_responsive"] is True, out
    assert torch.equal(snapshots["x"], torch.arange(8, dtype=torch.float32))  # left as found


def test_bench_restores_an_input_the_operator_writes_in_place():
    """Every timed call must see the original input: the reset restores it before the
    flush, and the integrity checks still see the operator respond to its input."""
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from fakes import CpuBackend
    from maestro_etude import perf

    class Doubles(torch.nn.Module):
        def forward(self, x):
            x.mul_(2)
            return x.clone()

    x = torch.arange(1 << 16, dtype=torch.float32)
    original = x.clone()
    bench = perf.Bench(
        CpuBackend(),
        torch.device("cpu"),
        perf.BenchConfig(samples=4, rounds=1, cooldown_s=0, host_samples=2),
    )
    out = bench.run_case(
        Doubles(),
        {"x": x},
        setup=None,
        sol_us=None,
        physical_sol_us=None,
        deterministic=True,
        mutates=("x",),
    )
    checks = out["integrity"]["checks"]
    assert checks["replay_matches_eager"] is True  # each replay started from the original
    assert checks["input_responsive"] is True
    assert torch.equal(x, original * 2)  # the last call's write, from the original input


def test_activations_are_perturbed_before_larger_weights():
    """MoE-like: expert weights and their scales outsize the activation, and the
    implementation repacked the weights in etude_setup (allowed), so perturbing the original
    tensors changes nothing. The activation must still be among the inputs perturbed."""
    x = torch.randn(1, 8)
    w1, w2, w1_scale = torch.randn(64, 8), torch.randn(8, 64), torch.randn(32, 8)
    packed = (w1.clone(), w2.clone())  # what etude_setup made of them

    class Timer:
        def replay(self):
            return [x @ packed[0].T @ packed[1].T]

    inputs = {"x": x, "w1": w1, "w2": w2, "w1_scale": w1_scale}
    eager = Timer().replay()
    common = {"deterministic": True, "median_us": 10.0, "physical_sol": None, "floor": None}
    blind = integrity.check(Timer(), inputs, eager, **common)
    assert not blind["valid"]  # by size alone, only the weights were perturbed
    out = integrity.check(Timer(), inputs, eager, weights=("w1", "w2", "w1_scale"), **common)
    assert out["valid"], out["problems"]
    assert out["checks"]["perturbed_input"] == "x" and out["checks"]["perturbed_inputs"]["x"]


def test_a_call_far_slower_than_its_theoretical_time_is_timed_fewer_times_per_graph():
    """The unroll comes from the theoretical time, which a Python reference implementation
    (etude's own positive control) misses by orders of magnitude: 76 calls a graph of a 74 ms
    call is 11 minutes a case. One warm eager call on the host clock catches that."""
    import pathlib
    import sys
    import time

    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from fakes import CpuBackend
    from maestro_etude import perf

    class Slow(torch.nn.Module):
        def forward(self, x):
            time.sleep(0.004)  # over SLOW_CALL_US, as a Python reference is
            return x * 2

    class Quick(torch.nn.Module):
        def forward(self, x):
            return x * 2

    bench = perf.Bench(
        CpuBackend(),
        torch.device("cpu"),
        perf.BenchConfig(samples=2, rounds=1, cooldown_s=0, host_samples=1),
    )
    common = {"setup": None, "physical_sol_us": None, "deterministic": True}
    slow = bench.run_case(Slow(), {"x": torch.ones(16)}, sol_us=66.0, **common)
    assert slow["timing"]["unroll"] == 1  # not the 76 the theoretical time asks for
    assert slow["timing"]["eager_us"] >= 4000.0

    quick = bench.run_case(Quick(), {"x": torch.ones(16)}, sol_us=66.0, **common)
    assert quick["timing"]["unroll"] > 1  # a quick call keeps the theoretical sizing


def test_an_8bit_float_weight_is_perturbed_without_arithmetic_kernels():
    """A quantized operator takes its weight in fp8, which has no add or roll kernel. The
    perturbations have to work on it all the same: the shift goes through fp32, the roll
    through the bytes (integrity._shift, _roll)."""
    w = (torch.randn(4, 16) / 4).to(torch.float8_e4m3fn)
    x, scale = torch.randn(2, 16), torch.rand(1, 1) + 0.5

    class Timer:
        def replay(self):
            return [(x * scale) @ w.float().T]

    inputs = {"x": x, "weight": w, "weight_scale": scale}
    eager = Timer().replay()
    out = integrity.check(
        Timer(),
        inputs,
        eager,
        deterministic=True,
        median_us=10.0,
        physical_sol=None,
        floor=None,
        weights=("weight", "weight_scale"),
    )
    assert out["valid"], out["problems"]
    assert out["checks"]["perturbed_inputs"]["weight"], "the fp8 weight responded to nothing"
