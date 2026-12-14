"""Device access goes through backends/ only."""

from __future__ import annotations

import io
import os
import pathlib
import re
import subprocess
import sys
import tokenize

import pytest

from maestro_etude import EtudeError

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "maestro_etude"
DEVICE_MODULE = re.compile(r"\btorch\s*\.\s*(cuda|npu|mlu|musa|xpu|backends\s*\.\s*cuda)\b")


def _code_only(path: pathlib.Path) -> str:
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            out.append(tok.string)
    return " ".join(out)


def test_no_device_module_outside_backends():
    offenders = []
    for p in sorted(SRC.rglob("*.py")):
        if "backends" in p.relative_to(SRC).parts:
            continue
        m = DEVICE_MODULE.search(_code_only(p))
        if m:
            offenders.append(f"{p.relative_to(SRC)}: {m.group(0)}")
    assert not offenders, "call the Backend instead: " + "; ".join(offenders)


def test_generic_kernels_have_no_vendor_cache_hint():
    code = _code_only(SRC / "kernels" / "triton_bandwidth.py")
    src = (SRC / "kernels" / "triton_bandwidth.py").read_text(encoding="utf-8")
    assert '".cg"' not in src and "'.cg'" not in src, "cache hints come from Backend.cache_modifier"
    assert "cache_modifier" in code


def test_unverified_capabilities_say_no():
    pytest.importorskip("torch")
    from maestro_etude.backends.base import TorchDeviceBackend

    class _Missing(TorchDeviceBackend):
        name = "missing_vendor"
        torch_device_type = "no_such_device_module"

    be = _Missing()
    assert not be.available()
    assert not be.supports_graph(None)  # type: ignore[arg-type]
    assert be.profiler_activity() is None
    assert be.compute_processes(None) is None  # type: ignore[arg-type]
    assert be.telemetry(None).summary()["available"] is False  # type: ignore[arg-type]
    for tf32 in (True, False):  # a plain fp32 matmul may silently run on TF32 tensor cores
        with pytest.raises(NotImplementedError):
            be.fp32_matmul(tf32=tf32)
    assert be.unverified_peaks() == {}  # a backend names the items it does not report as peaks


def test_a_peak_the_probe_does_not_reach_is_recorded_as_not_measured():
    """A spec item a backend declares unverified carries that reason instead of a value:
    nvidia's torch._int_mm reaches a quarter of a CUTLASS int8 GEMM on the same card, so
    etude reports no INT8 peak there rather than letting an efficiency divide by it."""
    pytest.importorskip("torch")
    spec = pytest.importorskip("maestro_etude.spec")
    from maestro_etude.backends import get_backend

    unverified = get_backend("nvidia").unverified_peaks()
    assert "gemm_int8" in unverified and "int8" in unverified["gemm_int8"]
    assert "gemm_bf16" not in unverified  # a bf16 matmul does reach the vendor library's kernel
    assert get_backend("metax").unverified_peaks() == {}  # there the same call reports the card

    item = next(i for i in spec.ITEMS if i.id == "gemm_int8")
    rec = spec.record_payload(item, None, {"model": "X"}, unverified)
    assert rec["status"] == "not_implemented"
    assert rec["value"] is None and rec["reason"] == unverified["gemm_int8"]
    # and without the backend's dictionary the item has no reason of its own to skip
    assert spec.record_payload(item, None, {"model": "X"})["status"] == "not_measured"


def test_the_int8_matmul_kernel_sweeps_the_layout_and_checks_its_product():
    """The kernel that measures gemm_int8: its sweep, and that a timed configuration is
    checked against an exact reference first. Which axis of B is contiguous decides the rate
    on Hopper (no transpose modifier for integer warp-group matmul), so it is swept in
    spec.measure_gemm_int8 and the best layout reported."""
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from maestro_etude.kernels.triton_gemm_int8 import TritonInt8Gemm

    k = TritonInt8Gemm()
    cfgs = k.configs()
    assert len(cfgs) >= 8 and len(set(cfgs)) == len(cfgs)
    assert all(bk >= 32 for _, _, bk, _, _, _ in cfgs)  # an int8 dot wants k of 32 or more
    assert "bm=128,bn=128,bk=128,group=8,warps=8,stages=3" in {k.key(c) for c in cfgs}
    assert k.describe()["accumulator"] == "int32"

    from maestro_etude import EtudeError
    from maestro_etude.backends import detect_backend

    try:
        be = detect_backend()
    except EtudeError:
        pytest.skip("no device to run the kernel on")
    dev = be.device(0)
    kernels = be.int8_gemm_kernels(dev)
    assert kernels is not None, "a backend with Triton offers the int8 matmul kernel"
    ran = {True: 0, False: 0}
    for k_contiguous in (True, False):  # the layout that reaches the peak, and the other one
        for cfg in kernels.configs():
            try:
                kernels.check(dev, cfg, k_contiguous=k_contiguous)  # exact product or raise
            except RuntimeError as e:
                if "is wrong in" in str(e):
                    raise
                continue  # a tile shape this card cannot run (shared or private memory)
            except Exception:  # noqa: BLE001 - a tile shape the compiler or the driver refuses
                continue
            ran[k_contiguous] += 1
    assert ran[True], "no configuration ran on the K-contiguous layout, the one that peaks"
    assert sum(ran.values()) >= 2, f"too few configurations ran on this card: {ran}"


def test_only_verified_backends_are_offered():
    pytest.importorskip("torch")
    from maestro_etude.backends import backend_names, get_backend

    assert set(backend_names()) == {"nvidia", "metax", "iluvatar"}
    for name in backend_names():
        assert get_backend(name).name == name
    assert get_backend("metax").torch_device_type == "cuda"
    for name in ("auto", "cuda", "ascend", "hygon", "base", "telemetry"):
        with pytest.raises(ValueError, match="no verified backend"):
            get_backend(name)


ACME = """
from maestro_etude.backends.base import TorchDeviceBackend


class AcmeBackend(TorchDeviceBackend):
    name = "acme"
    torch_device_type = "cpu"
    vendor = "Acme"
    env_prefixes = ("ACME_",)
"""


def test_a_new_vendor_is_one_new_file(tmp_path, monkeypatch):
    """Adding a backend edits no existing file: backends/<name>.py defining the class whose
    `name` is <name> makes it detectable, gives it impls/<name>/, and records its
    environment variables."""
    pytest.importorskip("torch")
    import maestro_etude.backends as backends
    from maestro_etude import provenance
    from maestro_etude.impls import check_platform

    (tmp_path / "acme.py").write_text(ACME)
    (tmp_path / "broken.py").write_text("X = 1\n")
    monkeypatch.setattr(backends, "__path__", [*backends.__path__, str(tmp_path)])
    assert {"acme", "broken"} <= set(backends.backend_names())
    acme = backends.get_backend("acme")
    assert acme.vendor == "Acme"
    with pytest.raises(ValueError, match="broken.py defines no backend class named 'broken'"):
        backends.get_backend("broken")

    check_platform("impls/acme/vendorlib/rms_norm_bf16.py", "acme")
    with pytest.raises(EtudeError, match="filed under impls/acme/"):
        check_platform("impls/acme/vendorlib/rms_norm_bf16.py", "nvidia")

    monkeypatch.setenv("ACME_FAST_MATH", "1")
    monkeypatch.setenv("MACA_CACHE_PATH", "/tmp/x")
    env = provenance.relevant_env(acme.env_prefixes)
    assert env["ACME_FAST_MATH"] == "1" and "MACA_CACHE_PATH" not in env
    assert "MACA_CACHE_PATH" in provenance.relevant_env(backends.get_backend("metax").env_prefixes)


TORCH_FREE = (
    "maestro_etude.backends",
    "maestro_etude.baseline",  # etude baseline builds a ruler from records alone
    "maestro_etude.backends.telemetry",
    "maestro_etude.cli",
    "maestro_etude.compare_chips",
    "maestro_etude.operators",
    "maestro_etude.report.html",
    "maestro_etude.report.public",
    "maestro_etude.results",
    "maestro_etude.roofline",
    "maestro_etude.stats",
)


def test_reports_need_no_torch():
    """`etude report` runs on machines without PyTorch (results are copied off the test box),
    so the result contract, the comparison and the report import no torch."""
    code = (
        f"import sys, importlib; [importlib.import_module(m) for m in {TORCH_FREE!r}]; "
        "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if m.startswith('torch'))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(SRC.parent)},
    )
    assert r.returncode == 0, r.stderr


def test_mx_smi_process_table():
    """Format of `mx-smi --show-process`."""
    pytest.importorskip("torch")
    from maestro_etude.backends.metax import parse_processes

    empty = """|  GPU                    PID         Process Name                 GPU Memory     |
|=================================================================================|
|  no process found                                                               |"""
    assert parse_processes(empty) == []
    busy = """|=================================================================================|
|  0                  3921742         python                       22             |
|  1                  3921800         python                       4096           |"""
    assert [p["pid"] for p in parse_processes(busy)] == [3921742, 3921800]
    assert [p["pid"] for p in parse_processes(busy, gpu_id=1)] == [3921800]


def test_ixsmi_process_list_and_unlisted_memory():
    """Two ixsmi CSV queries. Memory the listed processes do not account for is reported as
    an unlisted process."""
    pytest.importorskip("torch")
    from maestro_etude.backends.iluvatar import processes_on

    gpus = "14, GPU-1a2b3c4d-0001, 908\n15, GPU-1a2b3c4d-0002, 66\n"
    apps = "GPU-1a2b3c4d-0001, 2340359, 830\n"
    assert processes_on(gpus, apps, "1a2b3c4d-0001") == [{"pid": 2340359, "used_mib": 830.0}]
    assert processes_on(gpus, apps, "1a2b3c4d-0002") == []
    assert processes_on(gpus, apps, "nonexistent") is None
    held = processes_on("4, GPU-aaaa, 25416\n", "", "aaaa")
    assert [p["pid"] for p in held] == [-1] and held[0]["used_mib"] == 25416.0


def test_mx_smi_card_is_found_by_uuid():
    """`mx-smi -L`: a card is found by its UUID, not by torch's index."""
    pytest.importorskip("torch")
    from maestro_etude.backends.metax import physical_index

    listing = """mx-smi  version: 2.3.4
GPU#0    MXC500      0000:08:00.0   Available (UUID: GPU-0a0a0a0a-b1b1-c2c2-d3d3-e4e4e4e4e4e4)
GPU#3    MXC500      0000:11:00.0   Available (UUID: GPU-3f3f3f3f-a1a1-b2b2-c3c3-d4d4d4d4d4d4)"""
    assert physical_index(listing, "3f3f3f3f-a1a1-b2b2-c3c3-d4d4d4d4d4d4") == 3
    assert physical_index(listing, "GPU-0A0A0A0A-B1B1-C2C2-D3D3-E4E4E4E4E4E4") == 0
    assert physical_index(listing, "ffffffff") is None


def test_theoretical_bandwidth_from_device_properties():
    """Bus width and memory clock as torch reports them: 5120 bit at 1600 MHz, two
    transfers per clock, 2.05 TB/s."""
    torch = pytest.importorskip("torch")
    from maestro_etude.backends.base import memory_attrs

    class Props:
        memory_bus_width = 5120
        memory_clock_rate = 1600000  # kHz

    m = memory_attrs(Props())
    assert m["memory_bandwidth_computed_Bps"] == pytest.approx(2.048e12)
    assert m["memory_attr_source"] == "torch device properties"
    assert memory_attrs(object()) == {}  # torch builds that do not report them
    del torch


def test_only_a_real_out_of_memory_error_counts_as_one(monkeypatch):
    """Without torch's own OutOfMemoryError, a bare RuntimeError must not be recorded as
    running out of memory."""
    torch = pytest.importorskip("torch")
    from maestro_etude.backends.base import _oom_errors

    assert all(e is not RuntimeError for e in _oom_errors())
    monkeypatch.delattr(torch, "OutOfMemoryError", raising=False)
    assert _oom_errors() == (torch.cuda.OutOfMemoryError,)
    monkeypatch.delattr(torch.cuda, "OutOfMemoryError", raising=False)
    assert _oom_errors() == ()
