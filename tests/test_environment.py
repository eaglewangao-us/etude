"""Where etude meets the environment it runs in: what it finds out for itself,
what it refuses, and what it reports. Everything here runs on the CPU fake backend."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from fakes import CpuBackend  # noqa: E402
from maestro_etude import EtudeError, doctor, precision  # noqa: E402
from maestro_etude.backends import detect_backend  # noqa: E402
from maestro_etude.impls import load_impl  # noqa: E402
from maestro_etude.operators import load_operator  # noqa: E402
from maestro_etude.provenance import loaded_packages  # noqa: E402
from maestro_etude.results import read_jsonl  # noqa: E402
from maestro_etude.session import Session  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PYTORCH_IMPL = ROOT / "impls" / "portable" / "pytorch" / "rms_norm_bf16.py"
SPEC_RECORD = {"item": "x", "unit": "GB/s", "status": "not_measured", "value": None}


# ---------------------------------------------------------------- the backend is detected


class _Named(CpuBackend):
    def __init__(self, name: str, vendor: str, usable: bool) -> None:
        super().__init__(usable=usable)
        self.name, self.vendor = name, vendor


def test_the_one_backend_that_recognizes_the_device_is_chosen():
    a, b = _Named("a", "VendorA", False), _Named("b", "VendorB", True)
    assert detect_backend([a, b]) is b


def test_no_backend_recognizing_the_device_is_refused_with_what_was_expected():
    with pytest.raises(EtudeError) as e:
        detect_backend([_Named("a", "VendorA", False), _Named("b", "VendorB", False)])
    msg = str(e.value)
    assert "no verified backend recognizes" in msg
    assert "'VendorA'" in msg and "'VendorB'" in msg and f"PyTorch {torch.__version__}" in msg


def test_two_backends_recognizing_the_device_is_refused():
    with pytest.raises(EtudeError, match="more than one backend"):
        detect_backend([_Named("a", "VendorA", True), _Named("b", "VendorB", True)])


# ---------------------------------------------------------------- the session refuses


def test_a_device_index_this_process_cannot_see_is_refused():
    with pytest.raises(EtudeError, match="sees 2 cpu_fake device"):
        Session(CpuBackend(), device_index=2)
    with pytest.raises(EtudeError, match="peer device must differ"):
        Session(CpuBackend(), device_index=1, peers=[1])


def test_a_device_held_before_the_first_reading_voids_the_exclusivity_evidence(tmp_path):
    be = CpuBackend()
    be.holds_context = True  # as if recognizing the backend had opened a context
    s = Session(be)
    s.add("spec", SPEC_RECORD)
    s.write(tmp_path / "r.jsonl")
    ex = read_jsonl([tmp_path / "r.jsonl"])[0]["exclusivity"]
    assert ex["evidence"] is False
    assert any("already held the device at the first reading" in r for r in ex["reasons"])


def test_a_clean_start_keeps_the_exclusivity_evidence(tmp_path):
    s = Session(CpuBackend())
    s.add("spec", SPEC_RECORD)
    s.write(tmp_path / "r.jsonl")
    assert read_jsonl([tmp_path / "r.jsonl"])[0]["exclusivity"]["evidence"] is True


# ---------------------------------------------------------------- versions are observed


def test_the_versions_actually_loaded_are_recorded(tmp_path, monkeypatch):
    pkg = tmp_path / "site" / "vendorpkg_probe"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "1.2.3"\n')
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    impl = tmp_path / "uses_vendor.py"
    impl.write_text(
        PYTORCH_IMPL.read_text().replace(
            "import torch\n", "import torch\nimport vendorpkg_probe\n", 1
        )
    )
    op = load_operator("rms_norm_bf16")
    cases = [c for c in op.shapes.cases if c["id"] == "kimik3-decode-t32"]
    with Session(CpuBackend()) as s:
        precision.run(s, op, load_impl(impl), cases, ("basic",))
    s.write(tmp_path / "p.jsonl")
    packages = read_jsonl([tmp_path / "p.jsonl"])[0]["software"]["packages"]
    assert packages.get("vendorpkg_probe") == "1.2.3"
    assert "maestro_etude" not in packages and "torch" not in packages
    assert not any(n.startswith("etude_") for n in packages)
    sys.modules.pop("vendorpkg_probe", None)


def test_loaded_packages_leave_out_the_standard_library():
    assert not ({"os", "json", "pathlib"} & set(loaded_packages()))


# ---------------------------------------------------------------- doctor


def test_doctor_reports_a_usable_machine_and_which_implementations_load(tmp_path):
    missing = tmp_path / "needs_stack.py"
    missing.write_text('import etude_test_no_such_package\nETUDE_STATE = "native"\n')
    lines: list[str] = []
    rc = doctor.run(0, [PYTORCH_IMPL, missing], candidates=[CpuBackend()], out=lines.append)
    text = "\n".join(lines)
    assert rc == 0, text
    for item in ("backend", "early context", "device", "timing events", "graph capture"):
        assert any(line.startswith("ok") and f" {item} " in line for line in lines), item
    assert "pytorch/F.rms_norm (native)" in text
    assert "it needs the module 'etude_test_no_such_package'" in text


def test_doctor_tries_the_implementations_meant_for_this_hardware():
    """By default the portable ones and the detected backend's own; one filed under another
    backend, when named, is reported as compare and bench would refuse it."""
    lines: list[str] = []
    doctor.run(0, candidates=[CpuBackend()], out=lines.append)
    impl_lines = [line for line in lines if " implementation " in line]
    assert impl_lines and all("portable/pytorch" in line for line in impl_lines), impl_lines
    lines.clear()
    nvidia = ROOT / "impls" / "nvidia" / "sglang" / "rms_norm_bf16.py"
    doctor.run(0, [nvidia], candidates=[CpuBackend()], out=lines.append)
    assert any(line.startswith("--") and "filed under impls/nvidia/" in line for line in lines)


def test_doctor_fails_where_no_backend_recognizes_the_device():
    lines: list[str] = []
    rc = doctor.run(0, [], candidates=[CpuBackend(usable=False)], out=lines.append)
    assert rc == 1 and any(line.startswith("FAIL backend") for line in lines)


# ---------------------------------------------------------------- running from a checkout


def test_bin_etude_runs_from_a_checkout_without_pythonpath(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run(
        [sys.executable, str(ROOT / "bin" / "etude"), "list"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert "rms_norm_bf16" in r.stdout
