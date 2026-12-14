"""Implementations under test: they declare only what their code cannot say, a failed
import is reported as the environment's to fix, impls/portable/pytorch/ (PyTorch only) runs
end to end without any inference framework, and the repository files implementations by
platform so that adding a vendor changes no existing file."""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

from fakes import CpuBackend  # noqa: E402
from maestro_etude import EtudeError, perf, precision, repo_root, roofline  # noqa: E402
from maestro_etude.backends import backend_names  # noqa: E402
from maestro_etude.impls import PORTABLE, load_impl, negative_control, platform_impls  # noqa: E402
from maestro_etude.operators import load_operator  # noqa: E402
from maestro_etude.results import read_jsonl  # noqa: E402
from maestro_etude.session import Session  # noqa: E402

IMPLS_ROOT = pathlib.Path(__file__).resolve().parents[1] / "impls"
IMPLS = sorted(IMPLS_ROOT.glob("*/*/*.py"))
PYTORCH_IMPL = repo_root() / "impls" / "portable" / "pytorch" / "rms_norm_bf16.py"
DECLARABLE = {"ETUDE_STATE", "ETUDE_NOTE", "ETUDE_NAME", "ETUDE_COMPUTE_FORMAT"}


@pytest.mark.parametrize("path", IMPLS, ids=lambda p: str(p.relative_to(IMPLS_ROOT)))
def test_implementations_declare_only_what_their_code_cannot_say(path):
    names = {
        t.id
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name) and t.id.startswith("ETUDE_")
    }
    assert names <= DECLARABLE, f"not the implementation's to declare: {names - DECLARABLE}"
    assert {"ETUDE_STATE", "ETUDE_NOTE"} <= names


def _impl(tmp_path, body: str) -> pathlib.Path:
    p = tmp_path / "under_test.py"
    p.write_text(body + '\nETUDE_STATE = "native"\nETUDE_NOTE = "x"\nclass Model:\n    pass\n')
    return p


def test_a_missing_module_is_named(tmp_path):
    with pytest.raises(EtudeError) as e:
        load_impl(_impl(tmp_path, "import etude_test_no_such_package"))
    assert "needs the module 'etude_test_no_such_package'" in str(e.value)
    assert "does not have" in str(e.value)
    assert not any(m.startswith("etude_impl_under_test") for m in sys.modules)


def test_an_installed_module_that_does_not_load_is_told_apart(tmp_path, monkeypatch):
    pkg = tmp_path / "site" / "vendorpkg_broken"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        'raise ImportError("libvendor.so.1: cannot open shared object file")\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    with pytest.raises(EtudeError) as e:
        load_impl(_impl(tmp_path, "import vendorpkg_broken"))
    msg = str(e.value)
    assert "installed but did not load" in msg and "libvendor.so.1" in msg


def test_a_missing_file_and_a_bad_state_are_refused(tmp_path):
    with pytest.raises(EtudeError, match="no implementation file"):
        load_impl(tmp_path / "nope.py")
    p = tmp_path / "bad_state.py"
    p.write_text('ETUDE_STATE = "fast"\nclass Model:\n    pass\n')
    with pytest.raises(EtudeError, match="ETUDE_STATE must be one of"):
        load_impl(p)


def test_a_declared_compute_format_names_the_peak_the_efficiency_is_divided_by(tmp_path):
    """An implementation of a quantized operator may compute in another format than the
    checkpoint stores. The FLOPs stay the case's; the peak they are divided by
    is the declared format's, so the compute term is named for the format that ran."""
    case = {"W_flops": {"fp8": 2e12}, "Q_read_bytes": 0, "Q_write_bytes": 0}
    peaks = {"gemm_fp8_e4m3": 2e14, "gemm_bf16": 1e14}
    native = roofline.sol_us(case, peaks)
    emulated = roofline.sol_us(case, peaks, compute_format="bf16")
    assert set(native["terms"]) == {"compute_fp8"} and native["sol_us"] == pytest.approx(10_000)
    assert set(emulated["terms"]) == {"compute_bf16"} and emulated["sol_us"] == pytest.approx(
        20_000
    )
    # and the rate it ran at is the case's FLOPs, whatever the term is named
    rec = {"case": case, "roofline": emulated | {"peaks": {}}}
    eff = roofline.efficiency(rec, 40_000)
    assert eff and eff["resource"] == "tensor_core"
    assert eff["achieved"] == pytest.approx(2e12 / 0.04) and eff["efficiency"] == pytest.approx(0.5)

    p = _impl(tmp_path, 'ETUDE_COMPUTE_FORMAT = "bf16"')
    assert load_impl(p).compute_format == "bf16"
    assert load_impl(p).describe()["compute_format"] == "bf16"
    bad = tmp_path / "bad_format.py"
    bad.write_text(
        'ETUDE_STATE = "native"\nETUDE_COMPUTE_FORMAT = "int3"\nclass Model:\n    pass\n'
    )
    with pytest.raises(EtudeError, match="ETUDE_COMPUTE_FORMAT must be one of"):
        load_impl(bad)


def test_a_declared_format_is_refused_where_the_case_spans_several(tmp_path):
    """Which of the case's formats the declaration replaces cannot be guessed."""
    case = {"W_flops": {"bf16": 1e12, "fp32": 1e9}}
    with pytest.raises(EtudeError, match="spans 2 formats"):
        roofline.sol_us(case, {"gemm_bf16": 1e14}, compute_format="int8")


def test_the_pytorch_implementation_passes_precision_without_any_framework(tmp_path):
    op = load_operator("rms_norm_bf16")
    impl = load_impl(PYTORCH_IMPL)
    assert impl.describe()["public"]  # in the repository: anyone can rerun it
    cases = [c for c in op.shapes.cases if c["id"] in ("kimik3-decode-t32", "dsv41flash-decode-t1")]
    with Session(CpuBackend()) as s:
        precision.run(s, op, impl, cases, ("basic", "outlier", "boundary"))
    s.write(tmp_path / "p.jsonl")
    assert {r["result"]["verdict"] for r in read_jsonl([tmp_path / "p.jsonl"])} == {"pass"}


def test_the_pytorch_implementation_benches_without_any_framework(tmp_path):
    op = load_operator("rms_norm_bf16")
    cfg = perf.BenchConfig(samples=4, rounds=1, cooldown_s=0, host_samples=2, control_cases=1)
    with Session(CpuBackend()) as s:
        perf.run(
            s,
            op,
            [load_impl(PYTORCH_IMPL), negative_control(op)],
            case_patterns=["kimik3-decode-t32"],
            config=cfg,
        )
    s.write(tmp_path / "b.jsonl")
    by_role = {r["impl"]["role"]: r for r in read_jsonl([tmp_path / "b.jsonl"])}
    checks = by_role["under_test"]["integrity"]["checks"]
    assert checks["replay_matches_eager"] and checks["input_responsive"]
    assert not by_role["negative_control"]["integrity"]["valid"]


def test_implementations_are_filed_by_platform_then_stack():
    """impls/<platform>/<stack>/<operator>.py, where the platform is a backend etude knows or
    portable: one dimension per level, and a new vendor is a new directory."""
    operators = {p.parent.name for p in (repo_root() / "operators").glob("*/operator.toml")}
    for entry in IMPLS_ROOT.rglob("*"):
        rel = entry.relative_to(IMPLS_ROOT)
        if "__pycache__" in rel.parts or entry.is_dir():
            continue
        assert len(rel.parts) == 3, f"{rel}: expected <platform>/<stack>/<operator>.py"
        platform, _, name = rel.parts
        assert platform in (PORTABLE, *backend_names()), (
            f"{rel}: {platform} is not a backend etude knows"
        )
        assert name.removesuffix(".py") in operators, f"{rel}: no operator {name}"


def test_an_implementation_filed_under_another_backend_is_refused():
    nvidia = repo_root() / "impls" / "nvidia" / "sglang" / "rms_norm_bf16.py"
    with pytest.raises(EtudeError, match="filed under impls/nvidia/"):
        load_impl(nvidia, backend="metax")  # refused before importing sgl_kernel
    assert load_impl(PYTORCH_IMPL, backend="metax").name == "pytorch/F.rms_norm"


def test_the_users_own_file_runs_with_any_backend(tmp_path):
    assert load_impl(_impl(tmp_path, ""), backend="iluvatar").state == "native"


def test_the_code_path_is_the_directory_the_file_is_in(tmp_path):
    """impls/<platform>/<stack>/ in the repository, the directory's name elsewhere; the
    reference and the negative control are on no code path."""
    assert load_impl(PYTORCH_IMPL).describe()["stack"] == "portable/pytorch"
    own = tmp_path / "my-kernels" / "rms_norm_bf16.py"
    own.parent.mkdir()
    own.write_text(_impl(tmp_path, "").read_text())
    assert load_impl(own).describe()["stack"] == "my-kernels"
    op = load_operator("rms_norm_bf16")
    assert negative_control(op).describe()["stack"] is None


def test_an_unknown_platform_directory_is_refused(tmp_path, monkeypatch):
    for d in ("operators", "schema"):
        (tmp_path / d).mkdir()
    f = tmp_path / "impls" / "nobody" / "stack" / "op.py"
    f.parent.mkdir(parents=True)
    f.write_text('ETUDE_STATE = "native"\nETUDE_NOTE = "x"\nclass Model:\n    pass\n')
    monkeypatch.setenv("ETUDE_ROOT", str(tmp_path))
    with pytest.raises(EtudeError, match="neither impls/portable/ nor a backend"):
        load_impl(f, backend="nvidia")


def test_each_backend_sees_the_portable_implementations_and_its_own():
    rel = lambda ps: {str(p.relative_to(IMPLS_ROOT)) for p in ps}  # noqa: E731
    portable = rel(platform_impls(None))  # no backend known: the portable ones only
    assert "portable/pytorch/rms_norm_bf16.py" in portable
    assert all(p.startswith("portable/") for p in portable)
    metax = rel(platform_impls("metax"))
    assert "metax/sglang/rms_norm_bf16.py" in metax and "portable/pytorch/rms_norm_bf16.py" in metax
    assert not any(p.startswith(("nvidia/", "iluvatar/")) for p in metax)
