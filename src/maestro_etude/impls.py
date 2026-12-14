"""Implementations under test, the reference, and the negative control.

An implementation is a Python module with `class Model(nn.Module)` whose constructor and
forward match the reference. It declares only what its code cannot say:

    ETUDE_STATE = "native"            # native / emulated / unsupported / shape_adapted
    ETUDE_NOTE = "why this state"
    ETUDE_NAME = "vendor/kernel"      # optional, defaults to the file name
    ETUDE_COMPUTE_FORMAT = "int8"     # optional: the format its arithmetic runs in
    def etude_setup(model, inputs)    # optional one-time preparation, timed separately

A quantized operator is defined at the format its checkpoint stores, and an
implementation may compute it in another: dequantized to bf16, or requantized to int8 on a
card without fp8. The format decides which measured peak its roofline time is divided by,
and the code cannot say it — the arithmetic happens inside a vendor kernel. So the
implementation declares it, and a declaration that is not the case's own format renames the
roofline's compute term, so that an efficiency is never divided by a peak the kernel did
not use and a ratio across two formats does not decompose silently.

What it depends on is what it imports. Providing that is the user's side: etude runs in
whatever Python it is started with, and when an import fails it says which module is
missing, or which one is installed but would not load. The versions actually loaded are
recorded with every result (provenance.loaded_packages).

The repository files them by where they run, then by whose code path they call:

    impls/<platform>/<stack>/<operator>.py

<platform> is a registered backend (nvidia, metax, ...) or "portable" (PyTorch only, any
hardware); <stack> is the framework or library whose path is measured, bare for the path the
public set's models take by default (vllm) and suffixed otherwise (vllm-inductor). Adding a vendor adds a backend and a
directory here; no existing implementation changes. A repository implementation filed under
one backend is refused on another; a file outside impls/ (the user's own) runs anywhere.

The directory is the code path: records carry it as `impl.stack`, and one chip's run of one
code path covers every operator it has a file for (`impl_files`).
"""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from maestro_etude import EtudeError, repo_root, roofline
from maestro_etude.operators import Operator, load_module

IMPL_STATES = ("native", "emulated", "unsupported", "shape_adapted")
PORTABLE = "portable"
# The numeric formats an implementation can declare its arithmetic runs in: the precisions a
# measured peak exists for, so that declaring one names a denominator.
COMPUTE_FORMATS = tuple(roofline.FLOPS_PEAK_ITEM)


def impl_platform(path: str | pathlib.Path) -> str | None:
    """The platform a repository implementation is filed under (impls/<platform>/...); None
    for a file outside impls/."""
    try:
        rel = pathlib.Path(path).resolve().relative_to(repo_root() / "impls")
    except ValueError:
        return None
    return rel.parts[0] if len(rel.parts) > 1 else None


def impl_stack(path: str | pathlib.Path) -> str:
    """The code path an implementation file measures: the directory it is in. In the
    repository that is impls/<platform>/<stack>/, named "<platform>/<stack>"
    ("nvidia/sglang"); elsewhere, the name of the directory. A chip's run is one code path
    across operators, so this, not the per-operator ETUDE_NAME, is what names a baseline."""
    p = pathlib.Path(path).resolve()
    try:
        return p.parent.relative_to(repo_root() / "impls").as_posix()
    except ValueError:
        return p.parent.name


def impl_files(impl: str | None, ops: Sequence[str]) -> dict[str, pathlib.Path | None]:
    """The file that implements each operator the user chose: `impl` itself if it is a
    file (one operator only), <impl>/<operator>.py if it is a directory, none without `impl`
    (the controls only). An operator the directory has no file for is refused before
    anything runs: the user chose it, so it is not quietly skipped. A code path that cannot
    run an operator says so in a file of its own (ETUDE_STATE = "unsupported")."""
    if impl is None:
        return dict.fromkeys(ops)
    p = pathlib.Path(impl)
    if p.is_dir():
        missing = [op for op in ops if not (p / f"{op}.py").is_file()]
        if missing:
            raise EtudeError(
                f"{impl} has no implementation of {', '.join(missing)}: expected "
                f"{p / '<operator>.py'} for each operator chosen. If this code path cannot run "
                'one, give it a file that declares ETUDE_STATE = "unsupported".'
            )
        return {op: p / f"{op}.py" for op in ops}
    if len(ops) > 1:
        raise EtudeError(
            f"--impl {impl} is one file, for one operator. For several operators, give the "
            "directory that holds one file per operator (such as impls/nvidia/sglang)."
        )
    return {ops[0]: p}


def platform_impls(backend: str | None) -> list[pathlib.Path]:
    """The repository implementations meant to run with this backend: the portable ones and
    the backend's own (only the portable ones when no backend is known)."""
    root = repo_root() / "impls"
    platforms = [PORTABLE, *([backend] if backend else [])]
    return sorted(p for name in platforms for p in (root / name).glob("*/*.py"))


def check_platform(path: str | pathlib.Path, backend: str) -> None:
    """Refuse a repository implementation filed under another backend: its results would
    say one vendor's path while the device is another's."""
    from maestro_etude.backends import backend_names

    filed = impl_platform(path)
    if filed in (None, PORTABLE, backend):
        return
    if filed in backend_names():
        raise EtudeError(
            f"{path} is filed under impls/{filed}/, the implementations for {filed} hardware, "
            f"but the device here is {backend}'s. Run it on {filed} hardware, or file a "
            f"version for this hardware under impls/{backend}/."
        )
    raise EtudeError(
        f"{path}: impls/{filed}/ is neither impls/{PORTABLE}/ nor a backend etude knows "
        f"({', '.join(backend_names())})"
    )


@dataclass
class Impl:
    name: str
    path: pathlib.Path | None
    state: str
    note: str
    role: str = "under_test"
    model: Callable[..., torch.nn.Module] | None = None  # None only when unsupported
    setup: Callable | None = None  # the file's etude_setup(model, inputs), if it has one
    compute_format: str | None = None  # declared only where it is not the case's own format

    def build(self, init: dict[str, Any]) -> torch.nn.Module:
        return self.model(**init)

    def describe(self) -> dict[str, Any]:
        """For the record. `public` means it is in the etude repository, so anyone can rerun it."""
        rel = None
        public = False
        if self.path is not None:
            try:
                rel = str(self.path.resolve().relative_to(repo_root()))
                public = rel.startswith("impls/") or rel.startswith("operators/")
            except ValueError:
                rel = None
        d = {
            "name": self.name,
            "stack": impl_stack(self.path)
            if self.path is not None and self.role == "under_test"
            else None,
            "role": self.role,
            "state": self.state,
            "note": self.note,
            "compute_format": self.compute_format,
            "public": public,
            "repo_path": rel,
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path else None,
        }
        if self.path is not None and rel is None:
            d["path"] = str(self.path)
        return d


def load_impl(
    path: str | pathlib.Path, role: str = "under_test", *, backend: str | None = None
) -> Impl:
    """Import an implementation file and check its declarations. A failed import is the
    environment's to fix, so it becomes an EtudeError that names the module at fault. Given
    the backend it is to run with, a repository file filed under another one is refused
    before it is imported."""
    p = pathlib.Path(path).resolve()
    if not p.is_file():
        raise EtudeError(f"no implementation file at {path}")
    if backend is not None:
        check_platform(p, backend)
    tag = hashlib.sha256(str(p).encode()).hexdigest()[:8]
    try:
        mod = load_module(p, f"etude_impl_{p.stem}_{tag}")
    except ModuleNotFoundError as e:
        raise EtudeError(
            f"cannot load the implementation {path}: it needs the module {e.name or str(e)!r}, "
            "which this Python environment does not have."
        ) from None
    except (ImportError, OSError) as e:
        raise EtudeError(
            f"cannot load the implementation {path}: a module it needs is installed but did "
            f"not load ({type(e).__name__}: {e})."
        ) from None
    state = getattr(mod, "ETUDE_STATE", None)
    if state not in IMPL_STATES:
        raise EtudeError(f"{path}: ETUDE_STATE must be one of {IMPL_STATES}, got {state!r}")
    if not hasattr(mod, "Model") and state != "unsupported":
        raise EtudeError(f"{path}: no class Model")
    fmt = getattr(mod, "ETUDE_COMPUTE_FORMAT", None)
    if fmt is not None and fmt not in COMPUTE_FORMATS:
        raise EtudeError(
            f"{path}: ETUDE_COMPUTE_FORMAT must be one of {COMPUTE_FORMATS}, got {fmt!r}. It "
            "names the format this implementation's arithmetic runs in, and only a format a "
            "measured peak exists for can be a denominator."
        )
    return Impl(
        name=getattr(mod, "ETUDE_NAME", p.stem),
        path=p,
        state=state,
        note=str(getattr(mod, "ETUDE_NOTE", "")),
        role=role,
        model=getattr(mod, "Model", None),
        setup=getattr(mod, "etude_setup", None),
        compute_format=fmt,
    )


def reference_impl(op: Operator) -> Impl:
    """The positive control: the operator's own pure-PyTorch reference."""
    return Impl(
        name="reference",
        path=op.path / "reference.py",
        state="native",
        note="etude reference implementation (pure PyTorch)",
        role="reference",
        model=op.reference.Model,
        setup=getattr(op.reference, "etude_setup", None),
    )


class CachedOutput(torch.nn.Module):
    """Returns the first call's output forever, launching no kernels after it."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.cache = None

    def forward(self, **kw):
        if self.cache is None:
            self.cache = self.inner(**kw)
        return self.cache


def negative_control(op: Operator) -> Impl:
    """An implementation that ignores its inputs. The integrity checks must call it invalid;
    run it whenever the timing code changes."""
    ref = op.reference
    return Impl(
        name="cached_output",
        path=None,
        state="native",
        note="negative control: returns a cached tensor without launching kernels",
        role="negative_control",
        model=lambda **init: CachedOutput(ref.Model(**init)),
    )
