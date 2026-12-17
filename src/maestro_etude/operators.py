"""Operator definitions: operators/<id>/ loaded as an Operator with its
shape set, plus which cases each command runs and the seed of every input.

Built-in and mounted operator directories go through the same loader; a
name defined twice is an error, never a silent override.
"""

from __future__ import annotations

import fnmatch
import hashlib
import importlib.util
import json
import pathlib
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any

from maestro_etude import _toml, repo_root

if TYPE_CHECKING:
    import torch
from maestro_etude.deployments import (  # noqa: F401 - re-exported
    calls_per_step,
    case_sources,
    load_deployments,
    source_problems,
)
from maestro_etude.results import DISTRIBUTIONS  # noqa: F401 - re-exported: one list

REQUIRED_FILES = ("operator.toml", "reference.py", "inputs.py", "shapes.json")
PRECISION_CLASSES = ("bitwise", "reduction", "quantized", "index", "sampling")
# What the three-way rules of the reduction standard measure against: the reference run on
# the CPU at the tested precision; the same on the CPU but through reference.py's `Bench`,
# which rounds where a chain of kernels may hand its intermediates over in the working dtype;
# or the baseline ruler (operators/<op>/baseline.json, the error statistics of the baseline
# card's production path on the same inputs)
SAME_PRECISION = ("cpu", "bench", "baseline")
# The files a baseline ruler depends on: what generates the inputs and computes the golden
RULER_FILES = ("reference.py", "inputs.py")
RESOURCES = ("hbm", "tensor_core", "l2", "interconnect", "launch", "sfu", "fp32_alu")
COST_SHARING = ("per_call", "per_step")


def load_module(path: pathlib.Path, name: str) -> ModuleType:
    """Import a Python file as module `name`. An ImportError means something the file
    imports is missing; a file that is not a Python module is a ValueError."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path} as a Python module")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


@dataclass
class ShapeSet:
    name: str
    path: pathlib.Path
    public: bool
    cases: list[dict[str, Any]]
    sha256: str

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "public": self.public,
            "sha256": self.sha256,
            "path": str(self.path),
        }


@dataclass
class Operator:
    id: str
    path: pathlib.Path
    meta: dict[str, Any]
    shapes: ShapeSet
    _ref: ModuleType | None = field(default=None, repr=False)
    _inp: ModuleType | None = field(default=None, repr=False)

    @property
    def reference(self) -> ModuleType:
        if self._ref is None:
            self._ref = load_module(self.path / "reference.py", f"etude_ref_{self.id}")
        return self._ref

    @property
    def inputs(self) -> ModuleType:
        if self._inp is None:
            self._inp = load_module(self.path / "inputs.py", f"etude_inp_{self.id}")
        return self._inp

    def sha256(self) -> str:
        h = hashlib.sha256()
        for f in REQUIRED_FILES:
            h.update(f.encode() + b"\0" + (self.path / f).read_bytes() + b"\0")
        return h.hexdigest()

    def files_sha256(self) -> dict[str, str]:
        """The hashes of the files a baseline ruler depends on (RULER_FILES)."""
        return {f: hashlib.sha256((self.path / f).read_bytes()).hexdigest() for f in RULER_FILES}

    def make_inputs(
        self, case: dict[str, Any], dist: str, seed: int, device
    ) -> dict[str, torch.Tensor]:
        """Inputs generated on the CPU from a seeded generator, so every chip gets the same bits."""
        import torch  # here, not at the top: reading operators' metadata needs no PyTorch

        g = torch.Generator(device="cpu").manual_seed(seed)
        return self.inputs.make_inputs(case["dims"], dist=dist, generator=g, device=device)

    @property
    def io(self) -> dict[str, Any]:
        return self.meta.get("io", {})

    @property
    def mutates(self) -> tuple[str, ...]:
        """Inputs the operator writes in place."""
        return tuple(self.io.get("mutates", []))

    @property
    def weights(self) -> tuple[str, ...]:
        """Inputs etude_setup may see (everything else is zeroed during setup)."""
        return tuple(self.io.get("weights", []))

    @property
    def tokens(self) -> tuple[str, ...]:
        """Inputs whose first dimension is the token dimension: the row-independence check
        of a token_independent operator permutes these."""
        return tuple(self.io.get("tokens", []))

    @property
    def outputs(self) -> list[str]:
        return list(self.io.get("outputs", []))

    @property
    def pools(self) -> dict[str, str]:
        """Inputs that are pools of slots, each with the integer input that names the slots
        this call uses (`[io.pools]`: pool = index input). A pool's first dimension is its
        slot dimension. Only the named slots count as read or written; the others must come
        back bitwise unchanged."""
        return {str(k): str(v) for k, v in (self.io.get("pools") or {}).items()}

    @property
    def token_independent(self) -> bool:
        return bool(self.meta.get("token_independent", False))

    @property
    def deterministic(self) -> bool:
        return bool(self.meta.get("deterministic", True))

    @property
    def same_precision(self) -> str:
        """`cpu`, `bench` or `baseline` (SAME_PRECISION): `[precision] same_precision` in
        operator.toml."""
        return str((self.meta.get("precision") or {}).get("same_precision", "cpu"))

    @property
    def index_over(self) -> list[str]:
        """For `precision_class = "index"`: the input holding the values the output's
        positions rank, and optionally the per-row window's start and end
        (`[precision] index_over` in operator.toml). Empty for every other class."""
        return list((self.meta.get("precision") or {}).get("index_over", []))

    def same_reference(self) -> type:
        """The module class the CPU same-precision reference runs: reference.py's `Bench`
        for `same_precision = "bench"`, else its `Model`."""
        if self.same_precision == "bench":
            return self.reference.Bench
        return self.reference.Model

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sha256": self.sha256(),
            "files_sha256": self.files_sha256(),
            "display_name": self.meta.get("display_name"),
            "model_slot": self.meta.get("model_slot"),
            "precision_class": self.meta.get("precision_class"),
            "dominant_resource": self.meta.get("dominant_resource"),
            "dtype": self.meta.get("dtype"),
            "models": self.meta.get("models", []),
            "semantics_sources": self.meta.get("semantics", {}).get("sources", []),
        }


def operator_dirs(extra: list[pathlib.Path] | None = None) -> list[pathlib.Path]:
    return [repo_root() / "operators", *(extra or [])]


def load_shape_set(path: pathlib.Path, public: bool) -> ShapeSet:
    raw = path.read_bytes()
    doc = json.loads(raw)
    return ShapeSet(
        name=doc.get("shape_set", path.parent.name),
        path=path,
        public=public and doc.get("shape_set") == "public",
        cases=doc["cases"],
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def load_operator(
    op_id: str,
    extra_dirs: list[pathlib.Path] | None = None,
    shape_set: pathlib.Path | None = None,
) -> Operator:
    """Load operators/<op_id>. `shape_set` replaces the built-in shapes and is never public."""
    found = [d / op_id for d in operator_dirs(extra_dirs) if (d / op_id).is_dir()]
    if not found:
        raise FileNotFoundError(f"operator {op_id!r} not found in {operator_dirs(extra_dirs)}")
    if len(found) > 1:
        raise RuntimeError(
            f"operator {op_id!r} defined more than once: {found} (no silent override)"
        )
    path = found[0]
    meta = _toml.load_path(path / "operator.toml")
    builtin = path.parent == repo_root() / "operators"
    if shape_set is not None:
        shapes = load_shape_set(shape_set, public=False)
    else:
        shapes = load_shape_set(path / "shapes.json", public=builtin)
    return Operator(id=op_id, path=path, meta=meta, shapes=shapes)


def list_operators(extra_dirs: list[pathlib.Path] | None = None) -> list[Operator]:
    return [
        load_operator(p.name, extra_dirs)
        for d in operator_dirs(extra_dirs)
        if d.is_dir()
        for p in sorted(d.iterdir())
        if (p / "operator.toml").is_file()
    ]


# ---------------------------------------------------------------- cases


def numel(dims: dict[str, Any]) -> int:
    n = 1
    for v in dims.values():
        if isinstance(v, int):
            n *= max(v, 1)
    return n


def case_seed(op_id: str, case_id: str, dist: str, trial: int = 0) -> int:
    d = hashlib.sha256(f"{op_id}/{case_id}/{dist}/{trial}".encode()).digest()
    return int.from_bytes(d[:4], "little")


def select_cases(op: Operator, patterns: list[str] | None) -> list[dict[str, Any]]:
    """Cases whose id matches any glob pattern; all cases without patterns."""
    if not patterns:
        return list(op.shapes.cases)
    return [c for c in op.shapes.cases if any(fnmatch.fnmatch(c["id"], p) for p in patterns)]


def select_precision_cases(
    op: Operator, patterns: list[str] | None, *, all_cases: bool = False
) -> list[dict[str, Any]]:
    """Cases for precision checking: `--cases` / `--all-cases` if given, else the cases tagged
    `precision: true`, else the smallest and the largest case of each (model, stage) group.

    The largest case matters most: that is where kernels switch code paths and index
    arithmetic gets closest to overflowing. Cases with identical dims and init are checked once.
    """
    if patterns or all_cases:
        return select_cases(op, patterns)
    tagged = [c for c in op.shapes.cases if c.get("precision") is True]
    if tagged:
        return tagged
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in op.shapes.cases:
        groups[(str((c.get("source") or {}).get("model", "")), str(c.get("stage", "")))].append(c)
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _, grp in sorted(groups.items()):
        ordered = sorted(grp, key=lambda c: numel(c["dims"]))
        for c in (ordered[0], ordered[-1]):
            sig = json.dumps([c["dims"], c.get("init")], sort_keys=True)
            if sig not in seen:
                seen.add(sig)
                picked.append(c)
    return picked
