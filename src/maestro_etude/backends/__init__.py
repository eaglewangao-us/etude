"""Device backends. The rest of etude talks to hardware only through a Backend.

A backend is one file: `backends/<name>.py` defining the Backend class whose `name` is
<name>. Adding a vendor adds that file and edits nothing else: it is found here, gets its
own `impls/<name>/`, and its class declares the environment variables records keep. Only
backends verified on real hardware are added; each module's docstring says on
what.

Which one applies is a fact about the machine, not a choice: `detect_backend` asks every
backend whether it recognizes the visible devices, and refuses unless exactly one does.
Recognition reads device names only (each backend requires every visible device to carry
its vendor's name), so it opens no device context before the exclusivity evidence is read.

Importing this package does not import torch: `etude report` runs without it.
"""

from __future__ import annotations

import importlib
import pkgutil
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

from maestro_etude import EtudeError

if TYPE_CHECKING:
    from maestro_etude.backends.base import Backend

# Modules here that hold shared code, not a backend.
_SHARED = frozenset({"base", "telemetry"})


def backend_names() -> tuple[str, ...]:
    """Every backend, by module name, without importing any of them (no torch)."""
    mods = pkgutil.iter_modules(__path__)
    return tuple(
        sorted(
            m.name
            for m in mods
            if not m.ispkg and not m.name.startswith("_") and m.name not in _SHARED
        )
    )


def get_backend(name: str) -> Backend:
    """A backend by name. Measurement commands use `detect_backend` instead."""
    names = backend_names()
    if name not in names:
        raise ValueError(f"no verified backend {name!r} (available: {', '.join(names)})")
    mod = importlib.import_module(f"{__name__}.{name}")
    found = [
        c
        for c in vars(mod).values()
        if isinstance(c, type) and c.__module__ == mod.__name__ and getattr(c, "name", None) == name
    ]
    if len(found) != 1:
        raise ValueError(
            f"backends/{name}.py defines no backend class named {name!r}"
            if not found
            else f"backends/{name}.py defines {len(found)} backend classes named {name!r}"
        )
    return found[0]()


def detect_backend(candidates: Sequence[Backend] | None = None) -> Backend:
    """The one backend that recognizes this machine's devices; EtudeError otherwise, naming
    the devices PyTorch sees and anything its runtime reported while initializing (a vendor
    runtime that does not match the driver says so there)."""
    import torch

    from maestro_etude.backends.base import visible_devices

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if candidates is None:
            candidates = [get_backend(n) for n in backend_names()]
        found = [b for b in candidates if b.available()]
        if len(found) == 1:
            return found[0]
        seen = visible_devices(sorted({b.torch_device_type for b in candidates}))
    notes = sorted({str(w.message).strip() for w in caught})
    devices = ", ".join(seen) if seen else "no device"
    if found:
        raise EtudeError(
            f"more than one backend recognizes the devices here "
            f"({', '.join(b.name for b in found)}); PyTorch sees: {devices}."
        )
    known = "; ".join(f"{b.name}: device names starting with {b.vendor!r}" for b in candidates)
    msg = f"no verified backend recognizes the devices here. PyTorch {torch.__version__} sees: {devices}."
    if notes:
        msg += f" While initializing, its runtime reported: {' | '.join(notes)}"
    msg += f" etude measures only on hardware it has a verified backend for ({known})."
    raise EtudeError(msg)


__all__ = ["backend_names", "detect_backend", "get_backend"]
