"""Provenance carried by every record."""

from __future__ import annotations

import datetime as _dt
import functools
import getpass
import hashlib
import importlib.metadata
import os
import pathlib
import platform
import socket
import sys
import uuid
import warnings
from collections.abc import Iterable
from typing import Any

import torch

import maestro_etude
from maestro_etude import __version__
from maestro_etude.backends.base import Backend

SCHEMA_VERSION = "etude.result.v0"

# Environment variables of the frameworks that can alter kernel selection, precision or
# runtime behaviour on any vendor. Each backend adds its own (Backend.env_prefixes).
ENV_PREFIXES = ("TORCH_", "TRITON_", "VLLM_", "SGLANG_", "ETUDE_")


@functools.cache
def harness_sha256() -> str:
    """Hash of etude's own code: every .py and .css in the package, by relative path."""
    pkg = pathlib.Path(maestro_etude.__file__).parent
    h = hashlib.sha256()
    for p in sorted(p for p in pkg.rglob("*") if p.is_file() and p.suffix in (".py", ".css")):
        h.update(str(p.relative_to(pkg)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def loaded_packages() -> dict[str, str]:
    """Versions of the third-party packages this process has imported, by top-level module.

    Observed, not declared: whatever an implementation pulled in, directly or through its
    dependencies, is listed with the version actually loaded. The version is the module's
    own __version__, else that of the installed distribution of the same name; modules with
    neither (local files, etude's own operator and implementation modules) are left out.
    Each lookup is by name: mapping every installed distribution to its modules instead
    takes seconds in images with hundreds of packages.
    """
    out: dict[str, str] = {}
    for name in sorted({m.partition(".")[0] for m in list(sys.modules)}):
        if name.startswith(("_", "etude_")) or name in sys.stdlib_module_names:
            continue
        if name in ("maestro_etude", "torch"):  # recorded as etude_version / software.torch
            continue
        with warnings.catch_warnings():  # some packages deprecate their __version__
            warnings.simplefilter("ignore")
            v = getattr(sys.modules.get(name), "__version__", None)
        version = v if isinstance(v, str) else _distribution_version(name)
        if version is not None:
            out[name] = version
    return out


def _distribution_version(name: str) -> str | None:
    for dist in dict.fromkeys((name, name.replace("_", "-"))):
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def relevant_env(vendor_prefixes: Iterable[str] = ()) -> dict[str, str]:
    """Snapshot of runtime env vars that affect kernel dispatch or numerics (redacting
    secrets): the frameworks' and this vendor's."""
    prefixes = (*ENV_PREFIXES, *vendor_prefixes)
    out: dict[str, str] = {}
    for k, v in sorted(os.environ.items()):
        if not k.startswith(prefixes):
            continue
        if any(s in k.upper() for s in ("TOKEN", "SECRET", "KEY", "PASS", "AUTH")):
            continue
        out[k] = v
    return out


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def new_run_id() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    )


def _loadavg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def host_info() -> dict[str, Any]:
    """Internal details. `report --public` strips this block."""
    return {
        "hostname": socket.gethostname(),
        "user": getpass.getuser(),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "cpu_count": os.cpu_count(),
        "loadavg": _loadavg(),
    }


def in_container() -> bool:
    """Whether this process runs in a container, as far as Docker's and Podman's marker
    files tell. Inside one, only whoever started it knows the image."""
    return any(pathlib.Path(p).exists() for p in ("/.dockerenv", "/run/.containerenv"))


def software_info(vendor_env_prefixes: Iterable[str] = ()) -> dict[str, Any]:
    """The software side of a record. The container image is the one fact a process cannot
    observe about itself, so whoever starts the container passes it in ETUDE_CONTAINER_IMAGE;
    without it a containerized result cannot be published (report.public.gate)."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(terse=True),
        "in_container": in_container(),
        "container_image": os.environ.get("ETUDE_CONTAINER_IMAGE"),
        "packages": loaded_packages(),
        "env": relevant_env(vendor_env_prefixes),
    }


def base_record(
    kind: str,
    run_id: str,
    backend_name: str,
    device_info: dict[str, Any],
    software: dict[str, Any],
    exclusivity: dict[str, Any],
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "run_id": run_id,
        "created_at": now_utc(),
        "etude_version": __version__,
        "harness_sha256": harness_sha256(),
        "backend": backend_name,
        "device": device_info,
        "software": software,
        "host": host_info(),
        "exclusivity": exclusivity,
        "telemetry": telemetry,
        "clocks_locked": False,
    }


class Exclusivity:
    """Evidence that nothing else ran on the target devices (plus optional node-wide check).

    The process list must show this very process after measurement (it holds a context on
    every device it used). If it cannot, the list is blind (e.g. a container without
    --pid=host) and an empty list proves nothing, so evidence is marked missing.
    """

    def __init__(self, backend: Backend, devices: list[torch.device]) -> None:
        self.backend, self.devices = backend, devices
        self.before = {str(d): backend.compute_processes(d) for d in devices}
        self.node_before = backend.all_device_processes()
        self.before_at = now_utc()
        self.load_before = _loadavg()

    def finish(self) -> dict[str, Any]:
        after = {str(d): self.backend.compute_processes(d) for d in self.devices}
        node_after = self.backend.all_device_processes()
        me = os.getpid()
        others: dict[str, Any] = {}
        evidence, reasons = True, []
        for d in after:
            b, a = self.before.get(d), after[d]
            if a is None or b is None:
                evidence = False
                reasons.append(f"{d}: process list unavailable")
                continue
            if any(p["pid"] == me for p in b):
                evidence = False
                reasons.append(
                    f"{d}: this process already held the device at the first reading, "
                    "so that reading was not taken before measurement"
                )
            if not any(p["pid"] == me for p in a):
                evidence = False
                reasons.append(
                    f"{d}: process list does not show this process, so it cannot show others"
                )
            others[d] = {
                "before": [p for p in b if p["pid"] != me],
                "after": [p for p in a if p["pid"] != me],
            }
        node_others = any(
            p["pid"] != me
            for snap in (self.node_before or {}, node_after or {})
            for plist in snap.values()
            for p in plist or ()
        )
        return {
            "evidence": evidence,
            "reasons": reasons,
            "checked_at": [self.before_at, now_utc()],
            "devices": others,
            "other_processes_seen": any(v["before"] or v["after"] for v in others.values()),
            "node_other_processes_seen": node_others,
            "host_loadavg": [self.load_before, _loadavg()],
            "method": f"{self.backend.name} compute-process list read before and after measurement; must list this process",
        }
