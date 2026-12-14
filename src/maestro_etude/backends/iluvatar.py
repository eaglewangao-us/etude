"""Iluvatar backend.

The device type is torch.cuda. ixsmi supplies the process list and the driver version.

Supported: CUDA graphs. Refused: the profiler recipe, TF32 control, float64, peer access,
telemetry and the theoretical memory bandwidth.
"""

from __future__ import annotations

from typing import Any

import torch

from maestro_etude.backends.base import CUDA_API_ENV, TorchDeviceBackend, run_tool
from maestro_etude.backends.telemetry import SampledTelemetry, no_telemetry

# Memory the listed processes do not account for, beyond this margin, is reported as an
# unlisted process.
UNLISTED_MARGIN_MIB = 512.0


def _csv_rows(text: str) -> list[list[str]]:
    return [[c.strip() for c in line.split(",")] for line in text.splitlines() if line.strip()]


def processes_on(gpus: str, apps: str, uuid: str) -> list[dict[str, Any]] | None:
    """Compute processes on the card with this UUID, from two ixsmi CSV queries:
    gpus = `--query-gpu=index,uuid,memory.used`, apps = `--query-compute-apps=gpu_uuid,pid,used_memory`
    (both --format=csv,noheader,nounits). None if the card is not in the list."""
    want = uuid.removeprefix("GPU-")
    used = None
    for row in _csv_rows(gpus):
        if len(row) >= 3 and row[1].removeprefix("GPU-") == want:
            used = float(row[2])
    if used is None:
        return None
    procs = [
        {"pid": int(r[1]), "used_mib": float(r[2])}
        for r in _csv_rows(apps)
        if len(r) >= 3 and r[0].removeprefix("GPU-") == want
    ]
    unlisted = used - sum(p["used_mib"] for p in procs)
    if unlisted > UNLISTED_MARGIN_MIB:
        procs.append(
            {
                "pid": -1,
                "name": "memory held by processes ixsmi does not list",
                "used_mib": unlisted,
            }
        )
    return procs


class IluvatarBackend(TorchDeviceBackend):
    name = "iluvatar"
    torch_device_type = "cuda"
    vendor = "Iluvatar"
    env_prefixes = (*CUDA_API_ENV, "IXCCL_", "IXBLASLT_")
    visible_devices_env = "CUDA_VISIBLE_DEVICES"
    graph_class = "CUDAGraph"

    def _smi(self, *args: str) -> str | None:
        return run_tool(["ixsmi", *args], timeout=20)

    def _uuid(self, dev: torch.device) -> str:
        return str(getattr(self._props(dev), "uuid", "") or "")

    def telemetry(self, dev: torch.device) -> SampledTelemetry:
        return no_telemetry("iluvatar: ixsmi has no power query; telemetry not wired")

    def compute_processes(self, dev: torch.device) -> list[dict[str, Any]] | None:
        """Matched by UUID."""
        gpus = self._smi("--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits")
        apps = self._smi(
            "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"
        )
        if gpus is None or apps is None:
            return None
        return processes_on(gpus, apps, self._uuid(dev))

    def info(self, dev: torch.device) -> dict[str, Any]:
        out = super().info(dev)  # with the uuid compute_processes matches cards by
        head = self._smi() or ""
        if "Driver Version:" in head:
            out["driver_version"] = head.split("Driver Version:")[1].split()[0]
        return out
