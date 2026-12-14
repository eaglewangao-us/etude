"""MetaX backend.

The device type is torch.cuda. mx-smi supplies telemetry, the process list and the driver
versions; torch reports the memory bus width and clock the theoretical bandwidth comes from
(base.memory_attrs). Cards are matched to mx-smi's index by UUID, never by torch's index.

Supported: CUDA graphs and the CUDA profiler activity. Refused: TF32 control and peer access.
"""

from __future__ import annotations

import re
import shutil
from typing import Any

import torch

from maestro_etude.backends.base import CUDA_API_ENV, TorchDeviceBackend, run_tool
from maestro_etude.backends.telemetry import SampledTelemetry


def parse_processes(text: str, gpu_id: int | None = None) -> list[dict[str, Any]]:
    """Parse `mx-smi --show-process`. Example row:
    |  0                  3921742         python                       22             |
    """
    procs: list[dict[str, Any]] = []
    for line in text.splitlines():
        if "no process found" in line.lower():
            return []
        m = re.match(r"^\|\s*(\d+)\s+(\d+)\s+([^|\s]+)\s+(\d+)\s*\|$", line.strip())
        if not m:
            continue
        gid, pid, name, mem = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
        if gpu_id is None or gid == gpu_id:
            procs.append({"pid": pid, "name": name, "used_mib": mem, "gpu_id": gid})
    return procs


def physical_index(listing: str, uuid: str) -> int | None:
    """mx-smi's index of the card with this UUID, from `mx-smi -L`. Example row:
    GPU#3    MXC500      0000:11:00.0   Available (UUID: GPU-3f3f3f3f-a1a1-b2b2-c3c3-d4d4d4d4d4d4)
    """
    want = uuid.removeprefix("GPU-").lower()
    for m in re.finditer(r"GPU#(\d+)\s.*?UUID:\s*GPU-([0-9A-Fa-f-]+)", listing):
        if m.group(2).lower() == want:
            return int(m.group(1))
    return None


def parse_sample(
    clk_txt: str, pwr_txt: str, tmp_txt: str
) -> tuple[float | None, float | None, float | None, float | None]:
    """(xcore_mhz, power_w, power_limit_w, hotspot_c) from three mx-smi outputs."""
    m_clk = re.search(r"XCORE\s*:\s*([0-9.]+)\s*MHz", clk_txt)
    m_pwr = re.search(r"Total\s*:\s*([0-9.]+)\s*W", pwr_txt)
    m_lim = re.search(r"Limit\s*:\s*([0-9.]+)\s*W", pwr_txt)
    m_tmp = re.search(r"hotspot[^:]*:\s*([0-9.]+)\s*C", tmp_txt)
    return (
        float(m_clk.group(1)) if m_clk else None,
        float(m_pwr.group(1)) if m_pwr else None,
        float(m_lim.group(1)) if m_lim else None,
        float(m_tmp.group(1)) if m_tmp else None,
    )


class MxSmiTelemetry(SampledTelemetry):
    """XCORE clock, board power and hotspot temperature from mx-smi."""

    source = "mx-smi"

    def __init__(self, index: int | None, period: float = 0.5) -> None:
        reason = None
        if not shutil.which("mx-smi"):
            reason = "mx-smi not found"
        elif index is None:
            reason = "mx-smi does not list this device's UUID"
        super().__init__(period, reason)
        self.index = str(index)

    def _show(self, what: str) -> str:
        return run_tool(["mx-smi", what, "-i", self.index], timeout=5, require_success=False) or ""

    def sample(self) -> tuple[float, float, float] | None:
        clk, pw, lim, tmp = parse_sample(
            self._show("--show-clock"),
            self._show("--show-board-power"),
            self._show("--show-temperature"),
        )
        if lim is not None:
            self.power_limit_w = lim
        if clk is None or pw is None or tmp is None:
            return None
        return clk, pw, tmp


class MetaXBackend(TorchDeviceBackend):
    name = "metax"
    torch_device_type = "cuda"
    vendor = "MetaX"
    env_prefixes = (*CUDA_API_ENV, "MACA_", "MCCL_", "MCBLAS_")
    visible_devices_env = "CUDA_VISIBLE_DEVICES"
    graph_class = "CUDAGraph"

    def _smi(self, *args: str) -> str | None:
        return run_tool(["mx-smi", *args], timeout=10)

    def profiler_activity(self) -> Any:
        return torch.profiler.ProfilerActivity.CUDA

    def _card(self, dev: torch.device) -> int | None:
        """mx-smi's index of this device, matched by UUID."""
        uuid = str(getattr(self._props(dev), "uuid", "") or "")
        listing = self._smi("-L")
        return physical_index(listing, uuid) if listing and uuid else None

    def telemetry(self, dev: torch.device) -> SampledTelemetry:
        return MxSmiTelemetry(self._card(dev))

    def compute_processes(self, dev: torch.device) -> list[dict[str, Any]] | None:
        card = self._card(dev)
        txt = self._smi("--show-process") if card is not None else None
        return None if txt is None else parse_processes(txt, gpu_id=card)

    def all_device_processes(self) -> dict[str, list[dict[str, Any]] | None] | None:
        """Every card on the node, as mx-smi numbers them (as NVIDIA's does)."""
        listing, txt = self._smi("-L"), self._smi("--show-process")
        if listing is None or txt is None:
            return None
        procs = parse_processes(txt)
        cards = sorted({int(i) for i in re.findall(r"GPU#(\d+)", listing)})
        return {f"gpu:{i}": [p for p in procs if p["gpu_id"] == i] for i in cards}

    def info(self, dev: torch.device) -> dict[str, Any]:
        out = super().info(dev)
        ver = self._smi("--show-version")
        if ver:
            m_kmd = re.search(r"KMD\s*:\s*([^\s]+)", ver)
            m_maca = re.search(r"MACA\s*:\s*([^\s]+)", ver)
            if m_kmd:
                out["driver_version"] = m_kmd.group(1)
            if m_maca:
                out["maca_version"] = m_maca.group(1)
        return out
