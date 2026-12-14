"""A CPU stand-in for a device backend, so the measurement layers run end to end in tests.

Timing numbers from it mean nothing. Everything else is real: the session, the records,
the precision comparison, the integrity checks and the negative control. Graph replay is
emulated the way a device graph behaves: replay re-runs the captured body and writes its
outputs into the tensors the capture returned (static output buffers), so a captured
constant stays constant and the integrity checks see what they would on a device.
"""

from __future__ import annotations

import os
import time
from typing import Any

import torch

from maestro_etude.backends.telemetry import SampledTelemetry, no_telemetry
from maestro_etude.tensors import flatten


class EagerGraph:
    def __init__(self, body, ret) -> None:
        self.body, self.ret = body, ret

    def replay(self) -> None:
        for static, new in zip(flatten(self.ret), flatten(self.body())):
            if static is not new:
                static.copy_(new)


class HostEvent:
    def record(self) -> None:
        self.t = time.perf_counter()

    def elapsed_time(self, end: Any) -> float:
        return (end.t - self.t) * 1e3


class CpuBackend:
    name = "cpu_fake"
    torch_device_type = "cpu"
    vendor: str | None = "FakeCPU"
    env_prefixes: tuple[str, ...] = ()
    oom_errors = (torch.OutOfMemoryError,)

    def __init__(self, *, usable: bool = True, list_processes: bool = True) -> None:
        self.usable, self.list_processes = usable, list_processes
        self.holds_context = False  # like a device: this process is listed once it holds one

    def available(self) -> bool:
        return self.usable

    def device_count(self) -> int:
        return 2

    def device(self, index: int) -> torch.device:
        return torch.device("cpu")

    def set_device(self, dev: torch.device) -> None:
        self.holds_context = True

    def synchronize(self, dev: torch.device) -> None:
        pass

    def event(self) -> HostEvent:
        return HostEvent()

    def empty_cache(self) -> None:
        pass

    def supports_graph(self, dev: torch.device) -> bool:
        return True

    def capture_graph(self, fn, dev: torch.device):
        ret = fn()
        return EagerGraph(fn, ret), ret

    def profiler_activity(self) -> Any | None:
        return None

    def l2_bytes(self, dev: torch.device) -> int:
        return 256 << 10

    def compute_units(self, dev: torch.device) -> int:
        return 4

    def info(self, dev: torch.device) -> dict[str, Any]:
        return {
            "vendor": self.vendor,
            "name": "FakeCPU X1",
            "model": "X1",
            "index": 0,
            "torch_device_type": "cpu",
            "compute_units": 4,
            "l2_bytes": self.l2_bytes(dev),
        }

    def telemetry(self, dev: torch.device) -> SampledTelemetry:
        return no_telemetry("cpu fake")

    def compute_processes(self, dev: torch.device) -> list[dict[str, Any]] | None:
        if not self.list_processes:
            return None
        return [{"pid": os.getpid(), "used_mib": 1}] if self.holds_context else []

    def all_device_processes(self) -> dict[str, list[dict[str, Any]] | None] | None:
        return {"gpu:0": self.compute_processes(torch.device("cpu"))}

    def can_access_peer(self, a: torch.device, b: torch.device) -> bool:
        return False

    def fp32_matmul(self, tf32: bool):
        raise NotImplementedError("cpu fake has no verified TF32 / fp32 matmul switch")

    def bandwidth_kernels(self, dev: torch.device, generic: bool = False) -> None:
        return None

    def fp32_kernels(self, dev: torch.device) -> None:
        return None

    def int8_gemm_kernels(self, dev: torch.device) -> None:
        return None

    def unverified_peaks(self) -> dict[str, str]:
        return {}

    def pdl_noop(self, dev: torch.device) -> None:
        return None


IMPL_SOURCE = '''"""rms_norm under test, pure torch (for the CPU end-to-end tests)."""
import torch
import torch.nn as nn

ETUDE_NAME = "test/rmsnorm"
ETUDE_STATE = "native"
ETUDE_NOTE = "test implementation"


class Model(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x, weight):
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv * weight.float()).to(x.dtype)
'''
