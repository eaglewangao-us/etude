"""Device backend interface.

Everything outside `backends/` talks to hardware only through a Backend: measurement code
never calls torch.cuda (or torch.npu, torch.mlu, ...) directly; a unit test enforces it.

`name` is the vendor ("nvidia"); `torch_device_type` is the PyTorch device type ("cuda").
They differ on purpose: some vendors reuse torch.cuda without sharing NVIDIA's NVML,
driver attributes or PTX cache hints.

TorchDeviceBackend implements the runtime part over any torch.<device> module that mirrors
torch.cuda (events, streams, synchronize, graphs). Every capability not verified on real
hardware answers "not supported", never a guess.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from typing import Any, Protocol

import torch

from maestro_etude.backends.telemetry import SampledTelemetry, no_telemetry


class GraphUnsupported(RuntimeError):
    """The backend does not support graph capture (a capability fact, not a failure)."""


class ProfilerUnavailable(RuntimeError):
    """The backend has no verified kernel profiler."""


class TimingEvent(Protocol):
    def record(self) -> None: ...
    def elapsed_time(self, end: TimingEvent) -> float: ...  # milliseconds


class Graph(Protocol):
    def replay(self) -> None: ...


class Backend(Protocol):
    name: str
    torch_device_type: str
    vendor: str
    oom_errors: tuple[type[BaseException], ...]
    env_prefixes: tuple[str, ...]  # this vendor's environment variables records keep

    # -- device and runtime
    def available(self) -> bool: ...
    def device_count(self) -> int: ...
    def device(self, index: int) -> torch.device: ...
    def set_device(self, dev: torch.device) -> None: ...
    def synchronize(self, dev: torch.device) -> None: ...
    def event(self) -> TimingEvent: ...
    def empty_cache(self) -> None: ...

    # -- timing capabilities
    def supports_graph(self, dev: torch.device) -> bool: ...
    def capture_graph(self, fn: Callable[[], Any], dev: torch.device) -> tuple[Graph, Any]:
        """Capture fn() into a graph; returns (graph, fn's return value, which every replay
        overwrites). Raises GraphUnsupported, or the capture error: never falls back to eager."""
        ...

    def profiler_activity(self) -> Any | None: ...

    # -- device facts
    def l2_bytes(self, dev: torch.device) -> int | None: ...
    def compute_units(self, dev: torch.device) -> int | None: ...
    def info(self, dev: torch.device) -> dict[str, Any]: ...
    def telemetry(self, dev: torch.device) -> SampledTelemetry: ...
    def compute_processes(self, dev: torch.device) -> list[dict[str, Any]] | None: ...
    def all_device_processes(self) -> dict[str, list[dict[str, Any]] | None] | None: ...
    def can_access_peer(self, a: torch.device, b: torch.device) -> bool: ...

    # -- spec layer
    def fp32_matmul(self, tf32: bool) -> AbstractContextManager[None]: ...
    def bandwidth_kernels(self, dev: torch.device, generic: bool = False) -> Any | None: ...
    def fp32_kernels(self, dev: torch.device) -> Any | None: ...
    def int8_gemm_kernels(self, dev: torch.device) -> Any | None: ...
    def unverified_peaks(self) -> dict[str, str]: ...

    # -- perf layer
    def pdl_noop(self, dev: torch.device) -> Callable[[], Any] | None: ...


def _oom_errors() -> tuple[type[BaseException], ...]:
    """torch's out-of-memory error, or nothing: a bare RuntimeError is not one."""
    for mod in (torch, getattr(torch, "cuda", None)):
        e = getattr(mod, "OutOfMemoryError", None)
        if isinstance(e, type):
            return (e,)
    return ()


# Variables of the CUDA API, which a vendor that reimplements it (libcudart, libcublas,
# libnccl under the same names) may honour as well.
CUDA_API_ENV = ("CUDA_LAUNCH_BLOCKING", "CUBLAS_", "NCCL_")


def memory_attrs(props: Any) -> dict[str, Any]:
    """Memory bus width and clock as the device reports them through torch, and the
    theoretical bandwidth they give: the physical bound of the integrity checks
    needs a figure no kernel can beat, which a measured peak is not. Empty when the torch
    build does not report them."""
    bus = int(getattr(props, "memory_bus_width", 0) or 0)
    clock_khz = int(getattr(props, "memory_clock_rate", 0) or 0)
    if not bus or not clock_khz:
        return {}
    return {
        "memory_bus_width_bits": bus,
        "memory_clock_mhz": clock_khz / 1000.0,
        "memory_attr_source": "torch device properties",
        # DDR: two transfers per clock
        "memory_bandwidth_computed_Bps": clock_khz * 1e3 * bus / 8 * 2,
    }


def visible_devices(device_types: Iterable[str]) -> list[str]:
    """Names of the devices PyTorch sees, per device type, such as cuda:0 NVIDIA H20-3e."""
    out: list[str] = []
    for t in device_types:
        mod = getattr(torch, t, None)
        if not all(hasattr(mod, f) for f in ("is_available", "device_count", "get_device_name")):
            continue
        if not mod.is_available():
            continue
        out += [f"{t}:{i} {mod.get_device_name(i)}" for i in range(mod.device_count())]
    return out


def run_tool(args: list[str], timeout: float, *, require_success: bool = True) -> str | None:
    """stdout of a vendor command-line tool, or None if it is missing, fails or times out."""
    if not shutil.which(args[0]):
        return None
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except Exception:  # noqa: BLE001 - a broken tool means "no answer", never a crash
        return None
    return r.stdout if (r.returncode == 0 or not require_success) else None


class TorchDeviceBackend:
    """Shared implementation over torch.<torch_device_type> (cuda, npu, mlu, musa, ...).

    `available()` requires every visible device's name to start with `vendor`
    ("NVIDIA H20-3e" for nvidia).
    """

    name: str = ""
    torch_device_type: str = ""
    vendor: str = ""
    env_prefixes: tuple[str, ...] = ()
    visible_devices_env: str | None = None  # the variable that renumbers this vendor's devices
    graph_class: str | None = None  # e.g. "CUDAGraph"; None until verified on hardware
    cache_modifier: str = ""  # load hint of the Triton bandwidth kernels; "" = none
    oom_errors = _oom_errors()

    def __init__(self) -> None:
        # None when this torch has no such device module (its extension is not installed):
        # detection asks every backend on every machine, so that must read "not here"
        self.mod: Any = getattr(torch, self.torch_device_type, None)

    # -- device and runtime
    def available(self) -> bool:
        if self.mod is None or not self.mod.is_available():
            return False
        return all(
            str(self.mod.get_device_name(i)).startswith(self.vendor)
            for i in range(self.mod.device_count())
        )

    def device_count(self) -> int:
        return int(self.mod.device_count()) if self.available() else 0

    def device(self, index: int) -> torch.device:
        return torch.device(self.torch_device_type, index)

    def set_device(self, dev: torch.device) -> None:
        self.mod.set_device(dev)

    def synchronize(self, dev: torch.device) -> None:
        self.mod.synchronize(dev)

    def event(self) -> TimingEvent:
        return self.mod.Event(enable_timing=True)

    def empty_cache(self) -> None:
        self.mod.empty_cache()

    # -- graph capture
    def supports_graph(self, dev: torch.device) -> bool:
        return bool(
            self.graph_class and hasattr(self.mod, self.graph_class) and hasattr(self.mod, "graph")
        )

    def capture_graph(self, fn: Callable[[], Any], dev: torch.device) -> tuple[Graph, Any]:
        if not self.supports_graph(dev):
            raise GraphUnsupported(f"backend {self.name} does not support graph capture")
        self._warm_on_side_stream(fn, dev)
        graph = getattr(self.mod, self.graph_class)()  # type: ignore[arg-type]
        with self.mod.graph(graph):
            ret = fn()
        self.mod.synchronize(dev)
        return graph, ret

    def _warm_on_side_stream(self, fn: Callable[[], Any], dev: torch.device, n: int = 3) -> None:
        """Run fn on a side stream first: keeps first-call allocations out of the capture."""
        main = self.mod.current_stream(dev)
        side = self.mod.Stream(device=dev)
        side.wait_stream(main)
        with self.mod.stream(side):
            for _ in range(n):
                fn()
        main.wait_stream(side)
        self.mod.synchronize(dev)

    # -- kernel profiler
    def profiler_activity(self) -> Any | None:
        """The torch.profiler activity recording this device's kernels, or None until verified."""
        return None

    # -- device facts
    def _props(self, dev: torch.device):
        return self.mod.get_device_properties(dev)

    def l2_bytes(self, dev: torch.device) -> int | None:
        return int(getattr(self._props(dev), "L2_cache_size", 0) or 0) or None

    def compute_units(self, dev: torch.device) -> int | None:
        return int(getattr(self._props(dev), "multi_processor_count", 0) or 0) or None

    def info(self, dev: torch.device) -> dict[str, Any]:
        p = self._props(dev)
        name = str(getattr(p, "name", self.name))
        out: dict[str, Any] = {
            "vendor": self.vendor,
            "name": name,
            "model": name.split()[-1],
            "index": dev.index or 0,
            "uuid": str(getattr(p, "uuid", "") or "") or None,  # which card, whatever its index
            "torch_device_type": self.torch_device_type,
            "compute_units": self.compute_units(dev),
            "memory_bytes": int(getattr(p, "total_memory", 0) or 0) or None,
            "l2_bytes": self.l2_bytes(dev),
            **memory_attrs(p),
        }
        if self.visible_devices_env:
            out["visible_devices_env"] = os.environ.get(self.visible_devices_env)
        return out

    def telemetry(self, dev: torch.device) -> SampledTelemetry:
        return no_telemetry("backend has no telemetry source")

    def compute_processes(self, dev: torch.device) -> list[dict[str, Any]] | None:
        return None

    def all_device_processes(self) -> dict[str, list[dict[str, Any]] | None] | None:
        n = self.device_count()
        if n <= 0:
            return None
        out = {str(self.device(i)): self.compute_processes(self.device(i)) for i in range(n)}
        return None if all(v is None for v in out.values()) else out

    def can_access_peer(self, a: torch.device, b: torch.device) -> bool:
        return False

    # -- spec layer
    def fp32_matmul(self, tf32: bool) -> AbstractContextManager[None]:
        """Select TF32 or IEEE fp32 matmul. Without a verified switch neither can be promised:
        a plain fp32 matmul may run on TF32 tensor cores, so the base backend refuses both."""
        raise NotImplementedError(f"backend {self.name} has no verified TF32 / fp32 matmul switch")

    def pdl_noop(self, dev: torch.device) -> Callable[[], Any] | None:
        """The smallest kernel launched with programmatic dependent launch, for the PDL
        launch floor (perf.Bench); None where kernels cannot be launched that way."""
        return None

    def int8_gemm_kernels(self, dev: torch.device) -> Any | None:
        """The dedicated int8 matmul of the spec layer, or None if unavailable: the generic
        Triton one, with no vendor-specific setting. Where `unverified_peaks()` names
        gemm_int8, this kernel is what measures it, and without it the item is not reported."""
        try:
            from maestro_etude.kernels.triton_gemm_int8 import TritonInt8Gemm
        except Exception:  # noqa: BLE001 - Triton missing or broken on this platform
            return None
        return TritonInt8Gemm()

    def unverified_peaks(self) -> dict[str, str]:
        """Spec items whose torch call does not reach this card's peak, and why.

        Empty by default: the matmul the spec layer calls reaches the vendor library's tuned
        kernel for most formats, so what it measures is the card. A backend adds an item here
        once a measurement on real hardware shows that call does not reach the card's peak for
        that format. Such an item is then measured with the spec layer's own kernel for it
        (`int8_gemm_kernels`), and if that kernel is unavailable the item is recorded as not
        measured, with this reason, rather than reported as the peak and divided by: no
        approximate measurement stands in for a capability that was not verified.
        """
        return {}

    def bandwidth_kernels(self, dev: torch.device, generic: bool = False) -> Any | None:
        """Dedicated bandwidth kernels (`etude spec --extended`), or None if unavailable:
        the generic Triton ones, with this vendor's cache hint unless `generic`."""
        try:
            from maestro_etude.kernels.triton_bandwidth import TritonBandwidth
        except Exception:  # noqa: BLE001 - Triton missing or broken on this platform
            return None
        cu = self.compute_units(dev)
        if not cu:
            return None
        return TritonBandwidth(
            compute_units=cu,
            cache_modifier="" if generic else self.cache_modifier,
            label="triton-generic" if generic else f"triton-{self.name}",
        )

    def fp32_kernels(self, dev: torch.device) -> Any | None:
        """The FP32 FMA-chain kernel (`etude spec --extended`, fp32_fma), or None where Triton
        or the compute-unit count is unavailable."""
        try:
            from maestro_etude.kernels.triton_fp32 import TritonFp32
        except Exception:  # noqa: BLE001 - Triton missing or broken on this platform
            return None
        cu = self.compute_units(dev)
        return TritonFp32(compute_units=cu) if cu else None
