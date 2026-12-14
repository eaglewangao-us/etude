"""NVIDIA backend (verified on H20-3e): NVML telemetry and process lists, driver attributes
via libcuda, CUDA graphs, the CUPTI profiler activity, TF32 control, and the PTX '.cg'
cache hint for the Triton bandwidth kernels."""

from __future__ import annotations

import contextlib
import ctypes
import platform
from collections.abc import Callable
from typing import Any

import torch

from maestro_etude.backends.base import CUDA_API_ENV, TorchDeviceBackend, run_tool
from maestro_etude.backends.telemetry import SampledTelemetry

# CUdevice_attribute values from cuda.h
_CU_ATTR_MEMORY_CLOCK_RATE = 36  # kHz
_CU_ATTR_GLOBAL_MEMORY_BUS_WIDTH = 37  # bits


def _nvml():
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        return pynvml
    except Exception:  # noqa: BLE001 - NVML is optional
        return None


def _driver_attr(index: int, attr: int) -> int | None:
    """Read a CUdevice attribute straight from the driver (older torch does not report bus width)."""
    try:
        lib = ctypes.CDLL("libcuda.so.1" if platform.system() == "Linux" else "nvcuda.dll")
        if lib.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), index) != 0:
            return None
        val = ctypes.c_int()
        if lib.cuDeviceGetAttribute(ctypes.byref(val), attr, dev) != 0:
            return None
        return int(val.value)
    except OSError:
        return None


def _text(s: str | bytes) -> str:
    return s.decode() if isinstance(s, bytes) else s


class NvmlTelemetry(SampledTelemetry):
    """SM clock, board power and GPU temperature from NVML."""

    source = "nvml"

    def __init__(self, nvml, handle, period: float = 0.05) -> None:
        ok = nvml is not None and handle is not None
        super().__init__(
            period, None if ok else "pynvml not installed or device handle unavailable"
        )
        self.nvml, self.h = nvml, handle
        if ok:
            try:
                self.boost_mhz = float(nvml.nvmlDeviceGetMaxClockInfo(handle, nvml.NVML_CLOCK_SM))
                self.power_limit_w = nvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0
            except Exception:  # noqa: BLE001
                pass

    def sample(self) -> tuple[float, float, float]:
        n = self.nvml
        return (
            float(n.nvmlDeviceGetClockInfo(self.h, n.NVML_CLOCK_SM)),
            n.nvmlDeviceGetPowerUsage(self.h) / 1000.0,
            float(n.nvmlDeviceGetTemperature(self.h, n.NVML_TEMPERATURE_GPU)),
        )


class NvidiaBackend(TorchDeviceBackend):
    name = "nvidia"
    torch_device_type = "cuda"
    vendor = "NVIDIA"
    env_prefixes = (*CUDA_API_ENV, "NVIDIA_TF32_OVERRIDE")
    visible_devices_env = "CUDA_VISIBLE_DEVICES"
    graph_class = "CUDAGraph"  # verified on H200 / H20-3e
    cache_modifier = ".cg"  # cache in L2 only, skip L1: an NVIDIA PTX cache operator

    def __init__(self) -> None:
        super().__init__()
        self._nvml = _nvml()

    def available(self) -> bool:
        """torch.cuda alone does not mean NVIDIA: HIP builds (Hygon) reuse it too, and the
        device names of a HIP build need not say otherwise."""
        if torch.version.hip is not None or torch.version.cuda is None:
            return False
        return super().available()

    def can_access_peer(self, a: torch.device, b: torch.device) -> bool:
        return bool(torch.cuda.can_device_access_peer(a.index, b.index))

    @contextlib.contextmanager
    def fp32_matmul(self, tf32: bool):
        old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old

    def profiler_activity(self) -> Any:
        return torch.profiler.ProfilerActivity.CUDA  # CUPTI kernel records, verified on H20-3e

    def unverified_peaks(self) -> dict[str, str]:
        """torch's int8 matmul does not reach this hardware's INT8 peak; the spec layer's own
        kernel does, and that is what measures the item here.

        Measured on H20-3e (2026-12-13, torch 2.14.1+cu130, CUDA 13, Triton 3.8), square int8
        matmuls of 12288, 2mnk: torch._int_mm reaches 77.5 TOP/s on an N-contiguous B and
        183.3 on a K-contiguous one, where etude's Triton kernel reaches 121.4 and 277.4 --
        the latter 1.97 times this card's own bf16 matmul (140.8 TFLOP/s) and 0.98 of SGLang's
        CUTLASS int8 GEMM on the same card (284.3), so it is the card's peak. The layout
        matters this much because Hopper's integer warp-group matmul has no transpose
        modifier. torch's call, at 0.66 of a tuned kernel even in its better layout, is not
        the card: an efficiency divided by its N-contiguous rate reads 3.6 times too high. So
        the item is measured with kernels/triton_gemm_int8.py, and if no configuration of that
        kernel runs, this backend reports no INT8 peak at all rather than torch's number.
        """
        return {
            "gemm_int8": "torch._int_mm reaches 0.28 of a CUTLASS int8 GEMM on the same card "
            "with the layout the other GEMM items use, and 0.65 of it with the best layout "
            "(H20-3e, 12288 squares: 77.5 and 183.3 against 284.3 TOP/s, 2026-12-13), so it "
            "measures the call and not the card; this item is measured with the spec layer's "
            "own Triton kernel, and no INT8 peak is reported here unless that kernel ran"
        }

    def pdl_noop(self, dev: torch.device) -> Callable[[], Any] | None:
        """PDL needs compute capability 9 or newer (Hopper); the kernel is in Triton
        (kernels/triton_pdl.py). None if Triton is missing or cannot launch with PDL."""
        if torch.cuda.get_device_capability(dev) < (9, 0):
            return None
        try:
            from maestro_etude.kernels.triton_pdl import pdl_noop

            call, tiny = pdl_noop(dev)
            call()  # compile and launch once
            self.synchronize(dev)
            if tiny.item() != 1.0:
                return None
            return call
        except Exception:  # noqa: BLE001 - no PDL launch here: no PDL floor
            return None

    # -- NVML
    def _handle(self, dev: torch.device):
        """The NVML handle of this device, matched by UUID (CUDA_VISIBLE_DEVICES renumbers)."""
        if self._nvml is None:
            return None
        n = self._nvml
        uuid = str(getattr(self._props(dev), "uuid", "") or "")
        try:
            if uuid:
                want = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
                for i in range(n.nvmlDeviceGetCount()):
                    h = n.nvmlDeviceGetHandleByIndex(i)
                    if _text(n.nvmlDeviceGetUUID(h)) == want:
                        return h
            return n.nvmlDeviceGetHandleByIndex(dev.index or 0)
        except Exception:  # noqa: BLE001
            return None

    def telemetry(self, dev: torch.device) -> NvmlTelemetry:
        return NvmlTelemetry(self._nvml, self._handle(dev))

    def _procs_from_handle(self, h) -> list[dict[str, Any]] | None:
        if h is None or self._nvml is None:
            return None
        try:
            procs = self._nvml.nvmlDeviceGetComputeRunningProcesses(h)
        except Exception:  # noqa: BLE001
            return None
        return [
            {
                "pid": int(p.pid),
                "used_mib": (int(p.usedGpuMemory) >> 20) if p.usedGpuMemory else None,
            }
            for p in procs
        ]

    def compute_processes(self, dev: torch.device) -> list[dict[str, Any]] | None:
        return self._procs_from_handle(self._handle(dev))

    def all_device_processes(self) -> dict[str, list[dict[str, Any]] | None] | None:
        if self._nvml is None:
            return None
        try:
            n = self._nvml
            return {
                f"gpu:{i}": self._procs_from_handle(n.nvmlDeviceGetHandleByIndex(i))
                for i in range(int(n.nvmlDeviceGetCount()))
            }
        except Exception:  # noqa: BLE001
            return None

    def _driver_version(self, handle) -> str | None:
        if handle is not None:
            try:
                return _text(self._nvml.nvmlSystemGetDriverVersion())
            except Exception:  # noqa: BLE001
                pass
        out = run_tool(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            timeout=10,
            require_success=False,
        )
        return (out or "").split("\n")[0].strip() or None

    def info(self, dev: torch.device) -> dict[str, Any]:
        out = super().info(dev)
        p = self._props(dev)
        idx = dev.index or 0
        out |= {
            "compute_capability": f"{p.major}.{p.minor}",
            "sm_count": p.multi_processor_count,
            "driver_version": self._driver_version(self._handle(dev)),
            "cuda_runtime": torch.version.cuda,
        }
        # The driver's own attributes where they can be read (torch reports them only in
        # recent versions); otherwise what the base read from torch stays.
        bus = _driver_attr(idx, _CU_ATTR_GLOBAL_MEMORY_BUS_WIDTH)
        mclk_khz = _driver_attr(idx, _CU_ATTR_MEMORY_CLOCK_RATE)
        if bus and mclk_khz:
            out |= {
                "memory_bus_width_bits": bus,
                "memory_clock_mhz": mclk_khz / 1000.0,
                "memory_attr_source": "cuDeviceGetAttribute",
                # DDR: two transfers per clock, as in base.memory_attrs
                "memory_bandwidth_computed_Bps": mclk_khz * 1e3 * bus / 8 * 2,
            }
        return out
