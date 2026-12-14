"""Spec layer: what the device delivers. Results go to JSONL only.

Core items use pure PyTorch ops so every accelerator works on day one with no custom
kernels. The dedicated read / L2 kernels (Triton) are opt-in via `--extended`. Items a
backend cannot measure honestly are skipped with the reason recorded, never approximated.

`ITEMS` fixes the item list and record order; `run` is the `etude spec` command.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from maestro_etude.backends.base import Backend
from maestro_etude.roofline import MEMORY_PEAK_ITEMS
from maestro_etude.stats import quantile, summarize_rates
from maestro_etude.timing import events_us, host_latency, time_replays, unrolled

if TYPE_CHECKING:
    from maestro_etude.session import Session


@dataclass(frozen=True)
class Item:
    id: str
    unit: str
    convention: str  # what is measured and how bytes / FLOPs are counted


ITEMS: tuple[Item, ...] = (
    Item(
        "hbm_copy",
        "B/s",
        "buffer-to-buffer copy, 2N bytes (read + write)",
    ),
    Item("hbm_write", "B/s", "fill a buffer, N bytes written"),
    Item(
        "hbm_read",
        "B/s",
        "dedicated streaming read kernel (Triton), N bytes read, best of a config sweep",
    ),
    Item(
        "l2_read",
        "B/s",
        "repeated reads of a buffer of 1/4 L2 in one kernel (Triton); DRAM control on 16x L2",
    ),
    Item("gemm_bf16", "FLOP/s", "square matmul 4K/8K/12K, best size, 2mnk"),
    Item("gemm_fp16", "FLOP/s", "square matmul 4K/8K/12K, best size, 2mnk"),
    Item("gemm_fp8_e4m3", "FLOP/s", "square scaled matmul 4K/8K/12K, best size, 2mnk"),
    Item(
        "gemm_int8",
        "FLOP/s",
        "square int8 matmul 4K/8K/12K, best size, 2mnk (ops/s); best of a dedicated Triton "
        "kernel's sweep (tile, warps, stages, which axis of B is contiguous) and torch's call",
    ),
    Item("gemm_tf32", "FLOP/s", "square fp32 matmul with TF32 tensor cores, 4K/8K, best size"),
    Item("fp32_simt", "FLOP/s", "square fp32 matmul without tensor cores, 4K/8K, best size"),
    Item(
        "fp32_fma",
        "FLOP/s",
        "chains of dependent fp32 FMAs in one kernel (Triton), 2 FLOP per FMA, best of a "
        "config sweep; a lower bound of the FP32 arithmetic peak, not a peak",
    ),
    Item("launch_event", "us", "device events around one empty kernel"),
    Item("launch_wall", "us", "host clock around one empty kernel plus synchronize"),
    Item("launch_host", "us", "host time per launch over 2000 launches without synchronizing"),
    Item("launch_graph", "us", "one kernel inside a graph, slope of two unroll levels"),
    Item("p2p_unidirectional", "B/s", "copy to a peer device, N bytes one way"),
)

# Need the dedicated kernels: measured with `etude spec --extended` only.
EXTENDED_ITEMS = {"hbm_read", "l2_read", "fp32_fma"}

# Why an item may be skipped; recorded with it.
NOT_IMPLEMENTED = {
    "hbm_read": "dedicated read kernel skipped (pass --extended) or unavailable on this backend",
    "l2_read": "dedicated L2 read kernel skipped (pass --extended) or unavailable on this backend",
    "fp32_fma": "FMA chain kernel skipped (pass --extended) or Triton unavailable on this backend",
    "gemm_tf32": "backend has no verified TF32 / fp32 matmul switch",
    "fp32_simt": "backend has no verified TF32 / fp32 matmul switch: an fp32 matmul may run on TF32 tensor cores",
}

GEMM_SIZES = [4096, 8192, 12288]
FP32_SIZES = [4096, 8192]
# (item, matmul kind, sizes), in measurement order.
GEMMS = (
    ("gemm_bf16", "bf16", GEMM_SIZES),
    ("gemm_fp16", "fp16", GEMM_SIZES),
    ("gemm_fp8_e4m3", "fp8_e4m3", GEMM_SIZES),
    ("gemm_int8", "int8", GEMM_SIZES),
    ("gemm_tf32", "tf32", FP32_SIZES),
    ("fp32_simt", "fp32", FP32_SIZES),
)
LAUNCH_ITEMS = ("launch_event", "launch_wall", "launch_host", "launch_graph")
SPEC_BYTES_MIN = 1 << 30


# ---------------------------------------------------------------- probes


def _result(samples: list[float], detail: dict[str, Any] | None = None) -> dict[str, Any]:
    """An item's result: the median sample as its value, the sample statistics, detail."""
    out = {"value": quantile(samples, 0.5), "stats": summarize_rates(samples)}
    return out | {"detail": detail} if detail is not None else out


def measure_copy(be: Backend, dev: torch.device, nbytes: int, n: int = 30) -> dict[str, Any]:
    src = torch.ones(nbytes // 4, dtype=torch.float32, device=dev)
    dst = torch.empty_like(src)
    t = events_us(be, lambda: dst.copy_(src), n, dev)
    return _result([2 * nbytes / (x * 1e-6) for x in t], {"buffer_bytes": nbytes})


def measure_write(be: Backend, dev: torch.device, nbytes: int, n: int = 30) -> dict[str, Any]:
    buf = torch.empty(nbytes // 4, dtype=torch.float32, device=dev)
    t = events_us(be, lambda: buf.fill_(1.0), n, dev)
    return _result([nbytes / (x * 1e-6) for x in t], {"buffer_bytes": nbytes})


def measure_gemm(
    be: Backend, dev: torch.device, kind: str, sizes: list[int], n: int = 10
) -> dict[str, Any]:
    per_size: dict[str, Any] = {}
    best = None
    for m in sizes:
        try:
            if kind == "fp8_e4m3":
                a = torch.randn(m, m, device=dev).to(torch.float8_e4m3fn)
                b = torch.randn(m, m, device=dev).to(torch.float8_e4m3fn)
                one = torch.ones((), device=dev)

                def fn(a=a, b=b, one=one):
                    return torch._scaled_mm(
                        a, b.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16
                    )

            elif kind == "int8":
                a = torch.randint(-127, 127, (m, m), dtype=torch.int8, device=dev)
                b = torch.randint(-127, 127, (m, m), dtype=torch.int8, device=dev)

                def fn(a=a, b=b):
                    return torch._int_mm(a, b)

            else:
                dt = {
                    "bf16": torch.bfloat16,
                    "fp16": torch.float16,
                    "tf32": torch.float32,
                    "fp32": torch.float32,
                }[kind]
                a = torch.randn(m, m, device=dev, dtype=dt)
                b = torch.randn(m, m, device=dev, dtype=dt)

                def fn(a=a, b=b):
                    return a @ b

            inner = min(50, max(1, int(2e4 / max(1.0, (2 * m**3) / 100e12 * 1e6))))
            fp32 = kind in ("tf32", "fp32")
            with be.fp32_matmul(tf32=(kind == "tf32")) if fp32 else contextlib.nullcontext():
                t = events_us(be, fn, n, dev, inner=inner)
            rate = [2 * m**3 / (x * 1e-6) for x in t]
            per_size[str(m)] = {"median": quantile(rate, 0.5), "max": max(rate)}
            if best is None or per_size[str(m)]["median"] > best[1]["median"]:
                best = (m, per_size[str(m)], rate)
            del a, b
        except Exception as e:  # noqa: BLE001 - one size failing must not hide the others
            per_size[str(m)] = {"error": repr(e)}
        be.empty_cache()
    if best is None:
        return {"value": None, "error": "no size ran", "detail": {"per_size": per_size}}
    return _result(best[2], {"best_size": best[0], "per_size": per_size})


def measure_gemm_int8(
    be: Backend,
    kernels: Any,
    dev: torch.device,
    sizes: list[int],
    n: int = 10,
    allow_torch: bool = False,
    top_k: int = 4,
) -> dict[str, Any]:
    """The INT8 matmul rate, from the spec layer's own kernel, with torch's call beside it.

    Same squares and same 2mnk convention as the other GEMM items. Which axis of B is
    contiguous decides this item (see kernels/triton_gemm_int8.py), so both layouts are
    measured; every configuration is checked once for an exact product before anything is
    timed, then the sweep is screened on the smallest square and only its best `top_k` per
    layout are timed on the larger ones.

    `allow_torch` says whether torch's call may set the value. It may not where the backend
    named this item in `unverified_peaks()`: there that call is known not to reach the card,
    so it is recorded for comparison only, and if no configuration of the dedicated kernel
    runs, the item has no value rather than torch's number.
    """
    impl = kernels.describe()["impl"]
    rates: dict[str, dict[str, Any]] = {impl: {}, "torch._int_mm": {}}
    errors: dict[str, str] = {}
    per_config: dict[str, dict[str, float]] = {}
    best: tuple[str, int, float, list[float]] | None = None

    def inner_for(m: int) -> int:  # as measure_gemm: amortize the launch on the small square
        return min(50, max(1, int(2e4 / max(1.0, (2 * m**3) / 100e12 * 1e6))))

    def keep(name: str, size: int, rate: list[float], counts: bool) -> float:
        nonlocal best
        med = quantile(rate, 0.5)
        got = rates[name].get(str(size))
        if got is None or med > got["median"]:
            rates[name][str(size)] = {"median": med, "max": max(rate)}
        if counts and (best is None or med > best[2]):
            best = (name, size, med, rate)
        return med

    def time_cfg(a: torch.Tensor, b: torch.Tensor, m: int, cfg: Any, lay: str) -> float | None:
        try:
            _, launch, _ = kernels.matmul(a, b, cfg)
            rate = [
                2 * m**3 / (x * 1e-6) for x in events_us(be, launch, n, dev, inner=inner_for(m))
            ]
        except Exception as e:  # noqa: BLE001 - out of memory at this size, say
            errors[f"{m}/{kernels.key(cfg)}/{lay}"] = repr(e)
            return None
        med = keep(impl, m, rate, counts=True)
        per_config.setdefault(str(m), {})[f"{kernels.key(cfg)}/{lay}"] = med
        return med

    # Correctness first, once per configuration and layout: a tile shape this card cannot
    # compile or run drops out here rather than once per square.
    ok: list[tuple[Any, bool]] = []
    for k_contig in (True, False):
        lay = "b_k_contiguous" if k_contig else "b_n_contiguous"
        for cfg in kernels.configs():
            try:
                kernels.check(dev, cfg, k_contiguous=k_contig)
            except Exception as e:  # noqa: BLE001 - a tile shape this card refuses
                errors[f"check/{kernels.key(cfg)}/{lay}"] = repr(e)
                continue
            ok.append((cfg, k_contig))
    be.empty_cache()

    for i, m in enumerate(sizes):
        a = torch.randint(-127, 127, (m, m), dtype=torch.int8, device=dev)
        b_n = torch.randint(-127, 127, (m, m), dtype=torch.int8, device=dev)
        b_k = torch.randint(-127, 127, (m, m), dtype=torch.int8, device=dev).t()
        for lay, b in (("b_k_contiguous", b_k), ("b_n_contiguous", b_n)):
            try:
                call = lambda a=a, b=b: torch._int_mm(a, b)  # noqa: E731
                call()
                rate = [
                    2 * m**3 / (x * 1e-6) for x in events_us(be, call, n, dev, inner=inner_for(m))
                ]
                med = keep("torch._int_mm", m, rate, counts=allow_torch)
                per_config.setdefault(str(m), {})[f"torch._int_mm/{lay}"] = med
            except Exception as e:  # noqa: BLE001 - one kernel failing must not hide the other
                errors[f"{m}/torch._int_mm/{lay}"] = repr(e)
        if i == 0:  # screen the whole sweep on the smallest square
            scored = []
            for cfg, k_contig in ok:
                lay = "b_k_contiguous" if k_contig else "b_n_contiguous"
                med = time_cfg(a, b_k if k_contig else b_n, m, cfg, lay)
                if med is not None:
                    scored.append((med, cfg, k_contig))
            keeping = []
            for k_contig in (True, False):
                same = sorted((x for x in scored if x[2] is k_contig), key=lambda x: -x[0])
                keeping += [(cfg, kc) for _, cfg, kc in same[:top_k]]
            ok = keeping
        else:
            for cfg, k_contig in ok:
                lay = "b_k_contiguous" if k_contig else "b_n_contiguous"
                time_cfg(a, b_k if k_contig else b_n, m, cfg, lay)
        del a, b_n, b_k
        be.empty_cache()

    detail: dict[str, Any] = {
        "kernels": kernels.describe(),
        "per_kernel": rates,
        "per_config": per_config,
        "screened_on": sizes[0] if sizes else None,
        "timed_after_screening": [f"{kernels.key(c)}/{'k' if kc else 'n'}" for c, kc in ok],
        "torch_counts_as_peak": allow_torch,
        "checksum": "every timed configuration's product equals an exact reference",
    }
    if errors:
        detail["errors"] = errors
    if best is None:
        return {
            "value": None,
            "error": "no int8 matmul this backend reports as a peak ran",
            "detail": detail,
        }
    detail["best_kernel"], detail["best_size"] = best[0], best[1]
    detail["best_config"] = max(
        per_config.get(str(best[1]), {}).items(), key=lambda kv: kv[1], default=("", 0.0)
    )[0]
    return _result(best[3], detail)


def measure_launch(be: Backend, dev: torch.device) -> dict[str, dict[str, Any]]:
    tiny = torch.zeros(1, device=dev)

    def noop():
        tiny.add_(1.0)

    out: dict[str, dict[str, Any]] = {}
    out["launch_event"] = _result(events_us(be, noop, 200, dev))
    out["launch_wall"] = _result(host_latency(be, noop, lambda: None, dev, 200))
    host = []
    for _ in range(5):
        be.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(2000):
            noop()
        host.append((time.perf_counter() - t0) * 1e6 / 2000)
        be.synchronize(dev)
    out["launch_host"] = _result(host)

    if not be.supports_graph(dev):
        out["launch_graph"] = {
            "value": None,
            "error": f"backend {be.name} does not support graph capture",
        }
        return out
    lo, hi = 20, 400

    g_lo, _ = be.capture_graph(unrolled(noop, lo), dev)
    g_hi, _ = be.capture_graph(unrolled(noop, hi), dev)
    t_lo, t_hi = time_replays(be, [g_lo, g_hi], 50, dev)
    per = [(b - a) / (hi - lo) for a, b in zip(t_lo, t_hi)]
    m_lo, m_hi = quantile(t_lo, 0.5), quantile(t_hi, 0.5)
    slope = (m_hi - m_lo) / (hi - lo)
    out["launch_graph"] = _result(
        per, {"unroll": [lo, hi], "replay_overhead_us": m_lo - slope * lo}
    )
    return out


def measure_p2p(
    be: Backend,
    src_dev: torch.device,
    dst_dev: torch.device,
    nbytes: int,
    peer_access: bool,
    n: int = 20,
) -> dict[str, Any]:
    src = torch.ones(nbytes // 4, dtype=torch.float32, device=src_dev)
    dst = torch.empty(nbytes // 4, dtype=torch.float32, device=dst_dev)
    t = events_us(be, lambda: dst.copy_(src), n, src_dev)
    be.synchronize(dst_dev)
    detail = {
        "buffer_bytes": nbytes,
        "peer_access": peer_access,
        "src": str(src_dev),
        "dst": str(dst_dev),
    }
    return _result([nbytes / (x * 1e-6) for x in t], detail)


# ---------------------------------------------------------------- dedicated bandwidth kernels


def _checked(be: Backend, out: torch.Tensor, launch, expected: int, dev: torch.device) -> None:
    """The kernel's partial sums must add up to the number of elements read."""
    out.zero_()
    launch()
    be.synchronize(dev)
    got = int(out.to(torch.int64).sum())
    if got != expected:
        raise RuntimeError(
            f"read kernel checksum {got} != expected {expected}: not every byte was read"
        )


def measure_hbm_read(
    be: Backend, kernels: Any, dev: torch.device, nbytes: int, n: int = 30
) -> dict[str, Any]:
    """Streaming read over a buffer far larger than L2; best config of the kernel's sweep."""
    x = torch.ones(nbytes // 4, dtype=torch.int32, device=dev)
    per_cfg: dict[str, float] = {}
    best = None
    for cfg in kernels.stream_configs():
        key = ",".join(f"{k}={v}" for k, v in zip(("block", "iters", "warps"), cfg))
        out, launch, expected = kernels.stream_read(x, cfg)
        _checked(be, out, launch, expected, dev)
        rate = [x.numel() * 4 / (s * 1e-6) for s in events_us(be, launch, n, dev)]
        per_cfg[key] = quantile(rate, 0.5)
        if best is None or per_cfg[key] > best[1]:
            best = (key, per_cfg[key], rate)
    del x
    return _result(
        best[2],
        {
            "buffer_bytes": nbytes,
            "kernels": kernels.describe(),
            "best_config": best[0],
            "per_config": per_cfg,
            "checksum": "every config's partial sums equal the element count",
        },
    )


def measure_l2_read(
    be: Backend,
    kernels: Any,
    dev: torch.device,
    l2_bytes: int,
    dram_computed: float | None,
    n: int = 30,
) -> dict[str, Any]:
    """Repeated reads of 1/4 L2 inside one kernel, with 16x L2 DRAM control."""

    def rate_of(x: torch.Tensor, cfg, total: int) -> list[float]:
        out, launch, expected, nread = kernels.repeat_read(x, cfg, total)
        _checked(be, out, launch, expected, dev)
        return [nread / (s * 1e-6) for s in events_us(be, launch, n, dev)]

    small = l2_bytes // 4
    x = torch.ones(small // 4, dtype=torch.int32, device=dev)
    per: dict[str, float] = {}
    best = None
    for cfg in kernels.repeat_configs():
        rate = rate_of(x, cfg, max(64 * small, 2 << 30))
        key = f"programs={cfg[0]}xCU,block={cfg[1]},warps={cfg[2]}"
        per[key] = quantile(rate, 0.5)
        if best is None or per[key] > best[2]:
            best = (cfg, key, per[key], rate)
    del x
    cfg, key, val, rate = best

    curve = []
    for frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 16):
        size = int(l2_bytes * frac) // (cfg[1] * 4) * (cfg[1] * 4)
        x = torch.ones(size // 4, dtype=torch.int32, device=dev)
        r = rate_of(x, cfg, max(8 * size, 2 << 30))
        curve.append({"buffer_bytes": size, "l2_multiple": frac, "value": quantile(r, 0.5)})
        del x
        be.empty_cache()
    control = curve[-1]
    if dram_computed and control["value"] > 1.02 * dram_computed:
        raise RuntimeError(
            f"DRAM control ({control['value']:.3g} B/s at 16 x L2) beats the theoretical "
            f"memory bandwidth {dram_computed:.3g} B/s: it still hits in L2"
        )
    if val < 1.2 * control["value"]:
        raise RuntimeError(
            f"L2 read {val:.3g} B/s is not clearly above the DRAM control {control['value']:.3g} B/s"
        )
    return _result(
        rate,
        {
            "buffer_bytes": small,
            "kernels": kernels.describe(),
            "best_config": key,
            "per_config": per,
            "capacity_curve": curve,
            "dram_control": {
                "buffer_bytes": control["buffer_bytes"],
                "value": control["value"],
                "theoretical": dram_computed,
            },
            "checksum": "partial sums equal the number of elements read",
        },
    )


# ---------------------------------------------------------------- etude spec


def has_fp32_switch(be: Backend) -> bool:
    """Whether the backend can promise TF32 vs IEEE fp32 matmul. Backends without a verified
    switch raise as soon as it is asked for; a verified one returns a context manager."""
    try:
        be.fp32_matmul(tf32=False)
    except NotImplementedError:
        return False
    return True


def record_payload(
    item: Item,
    result: dict[str, Any] | None,
    info: dict[str, Any],
    unverified: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The spec record of one item. `result` is None when the item did not run.

    Measured values only, plus the device-reported theoretical memory bandwidth for the
    memory items:
    etude keeps no nominal specs."""
    r = result or {}
    reasons = {**NOT_IMPLEMENTED, **(unverified or {})}
    if result is None:
        status = "not_implemented" if item.id in reasons else "not_measured"
    else:
        status = "measured" if r.get("value") is not None else "error"
    out: dict[str, Any] = {
        "item": item.id,
        "unit": item.unit,
        "convention": item.convention,
        "status": status,
        "value": r.get("value"),
        "stats": r.get("stats"),
        "detail": r.get("detail"),
        "error": r.get("error"),
        "reason": reasons.get(item.id) if result is None else None,
    }
    computed = info.get("memory_bandwidth_computed_Bps")
    if item.id in MEMORY_PEAK_ITEMS and computed:
        out["computed"] = {
            "value": computed,
            "formula": "memory clock x bus width / 8 x 2",
            "bus_width_bits": info.get("memory_bus_width_bits"),
            "memory_clock_mhz": info.get("memory_clock_mhz"),
        }
        if out["value"] is not None:
            out["achieved_over_computed"] = out["value"] / computed
    return out


def _show(item: str, r: dict[str, Any]) -> None:
    v = r.get("value")
    print(f"  {item:<20} {v if v is None else f'{v:.4g}'}", flush=True)


def measure_fp32_fma(be: Backend, kernels: Any, dev: torch.device, n: int = 20) -> dict[str, Any]:
    """FP32 FMA rate of the best launch shape; every shape's result checked first."""
    per_cfg: dict[str, float] = {}
    best = None
    for cfg in kernels.configs():
        key = ",".join(f"{k}={v}" for k, v in zip(("programs_per_cu", "block", "warps"), cfg))
        launch, check, flops = kernels.chain(dev, cfg)
        check()
        rate = [flops / (s * 1e-6) for s in events_us(be, launch, n, dev)]
        per_cfg[key] = quantile(rate, 0.5)
        if best is None or per_cfg[key] > best[1]:
            best = (key, per_cfg[key], rate)
    return _result(
        best[2],
        {
            "kernels": kernels.describe(),
            "best_config": best[0],
            "per_config": per_cfg,
            "checksum": "every config's values equal the chain's closed form",
        },
    )


def run(
    session: Session,
    *,
    items: list[str] | None = None,
    extended: bool = False,
    generic_kernels: bool = False,
    cooldown_s: float = 1.0,
) -> None:
    """`etude spec`: one record per item of ITEMS (only `items` if given), queued on the
    session. With a peer device in the session, also the one-way copy to it."""
    be, dev, info = session.backend, session.device, session.info
    l2 = be.l2_bytes(dev) or (64 << 20)
    nbytes = max(SPEC_BYTES_MIN, 16 * l2)
    results: dict[str, dict[str, Any]] = {}
    windows: dict[str, tuple[float, float]] = {}

    def want(item: str) -> bool:
        if items:
            return item in items
        return extended or item not in EXTENDED_ITEMS

    def measure(item: str, fn) -> None:
        if not want(item):
            return
        t0 = session.mark()
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001 - one failed item must not hide the others
            r = {"value": None, "error": repr(e)}
        windows[item] = (t0, session.mark())
        results[item] = r
        _show(item, r)
        be.empty_cache()
        time.sleep(cooldown_s)

    print(f"spec on {info['name']} ({be.name}, device {dev})", flush=True)
    measure("hbm_copy", lambda: measure_copy(be, dev, nbytes))
    measure("hbm_write", lambda: measure_write(be, dev, nbytes))
    if want("hbm_read") or want("l2_read"):
        kernels = be.bandwidth_kernels(dev, generic=generic_kernels)
        if kernels is not None:
            print(f"  bandwidth kernels: {kernels.describe()}", flush=True)
            measure("hbm_read", lambda: measure_hbm_read(be, kernels, dev, nbytes))
            measure(
                "l2_read",
                lambda: measure_l2_read(
                    be, kernels, dev, l2, info.get("memory_bandwidth_computed_Bps")
                ),
            )
        else:
            print(f"  hbm_read / l2_read skipped: {NOT_IMPLEMENTED['hbm_read']}", flush=True)
    if want("fp32_fma"):
        fma = be.fp32_kernels(dev)
        if fma is not None:
            measure("fp32_fma", lambda: measure_fp32_fma(be, fma, dev))
        else:
            print(f"  fp32_fma skipped: {NOT_IMPLEMENTED['fp32_fma']}", flush=True)
    fp32_switch = has_fp32_switch(be)
    unverified = be.unverified_peaks()
    # The dedicated int8 kernel is a sweep of compiles: run it where the item needs it (the
    # backend named it in unverified_peaks) and otherwise only with --extended, as for the
    # dedicated bandwidth kernels.
    int8_needed = want("gemm_int8") and ("gemm_int8" in be.unverified_peaks() or extended)
    int8_kernels = be.int8_gemm_kernels(dev) if int8_needed else None
    for item, kind, sizes in GEMMS:
        if kind in ("tf32", "fp32") and not fp32_switch:
            if want(item):
                print(f"  {item:<20} skipped: {NOT_IMPLEMENTED[item]}", flush=True)
            continue
        if item == "gemm_int8" and (item in unverified or int8_kernels is not None):
            # torch's call does not reach this card's peak, so the item is measured with the
            # spec layer's own kernel; without that kernel it is not reported at all.
            if int8_kernels is None:
                if want(item):
                    print(f"  {item:<20} skipped: {unverified[item]}", flush=True)
                continue
            if want(item):
                print(f"  int8 matmul kernels: {int8_kernels.describe()}", flush=True)
            measure(
                item,
                lambda sizes=sizes, it=item: measure_gemm_int8(
                    be, int8_kernels, dev, sizes, allow_torch=it not in unverified
                ),
            )
            continue
        if item in unverified:
            # Not this card's peak, so not measured: the record carries the reason instead.
            if want(item):
                print(f"  {item:<20} skipped: {unverified[item]}", flush=True)
            continue
        measure(item, lambda kind=kind, sizes=sizes: measure_gemm(be, dev, kind, sizes))
    if not items or any(i in LAUNCH_ITEMS for i in items):
        t0 = session.mark()
        try:
            launch = measure_launch(be, dev)
        except Exception as e:  # noqa: BLE001 - recorded as an error of every launch item
            launch = {k: {"value": None, "error": repr(e)} for k in LAUNCH_ITEMS}
        for k, v in launch.items():
            results[k] = v
            windows[k] = (t0, session.mark())
            _show(k, v)
    if len(session.devices) > 1:
        peer = session.devices[1]
        access = be.can_access_peer(dev, peer)
        measure("p2p_unidirectional", lambda: measure_p2p(be, dev, peer, nbytes, access))

    for item in ITEMS:
        if items and item.id not in items:
            continue
        session.add(
            "spec",
            record_payload(item, results.get(item.id), info, unverified),
            window=windows.get(item.id),
        )
