"""Dedicated bandwidth kernels for the spec layer, in Triton.

Nothing here is vendor-specific: the cache hint and the number of compute units come from the
backend (Backend.cache_modifier, compute_units). A backend whose Triton cannot run these
kernels supplies its own object with the same methods through Backend.bandwidth_kernels.

Every kernel stores a per-program partial sum that the caller checks against the expected
total: the loads cannot be optimized away, and the check proves every byte was read.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _stream_read(x_ptr, out_ptr, n, BLOCK: tl.constexpr, ITERS: tl.constexpr, CACHE: tl.constexpr):
    # Each program reads ITERS consecutive blocks; static_range unrolls the loop so all
    # loads are in flight at once. CACHE is a backend-chosen cache hint ("" for none).
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * (BLOCK * ITERS)
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for i in tl.static_range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + offs, mask=offs < n, other=0, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def _repeat_read(
    x_ptr, out_ptr, nblocks, REPS, BLOCK: tl.constexpr, UNROLL: tl.constexpr, CACHE: tl.constexpr
):
    # Persistent programs sweep the buffer REPS * UNROLL times. Program p reads block
    # (p + k * nprog) % nblocks at step k, so consecutive steps touch different blocks.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for r in range(REPS):
        for u in tl.static_range(UNROLL):
            blk = (pid + (r * UNROLL + u) * nprog) % nblocks
            offs = blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            acc += tl.load(x_ptr + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


REPEAT_UNROLL = 4


class TritonBandwidth:
    """Stream-read and repeat-read kernels with backend-supplied tuning.

    Configs are swept and the best one reported: the spec layer measures what the device
    can deliver, so the sweep is part of the method. The sweep itself is the same for every
    vendor; only the num_warps choices and compute-unit count come from the backend.
    """

    def __init__(
        self,
        compute_units: int,
        cache_modifier: str = "",
        num_warps: tuple[int, ...] = (4, 8),
        label: str = "triton",
    ) -> None:
        self.compute_units = int(compute_units)
        self.cache_modifier = cache_modifier
        self.num_warps = tuple(num_warps)
        self.label = label

    def describe(self) -> dict[str, Any]:
        return {
            "impl": self.label,
            "language": "triton",
            "triton": triton.__version__,
            "cache_modifier": self.cache_modifier or None,
            "num_warps": list(self.num_warps),
            "compute_units": self.compute_units,
        }

    # (BLOCK, ITERS, num_warps)
    def stream_configs(self) -> list[tuple[int, int, int]]:
        return [(b, i, w) for b in (1024, 2048, 4096) for i in (4, 8) for w in self.num_warps]

    # (programs per compute unit, BLOCK, num_warps)
    def repeat_configs(self) -> list[tuple[int, int, int]]:
        return [(p, b, w) for p in (2, 4, 8) for b in (2048, 4096) for w in self.num_warps]

    def stream_read(
        self, x: torch.Tensor, cfg: tuple[int, int, int]
    ) -> tuple[torch.Tensor, Callable[[], None], int]:
        """Read every element of int32 tensor x once. Returns (partials, launch, expected_sum)."""
        block, iters, warps = cfg
        assert x.dtype == torch.int32 and x.is_contiguous()
        n = x.numel()
        grid = triton.cdiv(n, block * iters)
        out = torch.empty(grid, dtype=torch.int32, device=x.device)
        cache = self.cache_modifier

        def launch() -> None:
            _stream_read[(grid,)](x, out, n, BLOCK=block, ITERS=iters, CACHE=cache, num_warps=warps)

        return out, launch, n

    def repeat_read(
        self, x: torch.Tensor, cfg: tuple[int, int, int], total_bytes: int
    ) -> tuple[torch.Tensor, Callable[[], None], int, int]:
        """Read blocks of x (all ones) over and over in one kernel, about total_bytes in all.
        Returns (partials, launch, expected_sum, bytes_read)."""
        per_unit, block, warps = cfg
        assert x.dtype == torch.int32 and x.is_contiguous()
        programs = per_unit * self.compute_units
        nblocks = x.numel() // block
        assert nblocks >= 1
        reps = max(1, total_bytes // (programs * REPEAT_UNROLL * block * 4))
        out = torch.empty(programs, dtype=torch.int32, device=x.device)
        cache = self.cache_modifier

        def launch() -> None:
            _repeat_read[(programs,)](
                x,
                out,
                nblocks,
                reps,
                BLOCK=block,
                UNROLL=REPEAT_UNROLL,
                CACHE=cache,
                num_warps=warps,
            )

        loads = programs * reps * REPEAT_UNROLL * block
        return out, launch, loads, loads * 4
