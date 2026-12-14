"""A measured lower bound of a card's FP32 arithmetic rate, in Triton (`etude spec
--extended`, item fp32_fma).

Used where the FP32 peak (fp32_simt) is not measured: a backend without a verified switch
that keeps an FP32 matmul off the tensor cores. Any rate a kernel reaches is at most the
peak, so an FP32 term computed at this rate is at least the true one: when that term stays
below the case's largest measured term, FP32 is not the bottleneck (roofline.efficiency).

How: every program runs several independent chains of dependent fused multiply-adds on a
block of FP32 values held in registers, with the multiplier and addend passed at run time so
nothing folds. The result is checked against the chain's closed form, so
a compiler that dropped iterations is caught.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import triton
import triton.language as tl

CHAINS = 4  # independent chains per element: dependent FMAs in flight at once


@triton.jit
def _fma_chain(out_ptr, a, b, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x0 = offs.to(tl.float32) * 1e-6
    x1 = x0 + 0.25
    x2 = x0 + 0.5
    x3 = x0 + 0.75
    for _ in range(ITERS):
        x0 = x0 * a + b
        x1 = x1 * a + b
        x2 = x2 * a + b
        x3 = x3 * a + b
    tl.store(out_ptr + pid * BLOCK + offs, x0 + x1 + x2 + x3)


class TritonFp32:
    """The FMA-chain kernel with a sweep of launch shapes: programs per compute unit, block,
    warps. The best is reported, as for the bandwidth kernels: the item measures what the
    card can deliver, so the sweep is part of the method."""

    A, B = 0.999, 1e-3  # x -> a x + b: converges to b / (1 - a) = 1, never overflows

    def __init__(self, compute_units: int, num_warps: tuple[int, ...] = (4, 8)) -> None:
        self.compute_units = int(compute_units)
        self.num_warps = tuple(num_warps)

    def describe(self) -> dict[str, Any]:
        return {
            "impl": "triton-fma-chain",
            "language": "triton",
            "triton": triton.__version__,
            "chains": CHAINS,
            "num_warps": list(self.num_warps),
            "compute_units": self.compute_units,
        }

    # (programs per compute unit, BLOCK, num_warps)
    def configs(self) -> list[tuple[int, int, int]]:
        return [(p, b, w) for p in (4, 16) for b in (512, 1024) for w in self.num_warps]

    def chain(
        self, dev: torch.device, cfg: tuple[int, int, int], iters: int = 4096
    ) -> tuple[Callable[[], None], Callable[[], None], int]:
        """(launch, check, flops): check raises unless every value is the chain's closed form."""
        per_unit, block, warps = cfg
        programs = per_unit * self.compute_units
        out = torch.empty(programs * block, dtype=torch.float32, device=dev)
        a, b = self.A, self.B

        def launch() -> None:
            _fma_chain[(programs,)](out, a, b, ITERS=iters, BLOCK=block, num_warps=warps)

        def check() -> None:
            out.zero_()
            launch()
            got = out[:block].double().cpu()
            x0 = torch.arange(block, dtype=torch.float64) * 1e-6
            fixed = b / (1 - a)
            want = sum(fixed + a**iters * (x0 + s - fixed) for s in (0.0, 0.25, 0.5, 0.75))
            if not torch.allclose(got, want, rtol=1e-3, atol=1e-3):
                raise RuntimeError(
                    "FMA chain result differs from its closed form: iterations were dropped "
                    f"(max difference {float((got - want).abs().max()):.3g})"
                )

        return launch, check, 2 * CHAINS * iters * programs * block
