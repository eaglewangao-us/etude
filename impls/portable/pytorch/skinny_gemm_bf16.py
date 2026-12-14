"""skinny_gemm_bf16 through PyTorch's own GEMM entry points.

Needs nothing but PyTorch, so it runs wherever etude runs: the place to start on a new
card, and the framework-free point of comparison next to the vendors' kernels. PyTorch
decides which kernel runs (cuBLAS on NVIDIA, the vendor's BLAS elsewhere), so what this
measures is what PyTorch itself gives you on the card under test.

bf16 output: torch.nn.functional.linear. fp32 output: torch.mm(..., out_dtype=float32),
which keeps the fp32 accumulator (PyTorch 2.8 and later, on the GPU). A PyTorch without it
fails those cases rather than multiplying the operands converted to fp32: that runs off
the tensor cores, an order of magnitude slower, and would be timed as this card's bf16 GEMM.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ETUDE_NAME = "pytorch/F.linear"
ETUDE_STATE = "native"
ETUDE_NOTE = "PyTorch 自带的 F.linear；fp32 输出用 torch.mm(out_dtype=float32)，不依赖任何推理框架"


class Model(nn.Module):
    def __init__(self, out_dtype: str = "bf16") -> None:
        super().__init__()
        self.out_fp32 = out_dtype == "fp32"
        self.mm_out_dtype: bool | None = None  # torch.mm(out_dtype=) works here: found once

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self.out_fp32:
            return F.linear(x, weight)
        if self.mm_out_dtype is None:
            self.mm_out_dtype = _mm_out_dtype(x.device)
        if not self.mm_out_dtype:
            raise RuntimeError(
                f"torch {torch.__version__} has no torch.mm(..., out_dtype=torch.float32) on "
                f"{x.device.type}: a bf16 GEMM with fp32 output cannot run here as one "
                "(converting the operands to fp32 would time an fp32 GEMM instead)"
            )
        return torch.mm(x, weight.t(), out_dtype=torch.float32)


def _mm_out_dtype(device: torch.device) -> bool:
    a = torch.ones((2, 2), dtype=torch.bfloat16, device=device)
    try:
        return torch.mm(a, a, out_dtype=torch.float32).dtype == torch.float32
    except (TypeError, RuntimeError, NotImplementedError):
        return False
