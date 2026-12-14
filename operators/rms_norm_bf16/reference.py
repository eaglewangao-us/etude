"""RMSNorm reference implementation. Pure PyTorch.

Accumulation dtype is promote_types(x.dtype, float32): bf16 inputs accumulate in fp32
(the same-precision reference), float64 inputs stay in float64 end to end (the golden run).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        acc = torch.promote_types(x.dtype, torch.float32)
        xf = x.to(acc)
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * weight.to(acc)).to(x.dtype)
