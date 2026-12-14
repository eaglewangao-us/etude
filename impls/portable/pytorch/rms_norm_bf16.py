"""rms_norm_bf16 through PyTorch's own torch.nn.functional.rms_norm.

Needs nothing but PyTorch, so it runs wherever etude runs: the place to start on a new
card, and the framework-free point of comparison next to the vendors' kernels. PyTorch
decides which kernel runs, so what this measures is what PyTorch itself gives you on the
card under test.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ETUDE_NAME = "pytorch/F.rms_norm"
ETUDE_STATE = "native"
ETUDE_NOTE = "PyTorch 自带的 torch.nn.functional.rms_norm，不依赖任何推理框架"


class Model(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), weight, self.eps)
