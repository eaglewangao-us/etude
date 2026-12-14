"""rms_norm_bf16 through MetaX SGLang's production kernel (torch.ops.sglang.rmsnorm)."""

from __future__ import annotations

import torch
import torch.nn as nn
from sglang.srt.layers.layernorm import rmsnorm

ETUDE_NAME = "metax/sglang.rmsnorm"
ETUDE_STATE = "native"
ETUDE_NOTE = "沐曦 SGLang 生产路径 kernel torch.ops.sglang.rmsnorm"


class Model(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return rmsnorm(x, weight, self.eps)
