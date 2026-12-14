"""rms_norm_bf16 through Iluvatar vLLM's production kernel (vllm._custom_ops.rms_norm)."""

from __future__ import annotations

import torch
import torch.nn as nn
from vllm import _custom_ops as ops

ETUDE_NAME = "iluvatar/vllm.rms_norm"
ETUDE_STATE = "native"
ETUDE_NOTE = "天数 vLLM 生产路径 kernel vllm._custom_ops.rms_norm"


class Model(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        ops.rms_norm(out, x, weight, self.eps)
        return out
