"""rms_norm_bf16 through SGLang's production kernel.

Read from SGLang v1.0.0: on SM90 RMSNorm.forward_cuda calls sgl_kernel.rmsnorm on the
standard path, no residual, no fused quantization (python/sglang/srt/layers/layernorm.py:693;
the JIT rmsnorm next to it is SM100 only, :170-171). sgl_kernel.rmsnorm is FlashInfer's
rmsnorm (python/sglang/kernels/aot/python/sgl_kernel/elementwise.py:115-120), called as
SGLang calls it: without enable_pdl, so on Hopper it launches with programmatic dependent
launch, as in serving (enable_pdl: "If None, will be automatically enabled on Hopper
architecture", :100).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sgl_kernel import rmsnorm

ETUDE_NAME = "sglang/sgl_kernel.rmsnorm"
ETUDE_STATE = "native"
ETUDE_NOTE = "SGLang 生产路径 kernel sgl_kernel.rmsnorm"


class Model(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return rmsnorm(x, weight, self.eps)
