"""skinny_gemm_bf16 as MetaX's SGLang runs it.

An unquantized linear is UnquantizedLinearMethod, whose apply ends in
torch.nn.functional.linear. The fp32-output call sites (DeepSeek-V4.1-Flash's compressor) run
linear_bf16_fp32, whose default algorithm is torch.mm(x, W.t(), out_dtype=torch.float32).
Both are called here. Every shape takes this linear, DeepSeek-V4.1-Flash's indexer projections
included: this branch has no tiny_gemm_bf16 dispatch.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
from sglang.kernels.ops.attention.dsv4.gemm import linear_bf16_fp32
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

ETUDE_NAME = "metax/sglang.UnquantizedLinearMethod"
ETUDE_STATE = "native"
ETUDE_NOTE = "沐曦 SGLang 的未量化线性层 UnquantizedLinearMethod（落到 F.linear）；fp32 输出走 linear_bf16_fp32（torch.mm(out_dtype=float32)）"


class Model(nn.Module):
    def __init__(self, out_dtype: str = "bf16") -> None:
        super().__init__()
        self.out_fp32 = out_dtype == "fp32"
        self.method = UnquantizedLinearMethod()
        self.layer = types.SimpleNamespace(weight=None)

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.out_fp32:
            return linear_bf16_fp32(x, weight)
        if self.layer.weight is None or self.layer.weight.shape != weight.shape:
            # a new layer, set up as SGLang sets one up after loading its weight
            self.layer = types.SimpleNamespace(weight=weight)
            self.method.process_weights_after_loading(self.layer)
        # the weight as given: the setup above changes it on the CPU only, so the layer can
        # take each call's weight
        self.layer.weight = weight
        return self.method.apply(self.layer, x)
