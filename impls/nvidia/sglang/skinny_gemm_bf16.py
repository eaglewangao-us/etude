"""skinny_gemm_bf16 the way SGLang runs it on Hopper.

Read from SGLang v1.0.0. A linear holds an UnquantizedLinearMethod, which on SM90 ends in
torch.nn.functional.linear: --bf16-gemm-backend auto turns into cutedsl on SM100 only, and the
small-M row-major / tiled paths are ROCm gfx950's
(python/sglang/srt/layers/quantization/unquant.py:489-495, 982-1011, 1086-1090). lm_head runs
torch.matmul(x, W.T) for an unquantized head (python/sglang/srt/layers/logits_processor.py:
1389-1461), which is what F.linear does without a bias. The fp32-output call sites run
linear_bf16_fp32 (python/sglang/kernels/ops/gemm/bf16_fp32.py:106-108), and Kimi K3's fused
MoE front makes the same torch.mm(..., out_dtype=float32) call (python/sglang/srt/models/
kimi_k3.py:296-303).

One dispatch is in the model code, not in the linear: DeepSeek-V4.1-Flash's indexer sends
weights_proj (32 x 5120) and wk (128 x 512) to the JIT tiny_gemm_bf16 for 1 to 32 rows on
SM90 and later, and to the linear above it otherwise (python/sglang/srt/layers/attention/
dsv4/dsv41_sparse.py:188-202, 261-264, 283-288). SGLang's own _tiny_gemm_max_m decides it
here for each weight shape, so an SGLang that changes the shapes or the bound is measured as
it routes them. Kimi K3's small-M table (_K3_TGV_M_RANGES) is read by the CuTe DSL GEMM
only, which SM90 never enables (unquant.py:518-538), so it does not enter here.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
from sglang.srt.layers.attention.dsv4.dsv41_sparse import _tiny_gemm_max_m
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

ETUDE_NAME = "sglang/UnquantizedLinearMethod+tiny_gemm"
ETUDE_STATE = "native"
ETUDE_NOTE = "SGLang 的未量化线性层 UnquantizedLinearMethod（SM90 上落到 F.linear 走 cuBLAS）；DeepSeek-V4.1-Flash 索引器的两个形状在 1–32 行时照 SGLang 走 tiny_gemm_bf16；fp32 输出走 linear_bf16_fp32"


class Model(nn.Module):
    def __init__(self, out_dtype: str = "bf16") -> None:
        super().__init__()
        self.out_fp32 = out_dtype == "fp32"
        self.method = UnquantizedLinearMethod()
        self.layer = types.SimpleNamespace(weight=None)
        self.tiny_max_m = -1

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.out_fp32:
            return linear_bf16_fp32(x, weight)
        if self.layer.weight is None or self.layer.weight.shape != weight.shape:
            # a new layer, set up as SGLang sets one up after loading its weight
            self.layer = types.SimpleNamespace(weight=weight)
            self.method.process_weights_after_loading(self.layer)
            self.tiny_max_m = _tiny_gemm_max_m(weight.shape[0], weight.shape[1])
        if 0 < x.shape[0] <= self.tiny_max_m and x.is_cuda:
            return tiny_gemm_bf16(x, weight)
        # the weight as given: on SM90 the setup above leaves it untouched (it pads or packs
        # it only on ROCm and CPU), so the layer can take each call's weight
        self.layer.weight = weight
        return self.method.apply(self.layer, x)
