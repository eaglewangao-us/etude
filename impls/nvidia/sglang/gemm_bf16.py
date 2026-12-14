"""gemm_bf16 the way SGLang runs it on Hopper.

Read from SGLang v1.0.0. An unquantized linear holds an UnquantizedLinearMethod
(python/sglang/srt/layers/quantization/unquant.py:957-1090). After loading, it marks the
layer for its small-M row-major, tiled and FP8 paths on ROCm gfx950 only (:982-1011); apply
then takes those, or CuTe DSL / the Hopper GEMV when --bf16-gemm-backend picks them, and
auto turns into cutedsl on SM100 only (:489-495; python/sglang/srt/arg_groups/fields/
exec_.py:312-319), so on SM90 it ends in torch.nn.functional.linear (:1086-1090). The fp32-output call sites run linear_bf16_fp32
(python/sglang/kernels/ops/gemm/bf16_fp32.py:135-158; DeepSeek-V4.1-Flash's compressor,
python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:171-177), whose default algorithm
(SGLANG_OPT_BF16_FP32_GEMM_ALGO=cublas, python/sglang/srt/environ.py:2202) is
torch.mm(..., out_dtype=float32) (bf16_fp32.py:106-109); Kimi
K3's fused MoE front makes the same torch.mm call (python/sglang/srt/models/kimi_k3.py:
296-303). The method and linear_bf16_fp32 are used here the same way, so an SGLang that
routes these GEMMs elsewhere is measured as it routes them.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

ETUDE_NAME = "sglang/UnquantizedLinearMethod"
ETUDE_STATE = "native"
ETUDE_NOTE = "SGLang 的未量化线性层 UnquantizedLinearMethod（SM90 上落到 F.linear 走 cuBLAS）；fp32 输出走 linear_bf16_fp32"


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
        # the weight as given: on SM90 the setup above leaves it untouched (it pads or packs
        # it only on ROCm and CPU), so the layer can take each call's weight; a platform
        # where it does change the weight would do the setup in etude_setup instead
        self.layer.weight = weight
        return self.method.apply(self.layer, x)
