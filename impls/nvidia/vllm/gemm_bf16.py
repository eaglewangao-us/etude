"""gemm_bf16 the way vLLM runs it on Hopper.

Read from vLLM v0.35.0. An unquantized linear holds an UnquantizedLinearMethod
(vllm/model_executor/layers/linear.py:169-236): at construction it picks its GEMM with
dispatch_unquantized_gemm and --linear-backend (default auto, vllm/config/kernel.py:448);
on CUDA that is cuda_unquantized_gemm (vllm/model_executor/layers/utils.py:932-944). After
loading, the layer is marked for the CuTe DSL skinny GEMM if a plan exists for its weight
shape (maybe_use_skinny_gemm, :674-690); the plans cover SM100/103/121 only
(vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py:479-496), so on SM90 no
layer is marked and the GEMM is torch.nn.functional.linear (utils.py:693-708). The method
is used here the same way, so a vLLM that routes these GEMMs elsewhere is measured as it
routes them.

The fp32-output call site (DeepSeek-V4.1-Flash's compressor) is written in the model code as
torch.mm(x, W.T, out_dtype=torch.float32) (vllm/models/deepseek_v4/compressor.py:254-259);
there is no vLLM function to call for it, so it is written the same way here.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

ETUDE_NAME = "vllm/UnquantizedLinearMethod"
ETUDE_STATE = "native"
ETUDE_NOTE = "vLLM 的未量化线性层 UnquantizedLinearMethod（SM90 上没有 skinny 计划，落到 F.linear 走 cuBLAS）；fp32 输出照压缩器的写法 torch.mm(out_dtype=float32)"


class Model(nn.Module):
    def __init__(self, out_dtype: str = "bf16") -> None:
        super().__init__()
        self.out_fp32 = out_dtype == "fp32"
        self.method = UnquantizedLinearMethod()  # outside a vLLM config: --linear-backend auto
        self.layer = types.SimpleNamespace(weight=None)

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.out_fp32:
            return torch.mm(x, weight.t(), out_dtype=torch.float32)
        if self.layer.weight is None or self.layer.weight.shape != weight.shape:
            # a new layer, set up as vLLM sets one up after loading its weight
            self.layer = types.SimpleNamespace(weight=weight)
            self.method.process_weights_after_loading(self.layer)
        # the weight as given: on SM90 the setup above leaves it untouched (it pads or packs
        # it only on ROCm and CPU), so the layer can take each call's weight; a platform
        # where it does change the weight would do the setup in etude_setup instead
        self.layer.weight = weight
        return self.method.apply(self.layer, x)
