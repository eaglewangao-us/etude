"""skinny_gemm_bf16 the way vLLM runs it on Hopper.

Read from vLLM v0.35.0. An unquantized linear holds an UnquantizedLinearMethod, which on
CUDA picks cuda_unquantized_gemm (vllm/model_executor/layers/linear.py:169-236,
vllm/model_executor/layers/utils.py:932-944); the generic CuTe DSL skinny plans cover
SM100/103/121 only (vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py:479-496),
so on SM90 the GEMM is torch.nn.functional.linear (utils.py:693-708). The fp32-output call
site (DeepSeek-V4.1-Flash's compressor) is torch.mm(x, W.T, out_dtype=torch.float32) in the
model code (vllm/models/deepseek_v4/compressor.py:254-259), written the same way here.

One dispatch is in the model code: when Kimi K3 loads, enable_kimi_k3_low_latency_gemm gives
every unquantized linear whose local (N, K) is in the SM90 table a KimiK3LowLatencyLinearMethod
(vllm/models/kimi_k3/nvidia/model.py:1523; low_latency_gemm.py:1042-1108). Its plan sends the
row counts the table measured to a CuTe DSL skinny GEMM or to dsv3_fused_a_gemm, the rest to
the linear (low_latency_gemm.py:573-646, 673-683, 739-760, 952-990); the table is keyed by
shape alone, the module name plays no part (:5-9). vLLM's own table and plan builder decide
it here for each weight shape, so a vLLM that retunes the table is measured as it routes. None
of the other models' shapes is in the table. The exception is latent.routed_expert_up_proj
(7168 x 3584): its shape is in the table, but at decode the latent-MoE runner multiplies the
raw weight with torch.mm and never calls the linear (vllm/models/kimi_k3/nvidia/
latent_moe_runner.py:250-284, torch.mm at :273), so that shape is run the same way here.

Like vLLM, a vLLM build without CuTe DSL (cutlass) or without dsv3_fused_a_gemm falls back to
the linear for those rows; the CuTe kernels compile on their first call, in the warm-up.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.kimi_k3.nvidia.low_latency_gemm import (
    KimiK3LowLatencyLinearMethod,
    _build_plan,
    _build_residual_plan,
    _low_latency_table,
)

ETUDE_NAME = "vllm/UnquantizedLinearMethod+kimi_k3_low_latency"
ETUDE_STATE = "native"
ETUDE_NOTE = "vLLM 的未量化线性层 UnquantizedLinearMethod（SM90 上落到 F.linear 走 cuBLAS）；Kimi K3 实测表里的形状照 vLLM 换成 KimiK3LowLatencyLinearMethod（部分行数走 CuTe DSL skinny GEMM）；fp32 输出照压缩器的写法 torch.mm(out_dtype=float32)"

# shapes whose decode call site bypasses the linear and multiplies the raw weight
RAW_MM = {(7168, 3584)}  # Kimi K3 latent.routed_expert_up_proj, latent_moe_runner.py:273


class Model(nn.Module):
    def __init__(self, out_dtype: str = "bf16") -> None:
        super().__init__()
        self.out_fp32 = out_dtype == "fp32"
        self.method = UnquantizedLinearMethod()
        self.raw_mm = False
        self.layer = types.SimpleNamespace(weight=None)

    def _setup(self, weight: torch.Tensor) -> None:
        # a new layer, set up as vLLM sets one up after loading its weight
        shape = (weight.shape[0], weight.shape[1])
        self.layer = types.SimpleNamespace(weight=weight)
        self.raw_mm = shape in RAW_MM
        if self.raw_mm:  # never reaches a linear method
            return
        table = _low_latency_table()
        spec = table.get(shape) if table is not None and weight.dtype == torch.bfloat16 else None
        self.method = (
            KimiK3LowLatencyLinearMethod(_build_plan(spec), _build_residual_plan(spec))
            if spec is not None
            else UnquantizedLinearMethod()  # outside a vLLM config: --linear-backend auto
        )
        # inherited from UnquantizedLinearMethod: the low-latency plan holds kernel configs
        # only and reads layer.weight on each call, so no derived copy of the weight is kept
        self.method.process_weights_after_loading(self.layer)

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.out_fp32:
            return torch.mm(x, weight.t(), out_dtype=torch.float32)
        if self.layer.weight is None or self.layer.weight.shape != weight.shape:
            self._setup(weight)
        if self.raw_mm:
            return torch.mm(x, weight.t())
        # the weight as given: on SM90 the setup above leaves it untouched (it pads or packs
        # it only on ROCm and CPU), so the layer can take each call's weight
        self.layer.weight = weight
        return self.method.apply(self.layer, x)
