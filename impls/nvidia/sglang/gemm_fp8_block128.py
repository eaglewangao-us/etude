"""gemm_fp8_block128 the way SGLang runs it on Hopper.

Read from SGLang v1.0.0. A block-quantized FP8 linear holds an Fp8LinearMethod whose
quant_config carries weight_block_size [128, 128] and a dynamic activation scheme
(python/sglang/srt/layers/quantization/fp8.py:509-596). Its apply calls the function
dispatch_w8a8_block_fp8_linear chose at construction; with SGLANG_ENABLE_JIT_DEEPGEMM on
(default) and sm >= 90 that is deepgemm_w8a8_block_fp8_linear_with_fallback
(.../utils/fp8_utils.py:739-785,1330-1367), which quantizes the activations per token group
of 128 and calls DeepGEMM fp8_gemm_nt at every M; the Hopper block-GEMV path needs
SGLANG_ENABLE_FP8_BLOCK_GEMV, which is off by default (python/sglang/srt/environ.py:1551).
The method is used here the same way, so an SGLang that routes this GEMM elsewhere is
measured as it routes it. The probe on H20-3e confirms the dispatch: every shape of this
operator ends in deepgemm_w8a8_block_fp8_linear_with_fallback.

`create_weights` is given skip_block_quant_check: its block check reads the layer's
tp_group, which exists only inside a running engine, and what it would check (out_features a
multiple of 128, or a merged matrix whose last block is partial) is already true of every
shape in the set. GLM-5.3's merged q_a + kv_a is the partial-block case: N = 2624 gives 21
scale rows, which is what the engine builds too.

The layer setup and DeepGEMM's JIT precompile happen in `etude_setup`, outside timing, as
they do once at load in a server.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

ETUDE_NAME = "sglang/Fp8LinearMethod block128"
ETUDE_STATE = "native"
ETUDE_NOTE = "SGLang 的 FP8 块量化线性层 Fp8LinearMethod（weight_block_size [128,128]、动态激活），SM90 上落到 deepgemm_w8a8_block_fp8_linear_with_fallback：独立的按 token 128 组量化 kernel + DeepGEMM fp8_gemm_nt"
ETUDE_COMPUTE_FORMAT = "fp8"

BLOCK = 128


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.method = Fp8LinearMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[BLOCK, BLOCK],
            )
        )
        self.layer: torch.nn.Module | None = None

    def prepare(self, weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
        """Build the layer and load the weight into it, as a server does once at startup."""
        n, k = weight.shape
        layer = torch.nn.Module()
        self.method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
            skip_block_quant_check=True,
            weight_loader=lambda *a, **kw: None,
        )
        layer = layer.to(weight.device)
        with torch.no_grad():
            # Copies: process_weights_after_loading is free to rewrite what it is given
            # (vLLM's does, in place), and etude's inputs are not this implementation's to
            # change. A server's layer owns its weights the same way.
            layer.weight.data = weight.clone()
            layer.weight_scale_inv.data = weight_scale.to(torch.float32).clone()
        self.method.process_weights_after_loading(layer)
        self.layer = layer

    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        if self.layer is None or self.layer.weight.shape != weight.shape:
            self.prepare(weight, weight_scale)  # etude_setup does this outside timing
        return self.method.apply(self.layer, x)


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    # This also runs DeepGEMM's JIT precompile session for the weight's shape, which a
    # server runs once at startup too (it took about a minute a shape on H20-3e)
    model.prepare(inputs["weight"], inputs["weight_scale"])
