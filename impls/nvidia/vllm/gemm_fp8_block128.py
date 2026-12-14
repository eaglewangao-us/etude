"""gemm_fp8_block128 the way vLLM runs it on Hopper.

Read from vLLM v0.35.0. A linear whose checkpoint is FP8 with 128x128 block scales holds an
Fp8LinearMethod (vllm/model_executor/layers/quantization/fp8.py:179-190): it builds the
activation key (group 1x128, dynamic) and the weight key (group 128x128, static) and asks
init_fp8_linear_kernel for a kernel (:261-299,366); apply then calls that kernel's
apply_weights (:477). On SM90 the first candidate that supports the config is the composite
FlashInferFp8DeepGEMMDynamicBlockScaledKernel (vllm/model_executor/kernels/linear/__init__.py:
523-535; .../scaled_mm/flashinfer.py:151-199), which at M < 32 calls FlashInfer's swapAB
fp8_blockscale_gemm_sm90 and at M >= 32 quantizes the activations per token group of 128 and
calls DeepGEMM fp8_gemm_nt (:236-318). This operator's shapes are the M >= 32 ones; M < 32
is gemv_fp8_small_m (operators/gemm_fp8_block128/shapes.md).

The method is used here the same way, so a vLLM that routes this GEMM elsewhere is measured
as it routes it — including its UE8M0 requantization of the weight scales, which
process_weights_after_loading does in place on SM90 by default and which is lossy
(.../utils/fp8_utils.py:1114-1166,1207-1265). That is this implementation's own doing, and
the error it adds is judged like any other.

Three pieces of engine state the method reads, which a server has and a bare process does
not. Each is set to what a server sets it to, and to nothing else:

- a current VllmConfig. Two fields of its model_config are read on the way to a kernel:
  `dtype`, which becomes the method's input dtype, and `hf_text_config.model_type`, which
  the DeepGEMM kernel looks up in a list of model types to auto-disable on — a list that
  holds only Blackwell capabilities (vllm/utils/deep_gemm.py:33-42), so on SM90 no value
  changes the choice and none is claimed here. The config is entered once for the process,
  as a server has one config for its lifetime.
- `torch.get_default_dtype()`, which becomes the method's output dtype: a server loads a
  model under the model's dtype. Left bf16 only while the method and the layer are built;
  with the default fp32 the kernel config asks for an fp32 output, which every block-scaled
  kernel but the Cutlass one refuses, and that one then raises.
- a one-process tensor-parallel group, because create_weights validates the block shape
  against the TP size (a default argument, so it is read whether or not the layer carries
  tp_size).
"""

from __future__ import annotations

import contextlib
import os
import types

import torch
import torch.nn as nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
    model_parallel_is_initialized,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

ETUDE_NAME = "vllm/Fp8LinearMethod block128"
ETUDE_STATE = "native"
ETUDE_NOTE = "vLLM 的 FP8 块量化线性层 Fp8LinearMethod（weight_block_size [128,128]、动态激活），SM90 上落到 FlashInfer+DeepGEMM 复合 kernel：M ≥ 32 走独立量化 kernel + DeepGEMM fp8_gemm_nt；加载时按默认把权重 scale 重新量化成 2 的幂（UE8M0，有损）"
ETUDE_COMPUTE_FORMAT = "fp8"

BLOCK = 128
_MODEL_DTYPE = torch.bfloat16
_stack = contextlib.ExitStack()
_config: VllmConfig | None = None


def _engine_state() -> VllmConfig:
    """The engine state a quantized linear needs, set up once for this process."""
    global _config
    if _config is None:
        if not model_parallel_is_initialized():
            with set_current_vllm_config(VllmConfig()):  # model_config None: no MoE branch
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    local_rank=torch.cuda.current_device(),
                    distributed_init_method=f"file:///tmp/vllm-etude-{os.getpid()}",
                    backend="nccl",
                )
                ensure_model_parallel_initialized(1, 1)
        cfg = VllmConfig()
        cfg.model_config = types.SimpleNamespace(
            dtype=_MODEL_DTYPE, hf_text_config=types.SimpleNamespace(model_type=None)
        )
        _stack.enter_context(set_current_vllm_config(cfg))
        _config = cfg
    return _config


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    was = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(was)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        _engine_state()
        with _default_dtype(_MODEL_DTYPE):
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
        with _default_dtype(_MODEL_DTYPE):
            layer = torch.nn.Module()
            layer.input_size_per_partition = k
            layer.output_size_per_partition = n
            layer.orig_dtype = _MODEL_DTYPE
            self.method.create_weights(
                layer,
                input_size_per_partition=k,
                output_partition_sizes=[n],
                input_size=k,
                output_size=n,
                params_dtype=_MODEL_DTYPE,
                weight_loader=lambda *a, **kw: None,
            )
            layer = layer.to(weight.device)
            with torch.no_grad():
                # The layer gets copies, as a server's layer owns its weights: the UE8M0
                # requantization below rewrites both tensors in place, and etude's inputs
                # are not this implementation's to change.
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
    model.prepare(inputs["weight"], inputs["weight_scale"])
