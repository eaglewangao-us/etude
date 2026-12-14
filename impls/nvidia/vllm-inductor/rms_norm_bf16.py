"""rms_norm_bf16 the way vLLM generates it with Inductor.

Read from vLLM v0.35.0. With Inductor compilation the platform picks the IR op's "native"
implementation for rms_norm (vllm/platforms/cuda.py:778-781, get_default_ir_op_priority),
and Inductor generates the kernel from it. This file compiles that same native function
(vllm/ir/ops/layernorm.py, imported, not copied) the way vLLM compiles a model
(vllm/compilation/wrapper.py and decorators.py): fullgraph, dynamic=False, the token
dimension dynamic and the hidden size static, so that one compiled graph serves every token
count of a model, one included.

Not the path of the four models in the public shape set: their architectures default to
breakable CUDA graphs on NVIDIA (vllm/config/vllm.py:99, DEFAULT_BREAKABLE_CUDAGRAPH_
ARCHITECTURES), which set the compilation mode to NONE (vllm/config/vllm.py:931-955); without
Inductor the pick is "vllm_c", torch.ops._C.rms_norm (impls/nvidia/vllm). Kept for
models vLLM still compiles.

Not reproduced: in a model, vLLM's own compile passes fuse RMSNorm with its neighbours
(residual add, quantization); here it is compiled alone, because etude measures one
operator. Inductor runs with its own default options, not vLLM's.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from vllm import ir

ETUDE_NAME = "vllm/inductor.rms_norm"
ETUDE_STATE = "native"
ETUDE_NOTE = "vLLM 的 Inductor 编译路径：native rms_norm 由 Inductor 生成 kernel（单独编译，不含模型里的融合）；v0.35.0 下公开集的四个模型不走这条路径"

# the token count Inductor tunes the dynamic graph for (vLLM compiles on a dummy batch)
SIZE_HINT = 8192

_native = ir.ops.rms_norm.impls["native"].impl_fn


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _native(x, weight, eps, None)


# One compiled graph per (hidden size, eps), as one per model in vLLM; the public set has
# more pairs than dynamo's default recompile limit (8), and under fullgraph=True going past it
# is a hard error. vLLM raises the same limits while it compiles
# (vllm/compilation/wrapper.py:56-65, v0.35.0).
torch._dynamo.config.cache_size_limit = 2048
torch._dynamo.config.accumulated_cache_size_limit = 8192

_compiled = torch.compile(_rms_norm, fullgraph=True, dynamic=False)


class Model(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # unbacked: no guard on the token count and no special case for one token, as in vLLM
        torch._dynamo.decorators.mark_unbacked(x, 0, hint_override=SIZE_HINT)
        return _compiled(x, weight, self.eps)


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    """Compile before timing: the first call for each hidden size compiles."""
    model(inputs["x"], inputs["weight"])
