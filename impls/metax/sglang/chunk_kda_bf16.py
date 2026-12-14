"""chunk_kda_bf16 as MetaX's SGLang runs a KDA prefill.

`TritonKDAKernel.extend` and the `chunk_kda` it wraps, called as
impls/nvidia/sglang/chunk_kda_bf16.py calls upstream v1.0.0's: the packed convolution output
split into q, k, v views, the raw gate and beta, the state pool with `cache_indices`, the
step's `query_start_loc`, `A_log`, `dt_bias`, `lower_bound` and `beta_is_raw`. Vendor switches
stay at their defaults.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

ETUDE_NAME = "metax/sglang.kda-chunk-triton"
ETUDE_STATE = "native"
ETUDE_NOTE = "沐曦 SGLang 的 KDA prefill：TritonKDAKernel.extend → chunk_kda，入口和参数同上游 v1.0.0，厂商开关保持默认"

LOWER_BOUND = -5.0  # linear_attn_config.gate_lower_bound, both models


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)
        self.kernel = TritonKDAKernel()

    def forward(
        self,
        qkv: torch.Tensor,
        g_raw: torch.Tensor,
        b_raw: torch.Tensor,
        ssm_state: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        h, d = self.h, self.d
        t = qkv.shape[0]
        q, k, v = (x.unflatten(-1, (h, d)).unsqueeze(0) for x in qkv.split(h * d, dim=-1))
        out = self.kernel.extend(
            q,
            k,
            v,
            g_raw.unflatten(-1, (h, d)).unsqueeze(0),
            b_raw.unsqueeze(0),
            ssm_states=ssm_state,
            cache_indices=state_indices,
            query_start_loc=cu_seqlens,
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=LOWER_BOUND,
            beta_is_raw=True,
        )
        return out.reshape(t, h * d)  # the kernel hands back [1, T, H, V]
