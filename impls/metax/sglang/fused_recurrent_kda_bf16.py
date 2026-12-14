"""fused_recurrent_kda_bf16 as MetaX's SGLang runs a KDA decode step: three Triton kernels.

1. `causal_conv1d_update`, activation "silu", the fp32 convolution weight, no bias, the
   `[slots, 3, channels]` state pool passed as its transposed view and shifted in place.
2. `TritonKDAKernel.decode`: `fused_sigmoid_gating_delta_rule_update` with `is_kda=True`,
   `use_qk_l2norm_in_kernel=True` and the model's `lower_bound` -- the gate, beta, the L2 norm
   of q and k and the recurrence in one kernel, writing the state back in place.
3. `rms_norm_gated` with sigmoid activation and this case's weight (the model's
   `FusedRMSNormGated` o_norm).

`query_start_loc` is built once per batch size. The convolution's and the recurrence's
outputs pass between kernels in bf16. None of the shape set's cases take `kda_fused_decode`
or `packed_decode`. Vendor switches stay at their defaults.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_gated
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

ETUDE_NAME = "metax/sglang.kda-decode-triton"
ETUDE_STATE = "native"
ETUDE_NOTE = "沐曦 SGLang 的 KDA decode 三件套：Triton causal_conv1d_update + fused_sigmoid_gating_delta_rule_update（门控、beta、L2 归一化、递推都在核内）+ FusedRMSNormGated；这里的形状都不走融合核"

LOWER_BOUND = -5.0  # linear_attn_config.gate_lower_bound, both models
NORM_EPS = 1e-5


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)
        self.kernel = TritonKDAKernel()
        self.query_start_loc: torch.Tensor | None = None

    def _query_start_loc(self, n: int, device: torch.device) -> torch.Tensor:
        """One token per request, built once per batch size (the step's shared metadata)."""
        qsl = self.query_start_loc
        if qsl is None or qsl.numel() != n + 1 or qsl.device != device:
            qsl = self.query_start_loc = torch.arange(n + 1, dtype=torch.int32, device=device)
        return qsl

    def forward(
        self,
        mixed_qkv: torch.Tensor,
        g_raw: torch.Tensor,
        b_raw: torch.Tensor,
        onorm_gate: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        onorm_weight: torch.Tensor,
        state_indices: torch.Tensor,
    ) -> torch.Tensor:
        h, d = self.h, self.d
        n = mixed_qkv.shape[0]
        idx = state_indices  # int32, the slot of each request in both pools

        qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state.transpose(-1, -2),
            conv_weight,
            None,
            activation="silu",
            conv_state_indices=idx,
        )
        # n (h d) -> 1 n h d, as forward_decode splits it
        q, k, v = (t.unflatten(-1, (-1, d)).unsqueeze(0) for t in qkv.split(h * d, dim=-1))

        out = self.kernel.decode(
            q=q,
            k=k,
            v=v,
            a=g_raw,  # [n, h*d]: the model leaves the decode gate unbatched
            b=b_raw.unsqueeze(0),  # [1, n, h]
            A_log=a_log.reshape(1, 1, h, 1),  # the model's parameter shape
            dt_bias=dt_bias,
            ssm_states=ssm_state,
            cache_indices=idx,
            query_start_loc=self._query_start_loc(n, mixed_qkv.device),
            lower_bound=LOWER_BOUND,
        )
        return rms_norm_gated(
            out.reshape(n, h, d), onorm_gate.reshape(n, h, d), onorm_weight, None, "sigmoid",
            eps=NORM_EPS,
        )  # fmt: skip
