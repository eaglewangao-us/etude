"""fused_recurrent_kda_bf16 with nothing but PyTorch's own operators.

Needs no inference framework, so it runs wherever etude runs: the place to start on a new
card, and the framework-free point of comparison next to the engines' fused kernels. Every
step is a plain torch operator, so PyTorch decides which kernels run and how many.

The rounding follows the engines' unfused chain: the convolution's output and the
recurrence's output are rounded to bf16 where a kernel boundary would round them, so this is
the same arithmetic a framework-free implementation of the chain performs, not a more exact
one. Inside each step the accumulation is fp32. The states are read from and written back to
the slots `state_indices` names.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ETUDE_NAME = "pytorch/kda-decode-eager"
ETUDE_STATE = "native"
ETUDE_NOTE = "只用 PyTorch 自带算子写的 KDA decode 链，不依赖任何推理框架；取整点照引擎的非融合链"

LOWER_BOUND = -5.0
L2_EPS = 1e-6
NORM_EPS = 1e-5


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)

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
        idx = state_indices.long()

        # the short convolution: four taps, the state holding the three previous inputs
        window = torch.cat(
            [conv_state.index_select(0, idx).float(), mixed_qkv.float().unsqueeze(1)], dim=1
        )
        conv = (window * conv_weight.t().unsqueeze(0)).sum(dim=1)
        qkv = F.silu(conv).to(mixed_qkv.dtype)  # a kernel boundary rounds here
        conv_state.index_copy_(0, idx, window[:, 1:].to(conv_state.dtype))

        q, k, v = (t.reshape(n, h, d).float() for t in qkv.split(h * d, dim=-1))

        gate = g_raw.float().reshape(n, h, d) + dt_bias.reshape(1, h, d)
        decay = torch.exp(LOWER_BOUND * torch.sigmoid(a_log.exp().reshape(1, h, 1) * gate))
        beta = torch.sigmoid(b_raw.float())

        # the engines' L2 norm has its eps inside the square root, which F.normalize does not
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + L2_EPS) * (d**-0.5)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + L2_EPS)

        s = ssm_state.index_select(0, idx) * decay.unsqueeze(-2)
        v_new = (v - torch.einsum("bhvk,bhk->bhv", s, k)) * beta.unsqueeze(-1)
        s = torch.baddbmm(
            s.reshape(n * h, d, d),
            v_new.reshape(n * h, d, 1),
            k.reshape(n * h, 1, d),
        ).reshape(n, h, d, d)
        o = torch.einsum("bhvk,bhk->bhv", s, q).to(mixed_qkv.dtype)  # and here
        ssm_state.index_copy_(0, idx, s)

        o = o.float()
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        o = o * onorm_weight.float().reshape(1, 1, d) * torch.sigmoid(
            onorm_gate.float().reshape(n, h, d)
        )
        return o.to(mixed_qkv.dtype)
