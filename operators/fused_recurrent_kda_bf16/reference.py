"""KDA decode-step reference implementation: one token per request, state updated in place.

The whole core of one KDA layer in one decode step, between the input projection's output and
o_proj's input: short causal convolution update (width 4, SiLU), the decay gate, beta, the L2
normalisation of q and k, the delta-rule recurrence with its state update, and the output's
sigmoid-gated RMSNorm. Pure PyTorch.

Both engines implement the same formulas; they differ only in where they round (see
shapes.md). Everything here accumulates in promote_types(x.dtype, float32): bf16 inputs in
fp32, float64 inputs stay float64 end to end (the golden run).

Two classes, the golden and the same-precision reference kept apart:
- `Model` keeps every intermediate in the accumulation precision. Run on fp64 inputs it is the
  golden; run on the bf16 inputs it is what `etude check` holds to the thresholds.
- `Bench`, the same-precision reference, also rounds the two intermediates a chain of kernels
  hands over in the working dtype: the convolution's output (q, k, v) and the recurrence's
  output o, each passed between kernels in bf16 by vLLM's chain and SGLang's unfused fallback.
  Held to the unrounded one, every unfused chain fails the standard on its
  kernel boundaries alone (2026-12-12, on the CPU: all 24 case x distribution pairs), while a
  kernel boundary in the activation dtype is a legitimate implementation. A fused
  kernel that keeps them in fp32 is nearer the golden and passes against Bench all the same;
  one that rounds anywhere else (the state, say) does not. At fp64 the rounding is a no-op,
  so Bench and Model give the same golden.

The states sit in pools of slots, named per request by `state_indices`, and are updated in
place, as the engines' kernels do: conv_state holds the last three pre-convolution inputs per
slot, ssm_state the recurrent state [H, V, K]. Slots the index does not name are left alone.
"""

from __future__ import annotations

import torch
import torch.nn as nn

CONV_WIDTH = 4
L2_EPS = 1e-6  # inside the square root, both engines
NORM_EPS = 1e-5  # the models' rms_norm_eps
LOWER_BOUND = -5.0  # linear_attn_config.gate_lower_bound, both models


class Model(nn.Module):
    # round the chain's two kernel-boundary intermediates to the working dtype (Bench)
    round_between = False

    def __init__(self, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)

    def forward(
        self,
        mixed_qkv: torch.Tensor,  # [B, 3*H*D] bf16, the pre-convolution q|k|v
        g_raw: torch.Tensor,  # [B, H*D] bf16, the decay gate's input (f_b output)
        b_raw: torch.Tensor,  # [B, H] bf16, beta's input
        onorm_gate: torch.Tensor,  # [B, H*D] bf16, the output gate (g_b output)
        conv_state: torch.Tensor,  # [slots, 3, 3*H*D] bf16 pool, updated in place
        ssm_state: torch.Tensor,  # [slots, H, D, D] fp32 pool as [H, V, K], updated in place
        conv_weight: torch.Tensor,  # [3*H*D, 4] fp32
        a_log: torch.Tensor,  # [H] fp32
        dt_bias: torch.Tensor,  # [H*D] fp32
        onorm_weight: torch.Tensor,  # [D] bf16
        state_indices: torch.Tensor,  # [B] int32, each request's slot in both pools
    ) -> torch.Tensor:
        h, d = self.h, self.d
        acc = torch.promote_types(mixed_qkv.dtype, torch.float32)
        b = mixed_qkv.shape[0]
        idx = state_indices.to(torch.long)

        # 1. short causal convolution, width 4, then SiLU. The state holds the three previous
        # pre-convolution inputs; this token's input is the fourth tap.
        window = torch.cat(
            [conv_state.index_select(0, idx).to(acc), mixed_qkv.to(acc).unsqueeze(1)], dim=1
        )
        conv = (window * conv_weight.to(acc).T.unsqueeze(0)).sum(dim=1)
        qkv = conv * torch.sigmoid(conv)
        if self.round_between:  # the convolution kernel's output, in the working dtype
            qkv = qkv.to(mixed_qkv.dtype).to(acc)
        conv_state.index_copy_(0, idx, window[:, 1:].to(conv_state.dtype))

        q, k, v = (t.reshape(b, h, d) for t in qkv.split(h * d, dim=-1))

        # 2. decay gate, per head and per K channel; 3. beta
        gate = g_raw.to(acc).reshape(b, h, d) + dt_bias.to(acc).reshape(1, h, d)
        gate = LOWER_BOUND * torch.sigmoid(torch.exp(a_log.to(acc)).reshape(1, h, 1) * gate)
        decay = torch.exp(gate)  # [B, H, K]
        beta = torch.sigmoid(b_raw.to(acc))  # [B, H]

        # 4. L2 normalisation of q and k over K, then the q scale
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + L2_EPS) * (d**-0.5)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + L2_EPS)

        # 5. delta rule: S *= decay; v' = (v - S k) beta; S += v' k^T; o = S q
        s = ssm_state.index_select(0, idx).to(acc) * decay.unsqueeze(-2)
        v_new = (v - torch.einsum("bhvk,bhk->bhv", s, k)) * beta.unsqueeze(-1)
        s = s + v_new.unsqueeze(-1) * k.unsqueeze(-2)
        o = torch.einsum("bhvk,bhk->bhv", s, q)
        ssm_state.index_copy_(0, idx, s.to(ssm_state.dtype))
        if self.round_between:  # the recurrence kernel's output, in the working dtype
            o = o.to(mixed_qkv.dtype).to(acc)

        # 6. output RMSNorm over V, gated by sigmoid of the output gate
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        o = o * onorm_weight.to(acc).reshape(1, 1, d)
        o = o * torch.sigmoid(onorm_gate.to(acc).reshape(b, h, d))
        return o if acc == torch.float64 else o.to(mixed_qkv.dtype)


class Bench(Model):
    """The same-precision reference: Model, rounding where a chain of kernels hands q, k, v
    and o over in the working dtype (see the module docstring)."""

    round_between = True
