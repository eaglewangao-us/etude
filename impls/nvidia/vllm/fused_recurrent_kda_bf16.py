"""fused_recurrent_kda_bf16 the way vLLM runs it on Hopper.

Read from vLLM v0.35.0. The two models have their own layer code, and on SM90 each takes a
three-kernel chain; this calls the chain of the model a shape belongs to, with the arguments
that model's layer passes. The shape set's 8-head cases are GLM-5.3-Flash at TP8, its 6-head
cases Kimi K3 at TP16, so the head count picks the chain.

GLM-5.3-Flash (vllm/models/glm5next/common/kda.py):
1. `causal_conv1d_update` (Triton), activation "silu", the convolution state gathered by
   `conv_state_indices` and shifted in place (kda.py:1253-1261; the state is handed over as
   the `[slots, channels, width - 1]` transposed view, :1146-1147). The layer lets it write
   its output over its input, a slice of the in-projection's output (`out` defaults to `x`,
   model_executor/layers/mamba/ops/causal_conv1d.py:1178-1179); here it writes a fresh buffer
   instead, as Kimi K3's layer does: the same kernel and the same bytes, but etude's input is
   not the implementation's to overwrite (only `io.mutates` are restored between timed calls,
   so an overwritten input would hand each call the previous call's output).
2. `fused_recurrent_kda` (Triton) with `compute_gate=True`, `sigmoid_beta=True` and
   `use_qk_l2norm_in_kernel=True`, so the decay gate (from the raw gate input, `a_log`,
   `g_bias` and `lower_bound`), beta, the L2 normalisation of q and k and the delta-rule
   recurrence all happen in that one kernel, writing the state back in place
   (kda.py:1417-1435; nvidia/ops/third_party/kda/kernels.py:148-200).
3. `FusedRMSNormGated(head_dim, activation="sigmoid")` for the output norm (kda.py:525-529,
   868-869). It is a CustomOp, and in the decode step it runs `forward_cuda`, which is
   `rms_norm_gated` (Triton; vllm/third_party/flash_linear_attention/ops/kda.py:405-452,
   511-529): breakable CUDA graphs force compilation mode NONE with custom_ops "all"
   (config/vllm.py:931-954, 1972-1979). That function is called here directly, as built a
   CustomOp needs vLLM's config context.

Kimi K3 (vllm/models/kimi_k3/nvidia/kda.py, the pure non-speculative decode branch,
:1566-1595 and :1605-1619):
1. The same `causal_conv1d_update`, written into a fresh buffer (`out=`).
2. Its own `fused_recurrent_kda_packed_decode` (Triton, models/kimi_k3/nvidia/ops/third_party/
   kda/fused_recurrent.py:582-660), which reads q, k and v straight out of the packed
   convolution output and computes the gate, beta, the L2 norms and the recurrence, writing
   the state back in place.
3. A bf16 copy of its output into the layer's output buffer, then the same output norm
   (`rms_norm_gated`) over that buffer (:990-994, :1612-1619).
The layer's own fused CUDA kernel needs local heads in {12, 24, 48, 96} (:180-200), and
FlashInfer's fused decode needs SM100 (glm5next/common/kda.py:160-200); neither is reachable
here, and a vLLM that routes these calls elsewhere is measured as it routes them.

Slots: vLLM keeps slot 0 as its null block, and both recurrence kernels treat a slot index
<= 0 as padding (fused_recurrent.py:146 for GLM-5.3-Flash, :527-529 for Kimi K3, the latter
writing zeros); the operator's pools reserve slot 0 for that, so `state_indices` starts at 1.

`cu_seqlens` is one token per request, which is what a decode step hands the GLM kernel. It
is per-step metadata the attention metadata builder makes once for all layers, so it is built
once per batch size here, not in every call.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.glm5next.nvidia.ops.third_party.kda.kernels import fused_recurrent_kda
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import fused_recurrent_kda_packed_decode
from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated

ETUDE_NAME = "vllm/kda-decode-triton"
ETUDE_STATE = "native"
ETUDE_NOTE = "vLLM 在 SM90 上的 KDA decode 三件套：Triton causal_conv1d_update + 递推核（GLM-5.3-Flash 用 fused_recurrent_kda，Kimi K3 用自己的 fused_recurrent_kda_packed_decode；门控、beta、L2 归一化、递推都在核内）+ FusedRMSNormGated 的 rms_norm_gated"

LOWER_BOUND = -5.0  # linear_attn_config.gate_lower_bound, both models
NORM_EPS = 1e-5
GLM_HEADS = 8  # GLM-5.3-Flash at TP8; Kimi K3 at TP16 has 6


def _norm(x: torch.Tensor, g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FusedRMSNormGated(head_dim, activation="sigmoid").forward_cuda, without the module."""
    return rms_norm_gated(x, g, weight, None, "sigmoid", eps=NORM_EPS)


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)
        self.cu_seqlens: torch.Tensor | None = None

    def _cu_seqlens(self, n: int, device: torch.device) -> torch.Tensor:
        """One token per request, built once per batch size (the step's shared metadata)."""
        cu = self.cu_seqlens
        if cu is None or cu.numel() != n + 1 or cu.device != device:
            cu = self.cu_seqlens = torch.arange(n + 1, dtype=torch.int32, device=device)
        return cu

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
        if self.h == GLM_HEADS:
            return self._glm(
                mixed_qkv, g_raw, b_raw, onorm_gate, conv_state, ssm_state, conv_weight,
                a_log, dt_bias, onorm_weight, state_indices,
            )  # fmt: skip
        return self._kimi(
            mixed_qkv, g_raw, b_raw, onorm_gate, conv_state, ssm_state, conv_weight,
            a_log, dt_bias, onorm_weight, state_indices,
        )  # fmt: skip

    def _glm(
        self, mixed_qkv, g_raw, b_raw, onorm_gate, conv_state, ssm_state, conv_weight,
        a_log, dt_bias, onorm_weight, idx,
    ) -> torch.Tensor:  # fmt: skip
        h, d = self.h, self.d
        n = mixed_qkv.shape[0]
        qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state.transpose(-1, -2),
            conv_weight,
            None,  # the checkpoints carry no convolution bias
            activation="silu",
            conv_state_indices=idx,
            out=torch.empty_like(mixed_qkv),  # not over the input (see above)
        )
        q, k, v = (t.reshape(1, n, h, d) for t in qkv.split(h * d, dim=-1))
        out, _ = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g_raw.reshape(1, n, h, d),
            beta=b_raw.reshape(1, n, h),
            initial_state=ssm_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=self._cu_seqlens(n, mixed_qkv.device),
            ssm_state_indices=idx,
            sigmoid_beta=True,
            a_log=a_log,
            g_bias=dt_bias,
            compute_gate=True,
            lower_bound=LOWER_BOUND,
        )
        return _norm(out.reshape(n, h, d), onorm_gate.reshape(n, h, d), onorm_weight)

    def _kimi(
        self, mixed_qkv, g_raw, b_raw, onorm_gate, conv_state, ssm_state, conv_weight,
        a_log, dt_bias, onorm_weight, idx,
    ) -> torch.Tensor:  # fmt: skip
        h, d = self.h, self.d
        n = mixed_qkv.shape[0]
        qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state.transpose(-1, -2),
            conv_weight,
            None,  # conv1d is built with bias=False (kimi_k3/nvidia/kda.py:682-688)
            activation="silu",
            conv_state_indices=idx,
            validate_data=True,
            out=torch.empty_like(mixed_qkv),
        )
        out, _ = fused_recurrent_kda_packed_decode(
            mixed_qkv=qkv,
            raw_g=g_raw.reshape(1, n, h, d),
            raw_beta=b_raw.reshape(1, n, h),
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=LOWER_BOUND,
            initial_state=ssm_state,
            state_indices=idx,
        )
        core = torch.empty((1, n, h, d), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        core[0, :n] = out[0, :n]  # the layer's copy into its output buffer
        # [1, n, h, d] against [n, h, d], as the layer calls it (kda.py:989-994, :1619); the
        # shapes need not match: rms_norm_gated takes rows of head_dim from both (ops/kda.py:417-424)
        core.copy_(_norm(core, onorm_gate.reshape(n, h, d), onorm_weight))
        return core.reshape(n, h, d)
