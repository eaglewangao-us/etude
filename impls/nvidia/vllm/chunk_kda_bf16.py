"""chunk_kda_bf16 the way vLLM runs it on Hopper.

Read from vLLM v0.35.0. On SM90 both models' prefill branches pick FlashKDA, vLLM's default
KDA prefill backend at capability 9, head_dim 128, bf16 and a lower bound set
(vllm/models/glm5next/common/kda.py:160-200, 560-569). Around it, each model's layer reads
the initial states out of the pool and writes the final states back; the two models differ
only in the write-back, so the head count picks the model (the shape set's 8-head cases are
GLM-5.3-Flash at TP8, its 6- and 3-head cases Kimi K3):

1. `gather_initial_states` (Triton): each sequence's state row out of the pool into a dense
   [N, H, V, K] fp32 tensor, zeros where `has_initial_state` is false
   (glm5next/common/kda.py:1344-1346; kimi_k3/nvidia/kda.py:1388-1392;
   model_executor/layers/mamba/ops/gather_initial_states.py:45-83).
2. `torch.ops._flashkda_C.fwd` with the raw gate, raw beta, `A_log`, `dt_bias` as [H, K],
   `lower_bound` and the scale head_dim^-0.5 (glm5next/common/kda.py:723-744;
   kimi_k3/nvidia/kda.py:399-442): FlashKDA (a32181e) computes the gate, beta, the L2 norms
   and the chunked delta rule in two CUDA kernels after a host-side transposing copy of
   beta, writing the output and the final states into buffers of its own.
3. The final states back into the pool: `scatter_states` (Triton) for GLM-5.3-Flash
   (glm5next/common/kda.py:1405-1407), `recurrent_state[idx] = final_state` for Kimi K3
   (kimi_k3/nvidia/kda.py:1562-1564).

The workspace and the final-state buffer are allocated once per layer from the scheduler's
limits in vLLM (glm5next/common/kda.py:663-686; kimi_k3/nvidia/kda.py:853-859); here they are
sized for the case in `etude_setup`, outside timing. `has_initial_state` (true for every
sequence: each continues from its slot) is per-step metadata the attention metadata builder
makes once for all layers, so it is built once per batch here, not in every call.

Slots: neither the gather nor the write-back skips slot 0 (vLLM's null block), and every
sequence here names a slot from 1 up, so slot 0 stays as it was.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import vllm._flashkda_C  # noqa: F401  (registers torch.ops._flashkda_C)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states

ETUDE_NAME = "vllm/flashkda"
ETUDE_STATE = "native"
ETUDE_NOTE = "vLLM 在 SM90 上的 KDA prefill：gather_initial_states 取初态 + FlashKDA（门控、beta、L2 归一化、分块 delta rule，块长 16）+ 末态写回池（GLM-5.3-Flash 用 scatter_states，Kimi K3 用 index_put_）"

LOWER_BOUND = -5.0  # linear_attn_config.gate_lower_bound, both models
GLM_HEADS = 8  # GLM-5.3-Flash at TP8; Kimi K3 has 6 at TP16 and 3 at TP32


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)
        self.prepared: tuple[int, int, torch.device] | None = None

    def prepare(self, tokens: int, seqs: int, device: torch.device) -> None:
        """The buffers a layer allocates once (vLLM sizes them from its scheduler limits)."""
        size = torch.ops._flashkda_C.get_workspace_size(tokens, self.h, seqs)
        self.workspace = torch.empty(size, dtype=torch.uint8, device=device)
        self.final_state = torch.empty(
            (seqs, self.h, self.d, self.d), dtype=torch.float32, device=device
        )
        self.has_initial_state = torch.ones(seqs, dtype=torch.bool, device=device)
        self.prepared = (tokens, seqs, device)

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
        t, n = qkv.shape[0], state_indices.numel()
        if self.prepared != (t, n, qkv.device):  # etude_setup does this outside timing
            self.prepare(t, n, qkv.device)
        # row-strided views of the packed convolution output, which FlashKDA reads as they
        # are (contiguous H x D rows, aligned token stride; glm5next/common/kda.py:721-722)
        q, k, v = (x.view(1, t, h, d) for x in qkv.split(h * d, dim=-1))
        has_initial = self.has_initial_state
        final_state = self.final_state

        initial_state = gather_initial_states(ssm_state, state_indices, has_initial)
        out = torch.empty((1, t, h, d), dtype=qkv.dtype, device=qkv.device)
        torch.ops._flashkda_C.fwd(
            q,
            k,
            v,
            g_raw.view(1, t, h, d).contiguous(),
            b_raw.view(1, t, h),
            d**-0.5,
            out,
            self.workspace,
            a_log.view(-1),
            dt_bias.view(-1, d),
            LOWER_BOUND,
            cu_seqlens=cu_seqlens.contiguous(),
            initial_state=initial_state.contiguous(),
            final_state=final_state,
            checkpoint_state=None,
            checkpoint_offsets=None,
        )
        if h == GLM_HEADS:
            scatter_states(ssm_state, final_state, state_indices)
        else:
            ssm_state[state_indices] = final_state.to(ssm_state.dtype)
        return out.view(t, h * d)


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    """Allocate the layer's buffers for this case, outside timing."""
    qkv = inputs["qkv"]
    model.prepare(qkv.shape[0], inputs["state_indices"].numel(), qkv.device)
