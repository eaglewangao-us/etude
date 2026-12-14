"""chunk_kda_bf16 the way SGLang runs it on Hopper.

Read from SGLang v1.0.0. A KDA layer's prefill goes through KDAAttnBackend.forward_extend,
which hands the convolution's output, the raw gate and beta, the state pool and the step's
`query_start_loc` to the extend kernel (python/sglang/srt/layers/attention/linear/
kda_backend.py:1182-1250). On SM90 that is `TritonKDAKernel.extend`: the prefill backend is
triton unless configured otherwise (FlashInfer is the default only on SM100/103, FlashKDA only
on request; kda_backend.py:78-100), and it calls `chunk_kda` with `use_qk_l2norm_in_kernel`,
`beta_is_raw` and the model's `A_log`, `dt_bias` and `lower_bound`
(kernels/kda_triton.py:226-282). `chunk_kda` (python/sglang/kernels/ops/attention/fla/
kda.py:1171-1211) then runs, in Triton: `l2norm_fwd` on q and k (after a contiguous copy of
each, as the backend hands over views of the packed convolution output), the gate with its
chunk-local cumsum and sigmoid beta in one kernel, the intra-chunk kernels, the inter-chunk
state kernel, which reads each sequence's state from the pool by `initial_state_indices` and
writes the final state back in place, and the output kernel; chunks of 64.

`chunk_indices` and `chunk_offsets` are left to `chunk_kda`, as the eager path does: it
derives them from `cu_seqlens` once and caches them on that tensor, so every layer of a step
reuses them. GLM-5.3-Flash's prefill runs inside SGLang's breakable CUDA graph by default up
to 8192 tokens (Kimi K3's is kept out of it: srt/arg_groups/cuda_graph_hook.py:183-192), with
the token count padded to a captured size and the sequences to 128; the kernels and their
arithmetic are the same, and this calls them eagerly with the case's exact sizes (see
shapes.md).

Slots: SGLang pads with index -1 and takes slot 0 as a slot like any other; every sequence here
names a slot from 1 up, so slot 0 stays as it was.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

ETUDE_NAME = "sglang/kda-chunk-triton"
ETUDE_STATE = "native"
ETUDE_NOTE = "SGLang 在 SM90 上的 KDA prefill：TritonKDAKernel.extend → chunk_kda（l2norm、门控 cumsum + beta、块内求解、块间状态原地写回池、输出，块长 64）"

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
        # n (h d) -> 1 n h d, views of the packed convolution output (kda_backend.py:1182-1184)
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
