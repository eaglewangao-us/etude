"""fused_recurrent_kda_bf16 the way SGLang runs it on Hopper.

Read from SGLang v1.0.0. A KDA layer's decode step is one JIT CUDA kernel,
`kda_fused_decode`: the short convolution update, the decay gate, beta, the L2 normalisation
of q and k, the delta-rule recurrence and the sigmoid-gated output RMSNorm in a single launch,
with the convolution and recurrent states updated in place
(python/sglang/srt/layers/attention/linear/kda_backend.py:577-609;
python/sglang/kernels/ops/attention/kda_fused_decode.py:43-110;
kernels/jit/csrc/attention/kda_fused_decode.cuh). This calls it with the same arguments the
backend passes, and the same static inputs the model stashes for it: the convolution weight
transposed and split per q / k / v segment, a dense fp32 convolution bias, and the output
norm's fp32 weight and eps (python/sglang/srt/models/glm5_next.py:606-648).

The kernel is taken when `covered()` accepts the shapes and dtypes (heads in {3, 6, 8, 12, 16},
head_dim 128, width 4, bf16 activations and convolution state, fp32 recurrent state, int32
indices) and the padded decode token count is below `2048 / heads` on SM90
(`_KDA_FUSED_DECODE_MAX_BLOCKS_SM90`, glm5_next.py:149-152, 647-651, 729-735). Above that
SGLang falls back to a Triton chain; the shape set's tiers (B <= 64 at 8 or 6 heads) stay below
the bound in every case, so that fallback is not written here - it would be measuring a path
none of the official deployments reaches at these batch sizes. A shape that did exceed the
bound fails loudly rather than being measured on the wrong path.

The JIT kernel compiles on its first call; etude's warm-up runs before timing. The static
buffers are built in `etude_setup`, outside timing, as the model builds them once after
loading its weights; forward only reads them.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sglang.kernels.ops.attention import kda_fused_decode

ETUDE_NAME = "sglang/kda_fused_decode"
ETUDE_STATE = "native"
ETUDE_NOTE = "SGLang 的 KDA decode 融合核 KdaFusedDecodeKernel：卷积更新、门控、beta、L2 归一化、递推、带门 RMSNorm 一个 kernel 做完"

LOWER_BOUND = -5.0  # linear_attn_config.gate_lower_bound, both models
NORM_EPS = 1e-5
MAX_BLOCKS_SM90 = 2048  # _KDA_FUSED_DECODE_MAX_BLOCKS_SM90


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)
        self.static: tuple | None = None

    def prepare(self, conv_weight: torch.Tensor, onorm_weight: torch.Tensor) -> None:
        """The per-layer buffers the model prepares once after loading its weights
        (glm5_next.py:606-648): the convolution weight transposed and split per segment, a
        dense fp32 bias, the output norm's fp32 weight."""
        seg = self.h * self.d
        wt = conv_weight.t()  # [width, 3 * seg]
        self.static = (
            wt[:, :seg].contiguous(),
            wt[:, seg : 2 * seg].contiguous(),
            wt[:, 2 * seg :].contiguous(),
            torch.zeros(3 * seg, dtype=torch.float32, device=conv_weight.device),
            onorm_weight.float().contiguous(),
        )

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
        n = mixed_qkv.shape[0]
        if n >= MAX_BLOCKS_SM90 // self.h:
            raise RuntimeError(
                f"{n} decode tokens at {self.h} heads is at or above SGLang's SM90 bound "
                f"({MAX_BLOCKS_SM90 // self.h}), where it leaves the fused kernel for a "
                "Triton chain; no shape of this operator reaches it, so that path is not "
                "implemented here"
            )
        if self.static is None:
            raise RuntimeError("etude_setup has not built the static buffers")
        w_q_t, w_k_t, w_v_t, conv_bias, onorm_w = self.static
        idx = state_indices  # int32, the slot of each request in both pools
        if not kda_fused_decode.covered(
            mixed_qkv, g_raw, b_raw, conv_state, ssm_state, idx, onorm_gate
        ):
            raise RuntimeError(
                "SGLang's covered() rejects these shapes or dtypes, so the engine would take "
                "its Triton chain here; see the note above"
            )
        out = kda_fused_decode.kda_fused_decode(
            mixed_qkv,
            g_raw,
            b_raw,
            conv_state,
            w_q_t,
            w_k_t,
            w_v_t,
            conv_bias,
            a_log,
            dt_bias,
            onorm_gate,
            onorm_w,
            ssm_state,
            idx,
            scale=self.d**-0.5,
            onorm_eps=NORM_EPS,
            lower_bound=LOWER_BOUND,
        )
        return out.reshape(n, self.h, self.d)  # the kernel hands back [1, n, h, d]


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    """Build the static buffers from this case's weights, outside timing."""
    model.prepare(inputs["conv_weight"], inputs["onorm_weight"])
