"""The sparse-attention indexer's MQA logits. Pure PyTorch reference implementation.

One call is the scoring half of one indexer layer, the unit both engines expose: the
indexer's queries and per-head gates arrive already projected, and the call scores every
query row against every key of its range. Selecting the top-k of these logits is the next
call and a separate operator; the projections that produced q and the gates are GEMMs
already here (gemm_bf16, gemm_fp8_block128, skinny_gemm_bf16).

Per query row t and key s, over the H heads:

    logits[t, s] = ( sum_h relu(q8[t, h] . k8[s]) * w[t, h] ) * k_scale[s]

and -inf outside [ks[t], ke[t]). The relu is per head, on the raw dot product, before the
gate weights it: a head whose query points away from a key scores zero for it instead of a
negative. The sum over heads is still signed, because the gate is the raw output of a linear
projection with no activation on it, so a head with a positive score and a negative gate
subtracts. One scale per key covers every head, so it multiplies the finished sum instead of
each term.

`gate` arrives as the gate projection leaves it. What the engines hand the kernel is that
gate times H**-0.5, times the query row's own quantization scale, times the softmax scale
D**-0.5; the folding is inside this call because the query's quantization is. Its scale rides
in the gate rather than on the quantized values, so the kernel's reduction stays on the pure
fp8 integer grid and the scaling is one multiply per head per row.

**The scales are powers of two, and that is this operator's definition, not an
implementation's choice.** Both engines quantize the indexer's queries and keys with
`scale_fmt = "ue8m0"`, pinned in their model code rather than read from the checkpoint
(SGLang python/sglang/srt/models/deepseek_v2.py:2195 and srt/configs/model_config.py:2075;
vLLM's Indexer in vllm/model_executor/models/deepseek_v2.py). This is the opposite of
gemm_fp8_block128, where one engine's rounding of checkpoint scales to powers of two is its
own doing and is judged as error.

The keys arrive as the indexer's cache stores them: e4m3 values with one fp32 scale per key,
the quantization group being the head vector itself (128). A cache is state, not an
activation, so the operator takes it as stored, the way the MoE operator takes its expert
bank.

Accumulation dtype is promote_types(q.dtype, float32): bf16 queries accumulate in fp32 and
the logits come back fp32, as the engines return them; float64 queries stay in float64 end
to end, which is the golden run.
"""

from __future__ import annotations

import torch
import torch.nn as nn

E4M3_MAX = 448.0
# The smallest scale the upstream quantizers allow, so an all-zero head does not divide by
# zero.
SCALE_EPS = 1e-10


def ue8m0_scale(amax: torch.Tensor, acc: torch.dtype) -> torch.Tensor:
    """The power-of-two scale `scale_fmt = "ue8m0"` quantizers use: 2**ceil(log2(amax/448)).

    Rounded up, so dividing by it never leaves a value above 448 and the cast saturates
    nothing that the exact scale would have kept.
    """
    s = (amax.to(acc) / E4M3_MAX).clamp(min=SCALE_EPS)
    return torch.exp2(torch.ceil(torch.log2(s)))


def quantize_heads(q: torch.Tensor, acc: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """q [rows, H, D] -> (e4m3 values, scales [rows, H]), one ue8m0 scale per row per head.

    Computed in `acc`: fp32 for bf16 queries, fp64 when the golden runs on fp64 inputs.
    Quantizing the golden in fp32 too would hold it to the kernels' own grid and leave the
    same-precision reference with no error of its own to measure them against.
    """
    g = q.to(acc)
    scale = ue8m0_scale(g.abs().amax(dim=-1, keepdim=True), acc)
    v = (g / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return v, scale.squeeze(-1)


class Model(nn.Module):
    """`causal` says whether this call is a prefill chunk or a decode step. The reference does
    not read it -- it takes every row's range from `ks` and `ke` -- but an implementation
    needs it: an engine has one kernel for a ragged prefill chunk and another for a paged
    decode step, and which one a call is cannot be read off the data, because the boundary
    distribution rewrites some rows' ranges."""

    def __init__(self, causal: int = 0) -> None:
        super().__init__()
        self.causal = bool(int(causal))

    def forward(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
    ) -> torch.Tensor:
        acc = torch.promote_types(q.dtype, torch.float32)
        rows, heads, dim = q.shape
        keys = k.shape[0]
        q8, q_scale = quantize_heads(q, acc)
        # What the kernel is handed as the per-head gate: the head-gate scale, the row's own
        # quantization scale and the softmax scale, all folded in, as both engines fold them.
        w = gate.to(acc) * (heads ** -0.5) * q_scale * (dim ** -0.5)
        kt = k.to(acc).reshape(keys, dim).t()
        out = torch.zeros((rows, keys), dtype=acc, device=q.device)
        # Head by head, so the [rows, keys] intermediate is the only large one.
        for h in range(heads):
            out.addcmul_(torch.relu(q8[:, h].to(acc) @ kt), w[:, h : h + 1])
        out *= k_scale.to(acc).reshape(1, keys)
        pos = torch.arange(keys, device=q.device).unsqueeze(0)
        valid = (pos >= ks.reshape(-1, 1)) & (pos < ke.reshape(-1, 1))
        # -inf, not zero: zero is a logit this operator can produce (the gate is signed, so
        # the sum over heads reaches both signs), and the top-k that reads these logits next
        # must be able to tell a position it may not select from one that merely scored zero.
        # It is also the engines' own sentinel -- `clean_logits=True` fills the invalid
        # positions of a prefill chunk's matrix with -inf.
        return out.masked_fill_(~valid, float("-inf"))  # fp32, or float64 in the golden run
