"""Fused MoE with FP8 block-scaled expert weights. Pure PyTorch reference implementation.

One call is the routed-expert computation of one MoE layer, the unit the engines expose:
the routing decision arrives already made (`topk_ids`, `topk_weights`), and the call turns
it into the layer's output. The gate GEMM that produced the routing, the shared expert and
any expert-parallel all-to-all are outside it (operator.toml, shapes.md).

The expert weights arrive as the checkpoint stores them: e4m3 values plus one fp32 scale per
128x128 block, a bank of them with the expert as the first dimension. Neither engine
touches that bank at load time on SM90, so the operator takes it as it is stored.

Inside, per expert: the rows routed to it are quantized per token in groups of 128, a block
-scaled GEMM gives gate and up, SwiGLU combines them, the result is quantized the same way,
a second block-scaled GEMM brings it back to the hidden size, and the rows are added into
the output scaled by their routing weight. The two quantizations are paid on every call, so
they are inside the operator and timed with it.

**The scales multiply each block's dot product, not its operands**, as in gemm_fp8_block128:
for every 128-wide slice of the reduction the e4m3 values are multiplied and summed, and
that sum is scaled by the row's scale for the slice and the weight block's own scale.
Dequantizing the operands first would round each of them before the sum, which where a sum
cancels decides the result.

Accumulation dtype is promote_types(x.dtype, float32): bf16 activations accumulate in fp32
(the same-precision reference), float64 inputs stay in float64 end to end (the golden run).

A routing id below zero names no expert: expert-parallel deployments pad the unused slots of
a row that way, and those pairs are skipped. Expert ids are bank slots, so an id this bank
does not hold is skipped too, which is the same thing for a card holding a slice of them.
"""

from __future__ import annotations

import torch
import torch.nn as nn

BLOCK = 128
E4M3_MAX = 448.0
# The smallest scale the upstream quantizers allow, so an all-zero group does not divide by
# zero (vLLM per_token_group_quant.cu, SGLang per_token_group_quant).
SCALE_EPS = 1e-10


def quantize_rows(x: torch.Tensor, acc: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """x [rows, features] -> (e4m3 values, scales [rows, features/128]), one scale per row
    per group of 128: scale = amax / 448, the cast saturating at 448.

    Computed in `acc`: fp32 for a bf16 activation, fp64 when the golden runs on fp64 inputs.
    Quantizing the golden in fp32 too would hold it to the kernels' own grid and leave the
    same-precision reference with no error of its own to measure them against.
    """
    m, k = x.shape
    g = x.reshape(m, k // BLOCK, BLOCK).to(acc)
    scale = (g.abs().amax(dim=-1, keepdim=True) / E4M3_MAX).clamp(min=SCALE_EPS)
    q = (g / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q.reshape(m, k), scale.reshape(m, k // BLOCK).to(acc)


def block_scaled_gemm(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    acc: torch.dtype,
) -> torch.Tensor:
    """[rows, k] e4m3 with [rows, k/128] scales against one expert's [n, k] e4m3 weight with
    its [n/128, k/128] block scales -> [rows, n] in `acc`.

    One 128-wide slice of the reduction at a time: e4m3 -> acc is exact, and only that slice
    of the weight is upcast, so the bank stays in its stored precision (a whole expert in
    fp64 is tens of megabytes, a bank of 256 is tens of gigabytes).
    """
    rows, k = q.shape
    n = weight.shape[0]
    ws = weight_scale.to(acc).repeat_interleave(BLOCK, dim=0)[:n]
    out = torch.zeros((rows, n), dtype=acc, device=q.device)
    for j in range(k // BLOCK):
        s = slice(j * BLOCK, (j + 1) * BLOCK)
        out += (q[:, s].to(acc) @ weight[:, s].to(acc).T) * q_scale[:, j : j + 1] * ws[:, j]
    return out


class Model(nn.Module):
    """`swiglu_limit` clamps the activation's two halves before they are combined, as
    GLM-5.3-Flash's config asks (`swiglu_limit: 10.0`); GLM-5.3 sets none and gets the plain
    SwiGLU. gate is clamped from above only, up from both sides, and the product is
    gate * sigmoid(gate) * up."""

    def __init__(self, swiglu_limit: float | None = None) -> None:
        super().__init__()
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)

    def activation(self, g: torch.Tensor) -> torch.Tensor:
        d = g.shape[-1] // 2
        gate, up = g[:, :d], g[:, d:]
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return gate * torch.sigmoid(gate) * up

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
    ) -> torch.Tensor:
        acc = torch.promote_types(x.dtype, torch.float32)
        tokens, hidden = x.shape
        experts = w13.shape[0]
        q, q_scale = quantize_rows(x, acc)
        y = torch.zeros((tokens, hidden), dtype=acc, device=x.device)
        for e in range(experts):
            rows, slot = (topk_ids == e).nonzero(as_tuple=True)
            if rows.numel() == 0:  # an expert no row chose this call: nothing is read
                continue
            gate_up = block_scaled_gemm(q[rows], q_scale[rows], w13[e], w13_scale[e], acc)
            act = self.activation(gate_up)
            act_q, act_scale = quantize_rows(act, acc)
            out = block_scaled_gemm(act_q, act_scale, w2[e], w2_scale[e], acc)
            y.index_add_(0, rows, out * topk_weights[rows, slot].to(acc).unsqueeze(1))
        return y.to(x.dtype)  # bf16, or float64 in the golden run
