"""FP8 block-scaled dense GEMM reference implementation. Pure PyTorch.

The weight arrives as the checkpoint stores it: e4m3 values plus one fp32 scale per 128x128
block. The activations arrive in bf16 and are quantized here, per token in groups of 128
along the reduction, because that is where the deployments do it and it is paid on every
call. The output is bf16.

**The scales are applied to each block's dot product, not to its operands.** That is what
the format means and what the kernels do: for every 128-wide slice of the reduction, the
e4m3 values are multiplied and summed, and that sum is multiplied by the activation's scale
for the slice and the weight block's own scale. Dequantizing the operands first instead
would round every one of them to the working precision before the sum, and where the sum
cancels that rounding decides the result: on H20-3e it moved the maximum relative error of
the reference itself to a hundred times a kernel's.

Accumulation dtype is promote_types(x.dtype, float32): bf16 activations accumulate in fp32
(the same-precision reference), float64 inputs stay in float64 end to end (the golden run).
The activation quantization happens in both: it is part of what the operator computes, so a
golden without it would be a different operator, and a same-precision reference without it
would hold implementations to an error a hundred times smaller than the operator's own.
"""

from __future__ import annotations

import torch
import torch.nn as nn

BLOCK = 128
E4M3_MAX = 448.0
# The smallest scale the upstream quantizers allow, so an all-zero group does not divide by
# zero (vLLM per_token_group_quant.cu, SGLang per_token_group_quant).
SCALE_EPS = 1e-10


def quantize_activations(x: torch.Tensor, acc: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """x [num_tokens, in_features] -> (e4m3 values, scales [num_tokens, in_features/128]),
    one scale per token per group of 128: scale = amax / 448, the cast saturating at 448.

    Computed in `acc`: fp32 for a bf16 activation, fp64 when the golden runs on fp64 inputs.
    In fp64 the quotient lands on the other side of an e4m3 rounding boundary for a few
    values in every large case, and an element that rounds the other way is 12.5% away --
    which is the point. Quantizing in fp32 here too would hold the golden to the kernels' own
    grid, leaving the same-precision reference with no error of its own to measure them
    against. The fp64 golden is the dtype-agnostic truth and the fp32 same-precision
    reference carries the cost of the working precision. This operator is judged against the baseline ruler rather than that
    reference (operator.toml), because tensor-core accumulation is the gap it cannot follow,
    but the golden is the same either way."""
    m, k = x.shape
    g = x.reshape(m, k // BLOCK, BLOCK).to(acc)
    scale = (g.abs().amax(dim=-1, keepdim=True) / E4M3_MAX).clamp(min=SCALE_EPS)
    q = (g / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q.reshape(m, k), scale.reshape(m, k // BLOCK).to(acc)


class Model(nn.Module):
    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        acc = torch.promote_types(x.dtype, torch.float32)
        m, k = x.shape
        n = weight.shape[0]
        q, x_scale = quantize_activations(x, acc)
        # e4m3 -> acc is exact, and only one slice of the weight is upcast at a time: the
        # whole of it in fp64 is a gigabyte for the widest shapes
        ws = weight_scale.to(acc).repeat_interleave(BLOCK, dim=0)[:n]
        y = torch.zeros((m, n), dtype=acc, device=x.device)
        for j in range(k // BLOCK):
            s = slice(j * BLOCK, (j + 1) * BLOCK)
            y += (q[:, s].to(acc) @ weight[:, s].to(acc).T) * x_scale[:, j : j + 1] * ws[:, j]
        return y.to(x.dtype)  # bf16, or float64 in the golden run
