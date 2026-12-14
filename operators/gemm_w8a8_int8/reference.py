"""Reference for gemm_w8a8_int8: the INT8 W8A8 dense GEMM as the engines define it.

y = (x_q @ weight.T) * x_scale * weight_scale, where x_q and x_scale are the per-token
symmetric int8 quantization of the bf16 activation (the quantization is part of
the operator, not of its input), the integer dot product is accumulated exactly, and the two
scales are applied to that sum -- not to its operands. Applying them to the operands first
would round every term to the working precision, which no kernel does.

The integer dot product always runs in fp64, whatever the activation's precision: fp64 holds
every partial sum of these shapes exactly (127 * 127 * 16384 < 2^31 < 2^53), so the reference
accumulates as exactly as an int32 kernel does. fp32 would not -- a sum reaches 2.6e8, past
the 2^24 where fp32 stops counting integers one by one.

Everything else runs in the accumulation precision the activation implies
(`promote_types(x.dtype, fp32)`): fp32 for a bf16 activation, fp64 when the golden runs on
fp64 inputs. That is deliberate and is where this operator's judgment comes from. int8 has
127 steps, so `round(x / scale)` sits close to its ties: between fp64 and fp32 a few hundred
values in a large case round the other way, each then off by 1/127 of its term, which a
cancelling dot product magnifies. Quantizing in fp32 here too -- holding the golden to the
kernels' own grid -- would break the judgment: with the fp64 truth and the same-precision
reference computing the same thing, the reference's error is identically zero and so is its
error count, so the standard's `<= 2x` count rule would reject every kernel that rounds
legitimately. Quantizing at `acc` keeps the two roles
apart: the fp64 golden is the dtype-agnostic truth, and the fp32 same-precision reference
flips as many ties as a kernel does (measured on H20, 2026-12-13: 131 and 2534 integers of
524288 and 16777216, against 112 and 1768 for a reciprocal-form GPU quantizer), so the
standard's ratios and counts have a denominator that means something.
"""

from __future__ import annotations

import torch
from torch import nn

EXACT = torch.float64  # the integer dot product, exact for every shape here
INT8_MAX = 127.0
SCALE_EPS = 1e-12


def quantize_activations(
    x: torch.Tensor, acc: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8 quantization: scale = amax / 127 for the row, values rounded
    to nearest and saturated. Returns the integers and the scale, shaped [rows, 1]. An
    all-zero row takes the floor scale and quantizes to zero.

    Computed in `acc`, the precision of the run: see this module's docstring. The row's amax
    is a maximum, not a sum, so it is the same in any order."""
    f = x.to(acc)
    scale = (f.abs().amax(dim=-1, keepdim=True) / INT8_MAX).clamp(min=SCALE_EPS)
    q = torch.round(f / scale).clamp(-INT8_MAX, INT8_MAX)
    return q, scale


class Model(nn.Module):
    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        acc = torch.promote_types(x.dtype, torch.float32)
        q, x_scale = quantize_activations(x, acc)
        y = q.to(EXACT) @ weight.to(EXACT).T  # exact: the operands are integers
        y = y.to(acc) * x_scale * weight_scale.to(acc).reshape(1, -1)
        return y.to(x.dtype)
