"""gemm_w8a8_int8 in PyTorch alone: per-token quantization, then torch._int_mm.

Quantizes the activation per token as the operator defines, multiplies the int8 operands with
torch._int_mm (int32 accumulation), then applies the two scales to the integer sums. The
arithmetic is int8, so it declares int8 and the roofline divides by the card's measured INT8
peak. The weight is transposed once in etude_setup, outside timing.

On H20-3e (2026-12-13) its quantization differs from the fp64 golden in 112 of 524288
integers, the fp32 CPU reference in 131.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "pytorch/_int_mm"
ETUDE_STATE = "native"
ETUDE_NOTE = "纯 PyTorch 基线：按 token 量化成 int8 后走 torch._int_mm（int32 累加），scale 乘在整数和上；权重的转置在 etude_setup 里做，不计时"
ETUDE_COMPUTE_FORMAT = "int8"

INT8_MAX = 127.0
SCALE_EPS = 1e-12


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight_t: torch.Tensor | None = None

    def prepare(self, weight: torch.Tensor) -> torch.Tensor:
        """[K, N] int8, contiguous: what the integer matmul takes as its right operand."""
        return weight.t().contiguous()

    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        wt = self.weight_t
        if wt is None or wt.shape != (weight.shape[1], weight.shape[0]):
            wt = self.prepare(weight)  # etude_setup does this outside timing
        f = x.to(torch.float32)
        scale = (f.abs().amax(dim=-1, keepdim=True) / INT8_MAX).clamp(min=SCALE_EPS)
        q = torch.round(f / scale).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
        acc = torch._int_mm(q, wt)  # int32 [num_tokens, out_features]
        y = acc.to(torch.float32) * scale * weight_scale.to(torch.float32).reshape(1, -1)
        return y.to(x.dtype)


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    model.weight_t = model.prepare(inputs["weight"])
