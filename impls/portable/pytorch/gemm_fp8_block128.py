"""gemm_fp8_block128 on a card without an FP8 block-scaled GEMM: dequantize and run bf16.

This is the path a BF16-only card has to take with an FP8 checkpoint: the
weight is dequantized once, outside timing, and every call quantizes its activations per
token group of 128 — the operator's own semantics, paid on every call — then multiplies in
bf16. It is also etude's compute-bound calibration baseline for this operator, so it
declares bf16: the roofline divides by the card's measured BF16 peak, which is the peak this
code actually runs against (impls.COMPUTE_FORMATS).

Only PyTorch, so it runs on every card etude knows, including the ones whose engines cannot
run the FP8 kernel at all.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "pytorch/dequantized bf16 matmul"
ETUDE_STATE = "emulated"
ETUDE_NOTE = "纯 PyTorch 基线：权重在 etude_setup 里反量化成 bf16（不计时），每次调用照算子语义做激活的按 token 128 组量化，再走 bf16 matmul"
ETUDE_COMPUTE_FORMAT = "bf16"

BLOCK = 128
E4M3_MAX = 448.0
SCALE_EPS = 1e-10


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight_bf16: torch.Tensor | None = None

    def prepare(self, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
        """The weight the matmul runs on: e4m3 values times their 128x128 block scale. A
        merged projection's out_features need not be a multiple of 128, so the last block of
        a row or column may be partial."""
        n, k = weight.shape
        s = weight_scale.to(torch.float32)
        s = s.repeat_interleave(BLOCK, dim=0).repeat_interleave(BLOCK, dim=1)[:n, :k]
        return (weight.to(torch.float32) * s).to(torch.bfloat16)

    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        w = self.weight_bf16
        if w is None or w.shape != weight.shape:  # etude_setup does this outside timing
            w = self.prepare(weight, weight_scale)
        m, k = x.shape
        g = x.reshape(m, k // BLOCK, BLOCK).to(torch.float32)
        scale = (g.abs().amax(dim=-1, keepdim=True) / E4M3_MAX).clamp(min=SCALE_EPS)
        q = (g / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        xq = (q.to(torch.float32) * scale).reshape(m, k).to(torch.bfloat16)
        return xq @ w.T


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    model.weight_bf16 = model.prepare(inputs["weight"], inputs["weight_scale"])
