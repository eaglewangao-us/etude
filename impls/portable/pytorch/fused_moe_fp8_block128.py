"""fused_moe_fp8_block128 on a card without an FP8 block-scaled GEMM: dequantize and run bf16.

This is the path a BF16-only card has to take with an FP8 checkpoint: the expert bank is
dequantized once, outside timing, and every call quantizes its activations per token group
of 128 — the operator's own semantics, paid on every call, twice here because SwiGLU's
output is quantized again before the second GEMM — then multiplies in bf16. It is also
etude's compute-bound calibration baseline for this operator, so it declares bf16: the
roofline divides by the card's measured BF16 peak, which is the peak this code actually runs
against (impls.COMPUTE_FORMATS).

Only PyTorch, so it runs on every card etude knows, including the ones whose engines cannot
run the FP8 kernel at all.

The rows of each expert are gathered and run as one matmul, which is what a grouped kernel
does with them; the loop over experts is this implementation's own, and a card that has no
grouped GEMM has no better way.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "pytorch/dequantized bf16 grouped matmul"
ETUDE_STATE = "emulated"
ETUDE_NOTE = "纯 PyTorch 基线：专家库在 etude_setup 里反量化成 bf16（不计时），每次调用照算子语义做两次按 token 128 组的激活量化，中间走 bf16 matmul"
ETUDE_COMPUTE_FORMAT = "bf16"

BLOCK = 128
E4M3_MAX = 448.0
SCALE_EPS = 1e-10


def _dequantize(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """One expert bank: e4m3 values times their 128x128 block scale, in bf16."""
    _, n, k = weight.shape
    s = scale.to(torch.float32)
    s = s.repeat_interleave(BLOCK, dim=1).repeat_interleave(BLOCK, dim=2)[:, :n, :k]
    return (weight.to(torch.float32) * s).to(torch.bfloat16)


def _requantize_rows(a: torch.Tensor) -> torch.Tensor:
    """The operator's activation quantization, carried through as bf16 values: per row, per
    group of 128, scale = amax / 448, saturating. The error it costs is the operator's own
    and is paid on every call; the multiply that follows is this card's bf16 one."""
    rows, k = a.shape
    g = a.reshape(rows, k // BLOCK, BLOCK).to(torch.float32)
    scale = (g.abs().amax(dim=-1, keepdim=True) / E4M3_MAX).clamp(min=SCALE_EPS)
    q = (g / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return (q.to(torch.float32) * scale).reshape(rows, k).to(torch.bfloat16)


class Model(nn.Module):
    def __init__(self, swiglu_limit: float | None = None) -> None:
        super().__init__()
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        self.w13_bf16: torch.Tensor | None = None
        self.w2_bf16: torch.Tensor | None = None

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
        w13_bf16, w2_bf16 = self.w13_bf16, self.w2_bf16
        if w13_bf16 is None or w13_bf16.shape != w13.shape:  # etude_setup, outside timing
            w13_bf16 = _dequantize(w13, w13_scale)
            w2_bf16 = _dequantize(w2, w2_scale)
        assert w2_bf16 is not None
        xq = _requantize_rows(x)
        y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for e in range(w13.shape[0]):
            rows, slot = (topk_ids == e).nonzero(as_tuple=True)
            if rows.numel() == 0:  # an expert no row chose this call
                continue
            act = self.activation(xq[rows] @ w13_bf16[e].T)
            out = _requantize_rows(act) @ w2_bf16[e].T
            y.index_add_(
                0, rows, out.to(torch.float32) * topk_weights[rows, slot].unsqueeze(1)
            )
        return y.to(torch.bfloat16)


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    model.w13_bf16 = _dequantize(inputs["w13"], inputs["w13_scale"])
    model.w2_bf16 = _dequantize(inputs["w2"], inputs["w2_scale"])
