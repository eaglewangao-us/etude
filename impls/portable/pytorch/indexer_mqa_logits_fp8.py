"""indexer_mqa_logits_fp8 on a card without an FP8 MQA-logits kernel: dequantize and run bf16.

This is the path a BF16-only card has to take: the key cache is dequantized once, outside
timing, and every call still quantizes its queries to e4m3 on the ue8m0 grid -- the
operator's own semantics, paid on every call, and the scale it produces is what the gate
carries -- then multiplies in bf16 and accumulates in fp32. It is also etude's compute-bound
calibration baseline for this operator, so it declares bf16: the roofline divides by the
card's measured BF16 peak, which is the peak this code actually runs against
(impls.COMPUTE_FORMATS).

Folding each key's scale into its dequantized values loses nothing: the scale is a power of
two and an e4m3 value has three mantissa bits, so the product is exact in bf16. It is also
what a card without the kernel would do, saving one pass over the [rows, keys] matrix.

The loop over heads is this implementation's own. A fused kernel keeps the whole [rows, keys]
accumulator in registers and shared memory across all 32 heads; without one, each head's
scores land in HBM and are read back to be accumulated, which is most of why this path is
slow and is the honest cost of not having the kernel.

Only PyTorch, so it runs on every card etude knows, including the ones whose engines cannot
run the FP8 kernel at all.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "pytorch/dequantized bf16 MQA logits"
ETUDE_STATE = "emulated"
ETUDE_NOTE = (
    "纯 PyTorch 基线：键缓存在 etude_setup 里反量化成 bf16（不计时，scale 是 2 的幂、折进去无损），"
    "每次调用照算子语义把 query 量化成 e4m3，逐头 bf16 matmul、fp32 累加"
)
ETUDE_COMPUTE_FORMAT = "bf16"

E4M3_MAX = 448.0
SCALE_EPS = 1e-10


def _dequantize_keys(k: torch.Tensor, k_scale: torch.Tensor) -> torch.Tensor:
    """The key cache as bf16: e4m3 values times their own power-of-two scale, exactly."""
    return (k.to(torch.float32) * k_scale.to(torch.float32).reshape(-1, 1)).to(torch.bfloat16)


def _quantize_queries(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row per head, on the ue8m0 grid the engines' quantizer uses."""
    f = q.to(torch.float32)
    amax = f.abs().amax(dim=-1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2((amax / E4M3_MAX).clamp(min=SCALE_EPS))))
    v = (f / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return v, scale.squeeze(-1)


def _mm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """bf16 operands, fp32 result. A bf16 tensor core accumulates in fp32 anyway, and
    returning bf16 would round every head's scores before they are accumulated -- a loss no
    implementation has to take, and one SGLang does not take either (it asks torch.mm for an
    fp32 result in this same layer, python/sglang/srt/layers/attention/dsa/dsa_indexer.py:704).
    Older torch has no out_dtype; there the cast after the matmul is the best available.
    """
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except TypeError:
        return (a @ b).to(torch.float32)


class Model(nn.Module):
    def __init__(self, causal: int = 0) -> None:
        super().__init__()
        # Not read here: without the engine's two kernels there is one code path either way.
        self.causal = bool(int(causal))
        self.k_bf16: torch.Tensor | None = None

    def forward(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
    ) -> torch.Tensor:
        k_bf16 = self.k_bf16
        if k_bf16 is None or k_bf16.shape != k.shape:  # etude_setup, outside timing
            k_bf16 = _dequantize_keys(k, k_scale)
        rows, heads, dim = q.shape
        keys = k.shape[0]
        q8, q_scale = _quantize_queries(q)
        w = gate.to(torch.float32) * (heads**-0.5) * q_scale * (dim**-0.5)
        qb = q8.to(torch.bfloat16)
        kt = k_bf16.t()
        out = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        for h in range(heads):
            out.addcmul_(torch.relu(_mm_fp32(qb[:, h], kt)), w[:, h : h + 1])
        pos = torch.arange(keys, device=q.device).unsqueeze(0)
        valid = (pos >= ks.reshape(-1, 1)) & (pos < ke.reshape(-1, 1))
        return out.masked_fill_(~valid, float("-inf"))


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    model.k_bf16 = _dequantize_keys(inputs["k"], inputs["k_scale"])
