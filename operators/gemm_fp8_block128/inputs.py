"""Inputs for gemm_fp8_block128: x [num_tokens, in_features] bf16, weight [out_features,
in_features] e4m3, weight_scale [ceil(out/128), ceil(in/128)] fp32.

Generated on the CPU from a seeded torch.Generator, then moved to the device, so every chip
receives bit-identical inputs. The weight is made the way a checkpoint is: draw the values
the layer would have, take each 128x128 block's amax for its scale, then quantize the block
to e4m3. So weight and weight_scale always agree, every block uses its own range, and the
values the operator reconstructs are the ones a quantizer would have produced.

Scales are ordinary fp32, not rounded to powers of two: SGLang runs the checkpoint's own
scales, and vLLM's UE8M0 requantization at load time is that implementation's doing, not
part of the input (operator.toml notes).
"""

from __future__ import annotations

import math

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")
BLOCK = 128
E4M3_MAX = 448.0
SCALE_EPS = 1e-10


def _pow2(shape: tuple[int, int], lo: int, hi: int, g: torch.Generator) -> torch.Tensor:
    """Exact powers of two 2^[lo, hi] with random sign."""
    exp = torch.randint(lo, hi + 1, shape, generator=g).to(torch.float32)
    sign = torch.randint(0, 2, shape, generator=g).to(torch.float32) * 2 - 1
    return sign * torch.exp2(exp)


def _quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a weight the way a checkpoint's producer does: one fp32 scale per 128x128
    block, scale = amax / 448, values cast saturating to e4m3. The last block of a row or
    column may be partial (out_features need not be a multiple of 128)."""
    n, k = w.shape
    nb, kb = math.ceil(n / BLOCK), math.ceil(k / BLOCK)
    pad = torch.zeros((nb * BLOCK, kb * BLOCK), dtype=torch.float32)
    pad[:n, :k] = w.to(torch.float32)
    blocks = pad.reshape(nb, BLOCK, kb, BLOCK)
    scale = (blocks.abs().amax(dim=(1, 3)) / E4M3_MAX).clamp(min=SCALE_EPS)
    q = (blocks / scale[:, None, :, None]).clamp(-E4M3_MAX, E4M3_MAX)
    return q.reshape(nb * BLOCK, kb * BLOCK)[:n, :k].to(torch.float8_e4m3fn), scale


def make_inputs(
    dims: dict,
    *,
    dist: str,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    t, k, n = int(dims["num_tokens"]), int(dims["in_features"]), int(dims["out_features"])
    g = generator
    if dist == "basic":
        x = torch.randn((t, k), generator=g)
        w = torch.randn((n, k), generator=g) / math.sqrt(k)
    elif dist == "outlier":
        # Activation outliers: a few input channels much larger than the rest, the pattern
        # LLM activations show, plus a few whole tokens scaled up. Here they also decide
        # what the quantization can resolve: one large channel sets its group's scale, so
        # the other 127 values in that group lose range. A few weight blocks are scaled up
        # the same way, the pattern that makes one block's scale far from its neighbours'.
        x = torch.randn((t, k), generator=g)
        ch = torch.randperm(k, generator=g)[: max(1, k // 100)]
        x[:, ch] *= 64.0
        n_tok = max(1, t // 50) if t > 1 else 0
        if n_tok:
            x[torch.randperm(t, generator=g)[:n_tok]] *= 256.0
        w = torch.randn((n, k), generator=g) / math.sqrt(k)
        nb, kb = math.ceil(n / BLOCK), math.ceil(k / BLOCK)
        hot = torch.rand((nb, kb), generator=g) < 0.1
        w *= torch.where(hot, 32.0, 1.0).repeat_interleave(BLOCK, 0).repeat_interleave(
            BLOCK, 1
        )[:n, :k]
    elif dist == "boundary":
        # Exact powers of two with random sign and 5% zeros in both operands: e4m3
        # holds them exactly, so the quantization adds no error at all and what is left is
        # the reduction's own. With 3+ tokens also one all-zero token (whose groups take the
        # floor scale, the only division by the epsilon) and one token of tiny values, whose
        # groups quantize just as well (the scale is per group) but whose products land far
        # below the rest of the output: the small-value region of the standard.
        x = _pow2((t, k), -8, 8, g)
        x[torch.rand((t, k), generator=g) < 0.05] = 0.0
        shift = -round(math.log2(k) / 2)
        w = _pow2((n, k), shift - 8, shift, g)
        w[torch.rand((n, k), generator=g) < 0.05] = 0.0
        if t >= 3:  # keep at least one ordinary token, or the case measures nothing
            x[0] = 0.0
            # Tiny but not below the quantizer's floor: at 2^-20 and under, amax / 448 falls
            # below SCALE_EPS, the scale is clamped to it, and the whole row quantizes to
            # zero -- a second copy of x[0], testing nothing. 2^-20 / 448 is 2.1e-9, twenty
            # times the floor, and the products still land 1e-6 of the output's scale.
            x[1] = _pow2((1, k), -20, -12, g)[0]
    else:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")
    weight, weight_scale = _quantize_weight(w)
    return {
        "x": x.to(torch.bfloat16).to(device),
        "weight": weight.to(device),
        "weight_scale": weight_scale.to(device),
    }

