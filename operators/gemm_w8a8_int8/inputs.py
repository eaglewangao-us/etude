"""Inputs for gemm_w8a8_int8: x [num_tokens, in_features] bf16, weight [out_features,
in_features] int8, weight_scale [out_features, 1] fp32.

Generated on the CPU from a seeded torch.Generator, then moved to the device, so every chip
receives bit-identical inputs. The weight is made the way a checkpoint is: draw the values the
layer would have, take each output channel's amax for its scale, then round the channel to
int8. So weight and weight_scale always agree, every channel uses its own range, and the
values the operator reconstructs are the ones a quantizer would have produced.

The scale's shape is the checkpoint's: compressed-tensors `strategy: channel` stores one fp32
per output channel as [out_features, 1], which is what the engines' schemes create.

The three distributions are synthetic, and the outlier one is harsher than a real W8A8
deployment: it scales 1% of activation channels by 64 and 2% of tokens by 256. A kernel that fails only on this distribution is reported as failing it, not as
failing the deployment.
"""

from __future__ import annotations

import math

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")
INT8_MAX = 127.0
SCALE_EPS = 1e-12


def _int_steps(
    shape: tuple[int, int], lo: int, hi: int, g: torch.Generator, *, zeros: float = 0.05
) -> torch.Tensor:
    """Values a symmetric int8 quantizer reproduces exactly: integers in [-127, 127] times a
    power-of-two step, one step per row (the row is what both scales are per: per token for the
    activation, per output channel for the weight), with one entry of each row forced to +-127
    so that amax / 127 is exactly the step. A power of two divided by a power of two is not
    enough here: unlike e4m3, int8 holds 127 steps, so 2^j / (amax / 127) is an integer only
    when the values are already integer multiples of the step."""
    rows, cols = shape
    q = torch.randint(-127, 128, shape, generator=g).to(torch.float32)
    if zeros:
        q[torch.rand(shape, generator=g) < zeros] = 0.0
    col = torch.randint(0, cols, (rows,), generator=g)
    sign = torch.randint(0, 2, (rows,), generator=g).to(torch.float32) * 2 - 1
    q[torch.arange(rows), col] = 127.0 * sign  # after the zeros, or the step would shift
    exp = torch.randint(lo, hi + 1, (rows, 1), generator=g).to(torch.float32)
    return q * torch.exp2(exp)


def _quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a weight the way a checkpoint's producer does: one fp32 scale per output
    channel, scale = amax / 127, values rounded to nearest and saturated to [-127, 127]."""
    f = w.to(torch.float32)
    scale = (f.abs().amax(dim=-1, keepdim=True) / INT8_MAX).clamp(min=SCALE_EPS)
    q = torch.round(f / scale).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    return q, scale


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
        # The format's known weak spot, and the reason W8A8 checkpoints carry smoothing: an
        # activation outlier channel is systematic down the whole token, but the scale is per
        # token, so one large channel costs every other value in that token range -- 127 steps
        # for the whole row, not for a group of 128 as in the FP8 block-scaled operator. A few
        # weight channels are scaled up too; those the per-channel weight scale does absorb.
        x = torch.randn((t, k), generator=g)
        ch = torch.randperm(k, generator=g)[: max(1, k // 100)]
        x[:, ch] *= 64.0
        n_tok = max(1, t // 50) if t > 1 else 0
        if n_tok:
            x[torch.randperm(t, generator=g)[:n_tok]] *= 256.0
        w = torch.randn((n, k), generator=g) / math.sqrt(k)
        hot = torch.randperm(n, generator=g)[: max(1, n // 10)]
        w[hot] *= 32.0
    elif dist == "boundary":
        # Both sides exactly on the quantizer's grid, with 5% zeros: the quantization adds no
        # error at all, so what is left is the reduction's own and the output's rounding to
        # bf16. With 3+ tokens also one all-zero token (the only row whose scale takes the
        # floor, the one division by the epsilon) and one token of tiny values, which the
        # per-token scale resolves just as well but whose products land far below the rest of
        # the output: the small-value region of the standard.
        x = _int_steps((t, k), -8, 8, g)
        shift = -round(math.log2(k) / 2)
        w = _int_steps((n, k), shift - 6, shift, g)
        if t >= 3:  # keep at least one ordinary token, or the case measures nothing
            x[0] = 0.0
            # Tiny but not below the quantizer's floor: at 2^-70 the scale amax / 127 falls
            # below SCALE_EPS, is clamped to it, and the whole row quantizes to zero -- a
            # second copy of x[0], testing nothing, and a row a kernel with a smaller floor
            # would get right while the reference got it wrong. 2^-20 clears every floor.
            x[1] = _int_steps((1, k), -20, -20, g)[0]
    else:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")
    weight, weight_scale = _quantize_weight(w)
    return {
        "x": x.to(torch.bfloat16).to(device),
        "weight": weight.to(device),
        "weight_scale": weight_scale.to(device),
    }
