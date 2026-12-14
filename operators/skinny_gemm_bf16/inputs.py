"""Inputs for skinny_gemm_bf16: x [num_tokens, in_features], weight [out_features, in_features].

Generated on the CPU from a seeded torch.Generator, then moved to the device, so every
chip receives bit-identical inputs. Weights are scaled by in_features ** -0.5 so the
output stays near unit scale whatever the reduction length.
"""

from __future__ import annotations

import math

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")


def _pow2(shape: tuple[int, int], lo: int, hi: int, g: torch.Generator) -> torch.Tensor:
    """Exact powers of two 2^[lo, hi] with random sign."""
    exp = torch.randint(lo, hi + 1, shape, generator=g).to(torch.float32)
    sign = torch.randint(0, 2, shape, generator=g).to(torch.float32) * 2 - 1
    return sign * torch.exp2(exp)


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
        # Activation outliers: a few input channels much larger than the rest, the
        # pattern LLM activations show, so a few products dominate each sum; plus a few
        # whole tokens scaled up.
        x = torch.randn((t, k), generator=g)
        ch = torch.randperm(k, generator=g)[: max(1, k // 100)]
        x[:, ch] *= 64.0
        n_tok = max(1, t // 50) if t > 1 else 0
        if n_tok:
            x[torch.randperm(t, generator=g)[:n_tok]] *= 256.0
        w = torch.randn((n, k), generator=g) / math.sqrt(k)
    elif dist == "boundary":
        # Exact powers of two with random sign and 5% zeros in both operands; with 3+
        # tokens also one all-zero token and one token of tiny values (products far below
        # the rest, the small-value region of the standard).
        x = _pow2((t, k), -8, 8, g)
        x[torch.rand((t, k), generator=g) < 0.05] = 0.0
        shift = -round(math.log2(k) / 2)
        w = _pow2((n, k), shift - 8, shift, g)
        w[torch.rand((n, k), generator=g) < 0.05] = 0.0
        if t >= 3:  # keep at least one ordinary token, or the case measures nothing
            x[0] = 0.0
            x[1] = torch.randn(k, generator=g) * 1e-20
    else:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")
    return {
        "x": x.to(torch.bfloat16).to(device),
        "weight": w.to(torch.bfloat16).to(device),
    }
