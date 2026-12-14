"""Inputs for rms_norm_bf16.

Generated on the CPU from a seeded torch.Generator, then moved to the device, so every
chip receives bit-identical inputs.
"""

from __future__ import annotations

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")


def make_inputs(
    dims: dict,
    *,
    dist: str,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    t, h = int(dims["num_tokens"]), int(dims["hidden_size"])
    g = generator
    if dist == "basic":
        x = torch.randn((t, h), generator=g)
    elif dist == "outlier":
        # Activation outliers: a few hidden channels much larger than the rest
        # (they dominate the mean square), plus a few whole tokens scaled up.
        x = torch.randn((t, h), generator=g)
        n_ch = max(1, h // 100)
        ch = torch.randperm(h, generator=g)[:n_ch]
        x[:, ch] *= 64.0
        n_tok = max(1, t // 50) if t > 1 else 0
        if n_tok:
            tok = torch.randperm(t, generator=g)[:n_tok]
            x[tok] *= 256.0
    elif dist == "boundary":
        # Exact powers of two with random sign, 5% zeros; with 3+ tokens also one all-zero token (eps alone
        # sets the scale) and one token of tiny values (mean square underflows in bf16).
        exp = torch.randint(-8, 9, (t, h), generator=g).to(torch.float32)
        sign = torch.randint(0, 2, (t, h), generator=g).to(torch.float32) * 2 - 1
        x = sign * torch.exp2(exp)
        x[torch.rand((t, h), generator=g) < 0.05] = 0.0
        if t >= 3:  # keep at least one ordinary token, or the case measures nothing
            x[0] = 0.0
            x[1] = torch.randn(h, generator=g) * 1e-20
    else:
        raise ValueError(
            f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}"
        )
    weight = 1.0 + 0.1 * torch.randn(h, generator=g)
    return {
        "x": x.to(torch.bfloat16).to(device),
        "weight": weight.to(torch.bfloat16).to(device),
    }
