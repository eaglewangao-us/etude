"""Inputs for fused_recurrent_kda_bf16, one decode token per request.

The two states sit in pools of B + 1 slots, as a serving engine keeps them: request i uses
slot i + 1, named by `state_indices`, and slot 0 is the null slot vLLM reserves (its kernels
treat a slot index <= 0 as padding and skip it). The null slot holds random values like the
others: a kernel that read it would get a wrong answer, and one that wrote it fails the
unwritten-slot check.

Generated on the CPU from a seeded torch.Generator, then moved to the device, so every chip
receives bit-identical inputs. Dtypes are the engines' own: bf16 activations and gate inputs,
bf16 convolution state, fp32 recurrent state, fp32 convolution weight / A_log / dt_bias
(shapes.md records where each comes from).

Scales: q and k are L2-normalised inside the operator, so their scale does not matter; what
does is the gate (it decides the decay between exp(-5) and 1), beta, and the recurrent state's
magnitude against v. The state is drawn so that the output lands near unit scale, which is
what a served step holds: the state is a decayed sum of outer products of unit-norm k with
O(1) v. This is our own choice, not read from a profile of a running model.
"""

from __future__ import annotations

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")


def _pow2(shape: tuple[int, ...], lo: int, hi: int, g: torch.Generator) -> torch.Tensor:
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
    b = int(dims["num_tokens"])
    h, d = int(dims["num_heads"]), int(dims["head_dim"])
    w = int(dims.get("conv_width", 4))
    cd = 3 * h * d  # the convolution's channels: q | k | v
    s = b + 1  # pool slots: the null slot 0, then one per request
    g = generator

    if dist == "basic":
        mixed_qkv = torch.randn((b, cd), generator=g)
        conv_state = torch.randn((s, w - 1, cd), generator=g)
        ssm_state = torch.randn((s, h, d, d), generator=g) * 0.5
        g_raw = torch.randn((b, h * d), generator=g) * 2.0
        b_raw = torch.randn((b, h), generator=g)
        onorm_gate = torch.randn((b, h * d), generator=g)
    elif dist == "outlier":
        # Activation outliers: a few channels much larger than the rest, the pattern LLM
        # activations show. The gate gets saturating values too, so part of the batch decays
        # at exp(-5) and part barely decays at all.
        mixed_qkv = torch.randn((b, cd), generator=g)
        ch = torch.randperm(cd, generator=g)[: max(1, cd // 100)]
        mixed_qkv[:, ch] *= 64.0
        conv_state = torch.randn((s, w - 1, cd), generator=g)
        conv_state[:, :, ch] *= 64.0
        ssm_state = torch.randn((s, h, d, d), generator=g) * 0.5
        hd = torch.randperm(h * d, generator=g)[: max(1, h * d // 50)]
        ssm_state.reshape(s, h * d, d)[:, hd] *= 32.0
        g_raw = torch.randn((b, h * d), generator=g) * 2.0
        g_raw[:, hd] *= 16.0  # sigmoid saturates: decay at either end of its range
        b_raw = torch.randn((b, h), generator=g) * 8.0  # beta near 0 and near 1
        onorm_gate = torch.randn((b, h * d), generator=g) * 8.0
    elif dist == "boundary":
        # Exact powers of two with random sign and 5% zeros, plus a zero state and a tiny
        # state row where the batch is large enough (the standard's small-value region).
        mixed_qkv = _pow2((b, cd), -8, 8, g)
        mixed_qkv[torch.rand((b, cd), generator=g) < 0.05] = 0.0
        conv_state = _pow2((s, w - 1, cd), -8, 8, g)
        conv_state[torch.rand((s, w - 1, cd), generator=g) < 0.05] = 0.0
        ssm_state = _pow2((s, h, d, d), -9, 1, g)
        ssm_state[torch.rand((s, h, d, d), generator=g) < 0.05] = 0.0
        g_raw = _pow2((b, h * d), -4, 4, g)
        b_raw = _pow2((b, h), -4, 4, g)
        onorm_gate = _pow2((b, h * d), -4, 4, g)
        if b >= 3:  # keep at least one ordinary row, or the case measures nothing
            ssm_state[1] = 0.0  # request 0's slot
            ssm_state[2] = torch.randn((h, d, d), generator=g) * 1e-20  # request 1's
    else:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")

    # The learned parameters: one per layer, the same for every row.
    conv_weight = torch.randn((cd, w), generator=g) * 0.5
    a_log = torch.randn((h,), generator=g) * 0.5  # exp(A_log) multiplies the gate's input
    dt_bias = torch.randn((h * d,), generator=g)
    onorm_weight = 1.0 + torch.randn((d,), generator=g) * 0.1

    return {
        "mixed_qkv": mixed_qkv.to(torch.bfloat16).to(device),
        "g_raw": g_raw.to(torch.bfloat16).to(device),
        "b_raw": b_raw.to(torch.bfloat16).to(device),
        "onorm_gate": onorm_gate.to(torch.bfloat16).to(device),
        "conv_state": conv_state.to(torch.bfloat16).to(device),
        "ssm_state": ssm_state.to(torch.float32).to(device),
        "conv_weight": conv_weight.to(torch.float32).to(device),
        "a_log": a_log.to(torch.float32).to(device),
        "dt_bias": dt_bias.to(torch.float32).to(device),
        "onorm_weight": onorm_weight.to(torch.bfloat16).to(device),
        "state_indices": torch.arange(1, b + 1, dtype=torch.int32).to(device),
    }
