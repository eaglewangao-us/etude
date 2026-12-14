"""Inputs for chunk_kda_bf16: one prefill step of N sequences packed into T tokens.

The sequences are of equal length T / N, laid out one after another (`cu_seqlens`), and each
continues from a recurrent state in its pool slot, as a chunked-prefill continuation does;
a new request is the same call with a zero state. The pool holds N + 1 slots: sequence i uses
slot i + 1, named by `state_indices`, and slot 0 is the null slot vLLM reserves. The null slot
holds random values like the others: a kernel that wrote it fails the unwritten-slot check.

Generated on the CPU from a seeded torch.Generator, then moved to the device, so every chip
receives bit-identical inputs. Dtypes are the engines' own: bf16 q | k | v (the convolution's
output, packed in one row as both engines' convolution writes it) and gate inputs, fp32 recurrent state, A_log and dt_bias (shapes.md records where each
comes from).

Scales: q, k and v are SiLU outputs, as the convolution hands them over; q and k are
L2-normalised inside the operator, so their scale does not matter, but v's does, against the
state. The gate decides the decay between exp(-5) and 1 per token: half the channels are
biased into a slow decay typical of a prefill, so
the state carries across chunks, the rest forget within a few tokens (at 8192 tokens about a
quarter of the gate values fall in -0.1..-0.001 per token, about two fifths below -1). The
output is the pre-norm core output, small because q is unit-norm and scaled by
head_dim^-0.5 (rms about 0.013 in basic, 0.1 in outlier, 0.6 in boundary at 8192 tokens), so
much of it lies in bf16's small-value region, which the standard judges by absolute error
against the same-precision reference. These are our own choices, not read from a profile of a
running model.
"""

from __future__ import annotations

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")


def _pow2(shape: tuple[int, ...], lo: int, hi: int, g: torch.Generator) -> torch.Tensor:
    """Exact powers of two 2^[lo, hi] with random sign."""
    exp = torch.randint(lo, hi + 1, shape, generator=g).to(torch.float32)
    sign = torch.randint(0, 2, shape, generator=g).to(torch.float32) * 2 - 1
    return sign * torch.exp2(exp)


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def make_inputs(
    dims: dict,
    *,
    dist: str,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    t, n = int(dims["num_tokens"]), int(dims.get("num_seqs", 1))
    h, d = int(dims["num_heads"]), int(dims["head_dim"])
    if n < 1 or t % n:
        raise ValueError(f"{t} tokens do not split into {n} sequences of equal length")
    hd = h * d
    s = n + 1  # pool slots: the null slot 0, then one per sequence
    g = generator

    if dist == "basic":
        qkv = _silu(torch.randn((t, 3 * hd), generator=g))
        ssm_state = torch.randn((s, h, d, d), generator=g) * 0.5
        g_raw = torch.randn((t, hd), generator=g) * 2.0
        b_raw = torch.randn((t, h), generator=g)
    elif dist == "outlier":
        # Activation outliers: a few channels much larger than the rest, the pattern LLM
        # activations show, here on the convolution's input so they come out of its SiLU.
        # The gate gets saturating values too, so part of the sequence decays at exp(-5) and
        # part barely decays at all, and beta sits near 0 and near 1.
        pre = torch.randn((t, 3 * hd), generator=g)
        ch = torch.randperm(3 * hd, generator=g)[: max(1, 3 * hd // 100)]
        pre[:, ch] *= 64.0
        qkv = _silu(pre)
        ssm_state = torch.randn((s, h, d, d), generator=g) * 0.5
        rows = torch.randperm(hd, generator=g)[: max(1, hd // 50)]
        ssm_state.reshape(s, hd, d)[:, rows] *= 32.0
        g_raw = torch.randn((t, hd), generator=g) * 2.0
        g_raw[:, rows] *= 16.0
        b_raw = torch.randn((t, h), generator=g) * 8.0
    elif dist == "boundary":
        # Exact powers of two with random sign and 5% zeros, plus a zero state and a tiny
        # state where there are enough sequences (the standard's small-value region).
        qkv = _pow2((t, 3 * hd), -8, 8, g)
        qkv[torch.rand((t, 3 * hd), generator=g) < 0.05] = 0.0
        ssm_state = _pow2((s, h, d, d), -9, 1, g)
        ssm_state[torch.rand((s, h, d, d), generator=g) < 0.05] = 0.0
        g_raw = _pow2((t, hd), -4, 4, g)
        b_raw = _pow2((t, h), -4, 4, g)
        if n >= 3:  # keep at least one ordinary sequence, or the case measures nothing
            ssm_state[1] = 0.0  # sequence 0's slot: a new request
            ssm_state[2] = torch.randn((h, d, d), generator=g) * 1e-20  # sequence 1's
    else:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")

    # The learned parameters: one per layer, the same for every token. Half the channels
    # get a bias that puts their gate in a slow-decay range typical of a prefill (log decay
    # -0.1 to -0.001 per token), so the state carries across chunks; the other half decay within a few
    # tokens.
    a_log = torch.randn((h,), generator=g) * 0.5  # exp(A_log) multiplies the gate's input
    dt_bias = torch.randn((hd,), generator=g)
    dt_bias[torch.rand((hd,), generator=g) < 0.5] -= 6.0

    bf = torch.bfloat16
    return {
        "qkv": qkv.to(bf).to(device),
        "g_raw": g_raw.to(bf).to(device),
        "b_raw": b_raw.to(bf).to(device),
        "ssm_state": ssm_state.to(torch.float32).to(device),
        "a_log": a_log.to(torch.float32).to(device),
        "dt_bias": dt_bias.to(torch.float32).to(device),
        "state_indices": torch.arange(1, n + 1, dtype=torch.int32).to(device),
        "cu_seqlens": torch.arange(0, t + 1, t // n, dtype=torch.int32).to(device),
    }
