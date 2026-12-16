"""Inputs for fused_moe_fp8_block128.

x [num_tokens, hidden] bf16; topk_ids [num_tokens, topk] int32; topk_weights the same shape
in fp32; the expert bank w13 [num_experts, 2*intermediate, hidden] e4m3 with w13_scale
[num_experts, 2*intermediate/128, hidden/128] fp32, and w2 [num_experts, hidden,
intermediate] e4m3 with w2_scale [num_experts, hidden/128, intermediate/128] fp32.

`local_topk` of each row's `topk` slots name an expert of this bank; the rest are -1, the
padding an expert-parallel deployment leaves where a row's choice belongs to another card.
Where the two are equal (a card holding every expert) no slot is padded.

The three distributions vary the activations and the routing together, because for this
operator they are one question: which rows a kernel gathers, and what is in them.

- **basic**: balanced routing, every expert the same number of rows (within one), and
  ordinary normal activations. Rows are assigned by striding a random permutation of the
  experts, so the per-expert counts and the number of experts a call touches are fixed by
  the dims alone -- which `etude check`'s byte counts rely on -- while which expert is which
  and which row goes where stay shuffled.
- **outlier**: skewed routing, a few hot experts taking most of the rows, over activations
  with large channels and large tokens. Real traces route this way, and it is the case a
  grouped kernel handles worst: the padding per expert is the same whether an expert holds
  two rows or two thousand.
- **boundary**: exact powers of two with zeros, and routing at its edges -- experts with no
  row at all, rows whose whole weight sits on one expert, and routing weights of zero.

Routing weights are the deployments' own: positive, summing over a row's named slots to the
model's routed scaling factor (2.5 for both GLM-5.3 and GLM-5.3-Flash, folded into the
weights by the engines before this call).
"""

from __future__ import annotations

import math

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")
BLOCK = 128
E4M3_MAX = 448.0
# The router's scaling factor, already folded into topk_weights where this operator starts
# (GLM-5.3 and GLM-5.3-Flash config.json, routed_scaling_factor 2.5).
ROUTED_SCALING = 2.5
# Share of the rows the hot experts take in the outlier distribution, and how many experts
# are hot. etude's own choice, not a measured trace: enough skew that a grouped kernel's
# per-expert padding and tail effects show, without emptying the rest of the bank.
HOT_SHARE, HOT_EXPERTS = 0.5, 0.02


def _pow2(shape: tuple[int, ...], lo: int, hi: int, g: torch.Generator) -> torch.Tensor:
    """Exact powers of two 2^[lo, hi] with random sign."""
    e = torch.randint(lo, hi + 1, shape, generator=g, dtype=torch.int32)
    s = torch.randint(0, 2, shape, generator=g, dtype=torch.int32) * 2 - 1
    return torch.ldexp(s.to(torch.float32), e)


def _quantize_bank(
    w: torch.Tensor, out: torch.Tensor, scale: torch.Tensor, e: int
) -> None:
    """Quantize one expert's weight the way a checkpoint's producer does: one fp32 scale per
    128x128 block, scale = amax / 448, saturating cast. Written into slot `e` of the bank so
    the whole of it never exists in fp32 (a bank of 256 experts is gigabytes)."""
    n, k = w.shape
    nb, kb = math.ceil(n / BLOCK), math.ceil(k / BLOCK)
    pad = torch.zeros((nb * BLOCK, kb * BLOCK), dtype=w.dtype)
    pad[:n, :k] = w
    blocks = pad.reshape(nb, BLOCK, kb, BLOCK)
    s = (blocks.abs().amax(dim=(1, 3)) / E4M3_MAX).clamp(min=1e-10)
    q = (blocks / s[:, None, :, None]).clamp(-E4M3_MAX, E4M3_MAX)
    out[e] = q.reshape(nb * BLOCK, kb * BLOCK)[:n, :k].to(torch.float8_e4m3fn)
    scale[e] = s


def _bank(
    experts: int, n: int, k: int, g: torch.Generator, dist: str
) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.empty((experts, n, k), dtype=torch.float8_e4m3fn)
    s = torch.empty((experts, math.ceil(n / BLOCK), math.ceil(k / BLOCK)), dtype=torch.float32)
    for e in range(experts):
        if dist == "boundary":
            shift = -round(math.log2(k) / 2)
            one = _pow2((n, k), shift - 8, shift, g)
            one[torch.rand((n, k), generator=g) < 0.05] = 0.0
        else:
            one = torch.randn((n, k), generator=g) / math.sqrt(k)
            if dist == "outlier":
                # A tenth of the blocks far from their neighbours' scale, as a checkpoint's
                # own blocks are: one block's scale says nothing about the next one's.
                nb, kb = math.ceil(n / BLOCK), math.ceil(k / BLOCK)
                hot = (torch.rand((nb, kb), generator=g) < 0.1).to(torch.float32) * 31.0 + 1.0
                one *= hot.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:n, :k]
        _quantize_bank(one, w, s, e)
    return w, s


def _routing(
    tokens: int, topk: int, local: int, experts: int, g: torch.Generator, dist: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (topk_ids int32 [tokens, topk], topk_weights fp32 [tokens, topk]). The first
    `local` slots of a row name experts of this bank, the rest are -1; the columns are then
    shuffled per row so the padding is not always in the same place."""
    ids = torch.full((tokens, topk), -1, dtype=torch.int32)
    if dist == "basic":
        # Stride a permutation of the experts: exactly balanced, distinct within a row, and
        # the count of experts touched is min(experts, tokens * local) whatever the seed.
        perm = torch.randperm(experts, generator=g)
        rows = torch.randperm(tokens, generator=g)
        off = (rows[:, None] * local + torch.arange(local)[None, :]) % experts
        ids[:, :local] = perm[off].to(torch.int32)
    elif dist == "outlier":
        hot_n = max(1, int(experts * HOT_EXPERTS))
        p = torch.full((experts,), (1.0 - HOT_SHARE) / max(1, experts - hot_n))
        p[torch.randperm(experts, generator=g)[:hot_n]] = HOT_SHARE / hot_n
        ids[:, :local] = torch.multinomial(
            p.expand(tokens, experts), local, replacement=False, generator=g
        ).to(torch.int32)
    elif dist == "boundary":
        # Half the bank never chosen, the rest crowded onto the low slots, so a call meets
        # both an expert with no row and experts holding far more than their share.
        live = max(local, experts // 2)
        # A row's named slots are distinct, as a top-k's are: draw them without replacement
        # by ranking one random key per live expert and taking the first `local`. Drawing
        # each slot on its own would leave a row naming the same expert twice, which no
        # routing produces and which some engines' kernels do not expect.
        order = torch.argsort(torch.rand((tokens, live), generator=g), dim=-1)
        ids[:, :local] = order[:, :local].to(torch.int32)
    else:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")

    logits = torch.randn((tokens, topk), generator=g)
    w = torch.zeros((tokens, topk), dtype=torch.float32)
    w[:, :local] = torch.softmax(logits[:, :local], dim=-1) * ROUTED_SCALING
    if dist == "boundary" and tokens >= 2:
        w[0, :local] = 0.0  # a row that contributes nothing
        w[1, :local] = 0.0
        w[1, 0] = ROUTED_SCALING  # and a row whose whole weight sits on one expert
    if topk > local:  # shuffle the padded slots among the named ones, per row
        order = torch.argsort(torch.rand((tokens, topk), generator=g), dim=-1)
        ids = torch.gather(ids, 1, order)
        w = torch.gather(w, 1, order)
    return ids, w


def make_inputs(
    dims: dict,
    *,
    dist: str,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    t, h = int(dims["num_tokens"]), int(dims["hidden"])
    i, e = int(dims["intermediate"]), int(dims["num_experts"])
    topk, local = int(dims["topk"]), int(dims["local_topk"])
    g = generator
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")

    if dist == "basic":
        x = torch.randn((t, h), generator=g)
    elif dist == "outlier":
        # etude's own choice of magnitudes, not a measured trace, and they are the shape of
        # the activations rather than what sets how far the reference lands from the
        # thresholds. Measured on H20-3e over six cases: taking the per-token factor from
        # 256 down to 4, the per-channel one from 64 down to 1, or the weight bank's hot
        # blocks from 32x down to uniform, each left the reference's own normal-region MERE
        # in the same 13-17x-of-threshold band, and removing them moved it up rather than
        # down (tp288 t32: 4.1x at 64, 14.0x with no channel outlier at all). A term that
        # dominates its quantization group sets that group's scale and is carried exactly,
        # lifting the sum clear of the error on the small terms beside it; terms of a like
        # size are the harder case. So none of these three is why the ruler recorded for
        # this distribution is wider than the one for `basic` -- what is left when all three
        # are gone is the routing skew below, which is what the distribution is for.
        x = torch.randn((t, h), generator=g)
        ch = torch.randperm(h, generator=g)[: max(1, h // 100)]
        x[:, ch] *= 64.0
        # Per token, so a per-token activation scale absorbs it exactly: this one widens the
        # range the scales have to cover, and leaves the quantized values as they were.
        n_tok = max(1, t // 50) if t > 1 else 0
        if n_tok:
            x[torch.randperm(t, generator=g)[:n_tok]] *= 256.0
    else:
        # 2^[-4, 4], not the 2^[-8, 8] a single-GEMM operator uses: SwiGLU multiplies gate by
        # up, so the exponent window the second quantization sees is twice the one chosen
        # here. At 2^[-8, 8] that second group of 128 spans so wide a range that its scale
        # crushes everything below the group's largest value, and the error that leaves
        # behind is the quantization's, not the reduction's -- the opposite of what this
        # distribution is for. Measured on H20-3e: 2^[-8, 8] put the reference's own maximum
        # relative error at 50x the bf16 threshold, 2^[-4, 4] brings it inside.
        x = _pow2((t, h), -4, 4, g)
        x[torch.rand((t, h), generator=g) < 0.05] = 0.0
        if t >= 3:  # one all-zero row and one of tiny values, as in gemm_fp8_block128
            x[0] = 0.0
            x[1] = _pow2((1, h), -20, -12, g)[0]

    ids, weights = _routing(t, topk, local, e, g, dist)
    w13, w13_scale = _bank(e, 2 * i, h, g, dist)
    w2, w2_scale = _bank(e, h, i, g, dist)
    return {
        "x": x.to(torch.bfloat16).to(device),
        "topk_ids": ids.to(device),
        "topk_weights": weights.to(device),
        "w13": w13.to(device),
        "w13_scale": w13_scale.to(device),
        "w2": w2.to(device),
        "w2_scale": w2_scale.to(device),
    }
