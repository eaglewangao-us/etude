"""Inputs for indexer_mqa_logits_fp8.

q [num_rows, num_heads, head_dim] bf16; gate [num_rows, num_heads] bf16; the key cache
k [num_keys, head_dim] e4m3 with k_scale [num_keys] fp32, one ue8m0 scale per key; and the
per-row key range ks [num_rows] int32, ke [num_rows] int32.

`causal` says which range pattern the stage uses. A prefill chunk is the tail of one
sequence, so row t sees every key up to its own: ks = 0 and ke = num_keys - num_rows + t + 1.
A decode step's rows each see the whole context: ks = 0 and ke = num_keys. Equal context per
row is the baseline; a batch whose rows carry different context lengths is a separate case
and says so in shapes.md, the way chunk_kda_bf16 adds its varlen case.

The three distributions vary what the score distribution looks like, because that is this
operator's question: an indexer exists to find the few keys worth attending to among many.

- **basic**: ordinary normal queries, gates and keys. Scores spread smoothly and no key
  stands out, which is the case where the top-k that consumes these logits has the least to
  go on and the reduction has no large term to hide behind.
- **outlier**: a few hot keys that most heads score high, a few heads with large gates, and
  large channels in the queries. This is what a real indexer sees and what it is for; it is
  also the case where the sum over heads is most lopsided, one term carrying the result.
- **boundary**: exact powers of two with zeros, a row whose gates are all zero, and, on the
  prefill shapes whose rows already see different numbers of keys, ranges at their edges: an
  empty range and a range of one key.

Gates are signed. They are the raw output of the gate projection, with no activation on it,
so nothing here forces them positive: the sum over heads cancels, and the distributions have
to let it.
"""

from __future__ import annotations

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")
E4M3_MAX = 448.0
SCALE_EPS = 1e-10
# The outlier distribution's magnitudes. etude's own choice, not a measured trace: enough
# skew that one head's term carries a row's score, which is what the distribution is for.
HOT_KEY_SHARE = 200  # one key in this many is hot
HOT_KEY_GAIN = 8.0
HOT_GATE_SHARE = 8  # one head in this many gets a large gate
HOT_GATE_GAIN = 16.0
CHANNEL_SHARE = 100  # one channel in this many is large
CHANNEL_GAIN = 32.0


def _pow2(shape: tuple[int, ...], lo: int, hi: int, g: torch.Generator) -> torch.Tensor:
    """Signed exact powers of two in 2**[lo, hi], the boundary distribution's values."""
    exp = torch.randint(lo, hi + 1, shape, generator=g).to(torch.float32)
    sign = torch.where(torch.rand(shape, generator=g) < 0.5, -1.0, 1.0)
    return sign * torch.exp2(exp)


def _ue8m0(amax: torch.Tensor) -> torch.Tensor:
    """The power-of-two scale the engines' `scale_fmt = "ue8m0"` quantizer produces, rounded
    up so dividing by it leaves nothing above 448."""
    s = (amax / E4M3_MAX).clamp(min=SCALE_EPS)
    return torch.exp2(torch.ceil(torch.log2(s)))


def _key_cache(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize keys [num_keys, head_dim] the way the indexer cache stores them: e4m3 values
    with one ue8m0 fp32 scale per key, the quantization group being the key's whole vector."""
    f = v.to(torch.float32)
    scale = _ue8m0(f.abs().amax(dim=-1, keepdim=True))
    q = (f / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, scale.reshape(-1)


def _ranges(rows: int, keys: int, causal: bool, dist: str) -> tuple[torch.Tensor, torch.Tensor]:
    ks = torch.zeros(rows, dtype=torch.int32)
    if causal:
        # The tail of one sequence: the last row sees every key, each earlier row one fewer.
        ke = torch.arange(keys - rows + 1, keys + 1, dtype=torch.int32)
    else:
        ke = torch.full((rows,), keys, dtype=torch.int32)
    if dist == "boundary" and causal and rows >= 3:
        # Ranges at their edges, and only where a stage can have them: a prefill chunk's rows
        # already see different numbers of keys, so a row that sees none or one is the same
        # kind of input. A decode step's rows each cover their whole context by construction,
        # so a truncated range there would be an input the operator never receives -- and it
        # would oblige an implementation to mask what the paged kernel refuses to clean,
        # either by scanning the logits again or by a host sync that CUDA graph capture
        # forbids.
        ke[0] = ks[0]  # an empty range: nothing is scored, so the whole row comes back -inf
        ke[1] = ks[1] + 1  # a range of one key
        ks[2] = max(0, int(ke[2]) - 1)  # a range of one key that does not start at zero
    return ks, ke


def make_inputs(
    dims: dict,
    *,
    dist: str,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    rows, keys = int(dims["num_rows"]), int(dims["num_keys"])
    heads, dim = int(dims["num_heads"]), int(dims["head_dim"])
    causal = bool(int(dims["causal"]))
    g = generator
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")
    if causal and keys < rows:
        raise ValueError(f"causal shape needs num_keys >= num_rows, got {keys} < {rows}")

    if dist == "basic":
        q = torch.randn((rows, heads, dim), generator=g)
        gate = torch.randn((rows, heads), generator=g)
        kv = torch.randn((keys, dim), generator=g)
    elif dist == "outlier":
        q = torch.randn((rows, heads, dim), generator=g)
        # Large channels, as in the other operators: they widen the range each key's single
        # scale has to cover.
        ch = torch.randperm(dim, generator=g)[: max(1, dim // CHANNEL_SHARE)]
        q[:, :, ch] *= CHANNEL_GAIN
        gate = torch.randn((rows, heads), generator=g)
        # A few heads whose gate dominates the sum over heads, keeping their sign.
        hot_h = torch.randperm(heads, generator=g)[: max(1, heads // HOT_GATE_SHARE)]
        gate[:, hot_h] *= HOT_GATE_GAIN
        kv = torch.randn((keys, dim), generator=g)
        # Hot keys: scaled up and aligned with the mean query direction, so most heads score
        # them high. An indexer's whole purpose is to find keys like these.
        n_hot = max(1, keys // HOT_KEY_SHARE)
        hot_k = torch.randperm(keys, generator=g)[:n_hot]
        direction = q.reshape(-1, dim).mean(dim=0)
        direction = direction / direction.norm().clamp(min=SCALE_EPS)
        kv[hot_k] = direction.unsqueeze(0) * HOT_KEY_GAIN + kv[hot_k]
    else:
        q = _pow2((rows, heads, dim), -4, 4, g)
        q[torch.rand((rows, heads, dim), generator=g) < 0.05] = 0.0
        gate = _pow2((rows, heads), -4, 4, g)
        kv = _pow2((keys, dim), -4, 4, g)
        kv[torch.rand((keys, dim), generator=g) < 0.05] = 0.0
        if rows >= 4:
            gate[3] = 0.0  # every head gated off: the row's logits are zero by the gate
        if keys >= 2:
            kv[0] = 0.0  # an all-zero key, whose scale floors and whose scores are zero

    k8, k_scale = _key_cache(kv)
    ks, ke = _ranges(rows, keys, causal, dist)
    return {
        "q": q.to(torch.bfloat16).to(device),
        "gate": gate.to(torch.bfloat16).to(device),
        "k": k8.to(device),
        "k_scale": k_scale.to(device),
        "ks": ks.to(device),
        "ke": ke.to(device),
    }
