"""Inputs for indexer_topk_fp32.

logits [num_rows, num_keys] fp32, and the per-row key range ks [num_rows] int32,
ke [num_rows] int32 -- the scoring call's output and its own two range vectors, handed on
unchanged. What this call adds is the selection.

`causal` says which range pattern the stage uses, as in the scoring operator. A prefill chunk
is the tail of one sequence, so row t sees every key up to its own: ke = num_keys - num_rows
+ t + 1. A decode step's rows each see the whole context: ke = num_keys. `topk` is how many
positions a row selects; a row whose range holds fewer than that selects all of them.

**Outside a row's range the values are garbage, not -inf.** That is what the engines' top-k
is handed: their scoring call does not clean the matrix -- it leaves the invalid positions to
this call, which takes each row's range with it -- so those cells hold whatever the scoring
GEMM last wrote there, at whatever magnitude. Filling them with -inf instead would be an
input this call never receives, and a gentle one: it would let a selection that ignored its
range pass by picking cells that could not win. Here they are drawn larger than the values
inside the range, so a row that reads past its own end selects them and is caught. The
scoring operator in this repo does write -inf there, because its own contract says so; -inf
is then one of the values this garbage can take, not the only one.

The three distributions vary how the values crowd the k-th largest, because that is this
operator's question -- which positions a row keeps:

- **basic**: ordinary normal scores at the magnitude a 32-head gated sum produces. They
  spread smoothly, ties are the fp32 coincidences they would be in production, and the k-th
  largest sits in a continuum, so the selection is effectively unique.
- **outlier**: a few hot keys far above the rest, which is what an indexer exists to find.
  The k-th largest sits in a sparse tail, where a kernel that ranks by a truncated key or a
  bucket boundary has the least margin.
- **boundary**: exact powers of two, so a few dozen distinct values cover the whole row and
  the k-th largest lies deep inside a plateau of equal ones. Which positions of that plateau
  fill the last slots is the kernel's to choose, and this is the distribution that makes it
  choose. It also carries the ranges at their edges on the prefill shapes -- an empty range,
  a range of one key, a range that does not start at zero, and a range exactly `topk` long,
  the point where a row stops selecting all it has and starts selecting a subset.

Ranges are only truncated where a stage can truncate them. A decode step's rows each cover
their whole context by construction, so a short range there would be an input this call never
receives.
"""

from __future__ import annotations

import torch

DISTRIBUTIONS = ("basic", "outlier", "boundary")
# The magnitude of a logit: the scoring call sums 32 relu'd dot products weighted by signed
# gates, which lands near this. etude's own figure, from that operator's own outputs.
LOGIT_SCALE = 2.6
# How far outside a row's range the garbage reaches above the values inside it. The smallest
# garbage value is this times the logit scale, which has to clear the largest value any
# distribution puts inside a range -- the outlier distribution's hot keys, at about 25 scales
# -- or a selection that ignored its range would still lose to the real values and the test
# would pass a kernel that reads past its own end.
OUT_OF_RANGE_GAIN = 100.0
# Elements of one block while filling that garbage: the matrix is the largest tensor here and
# a second one the same size is what this avoids.
GARBAGE_BLOCK_ELEMS = 1 << 24
# The outlier distribution's shape. etude's own choice, not a measured trace: few enough hot
# keys that the k-th largest is in the tail rather than among them.
HOT_KEY_SHARE = 200  # one key in this many is hot
HOT_KEY_GAIN = 20.0
# The boundary distribution's exponent range: 2**[-4, 4] with both signs is 18 distinct
# values, so every row of any length is mostly ties.
POW2_LO, POW2_HI = -4, 4


def _pow2(shape: tuple[int, ...], lo: int, hi: int, g: torch.Generator) -> torch.Tensor:
    """Signed exact powers of two in 2**[lo, hi], the boundary distribution's values."""
    exp = torch.randint(lo, hi + 1, shape, generator=g).to(torch.float32)
    sign = torch.where(torch.rand(shape, generator=g) < 0.5, -1.0, 1.0)
    return sign * torch.exp2(exp)


def _ranges(
    rows: int, keys: int, topk: int, causal: bool, dist: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-row key range [ks, ke), and on the boundary distribution of a prefill shape
    the four edges a range can have."""
    ks = torch.zeros(rows, dtype=torch.int32)
    if causal:
        # The tail of one sequence: the last row sees every key, each earlier row one fewer.
        ke = torch.arange(keys - rows + 1, keys + 1, dtype=torch.int32)
    else:
        ke = torch.full((rows,), keys, dtype=torch.int32)
    if dist == "boundary" and causal and rows >= 4:
        ke[0] = ks[0]  # an empty range: the row selects nothing and is all -1
        ke[1] = ks[1] + 1  # a range of one key
        ks[2] = max(0, int(ke[2]) - 1)  # a range of one key that does not start at zero
        if keys >= topk:  # a range of exactly topk: the last row that selects all it has
            ks[3] = max(0, int(ke[3]) - topk)
    return ks, ke


def make_inputs(
    dims: dict,
    *,
    dist: str,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    rows, keys = int(dims["num_rows"]), int(dims["num_keys"])
    topk, causal = int(dims["topk"]), bool(int(dims["causal"]))
    g = generator
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"unknown distribution {dist!r}; expected one of {DISTRIBUTIONS}")
    if causal and keys < rows:
        raise ValueError(f"causal shape needs num_keys >= num_rows, got {keys} < {rows}")

    if dist == "basic":
        logits = torch.randn((rows, keys), generator=g) * LOGIT_SCALE
    elif dist == "outlier":
        logits = torch.randn((rows, keys), generator=g) * LOGIT_SCALE
        # Hot keys: scored far above the rest by every row, as a key an indexer wants is.
        hot = torch.randperm(keys, generator=g)[: max(1, keys // HOT_KEY_SHARE)]
        logits[:, hot] += HOT_KEY_GAIN * LOGIT_SCALE
    else:
        logits = _pow2((rows, keys), POW2_LO, POW2_HI, g) * LOGIT_SCALE

    ks, ke = _ranges(rows, keys, topk, causal, dist)
    # Garbage outside each row's range, above everything inside it. A row whose range is the
    # whole row has none, which on a decode shape is every row: filling it unconditionally
    # would draw a second matrix of normals to throw all of it away. Rows come in blocks for
    # the same reason -- the mask and the values it scatters are bounded instead of being two
    # more tensors the size of the logits.
    if bool(((ks > 0) | (ke < keys)).any()):
        pos = torch.arange(keys, dtype=torch.int32).unsqueeze(0)
        floor = OUT_OF_RANGE_GAIN * LOGIT_SCALE
        step = max(1, GARBAGE_BLOCK_ELEMS // max(1, keys))
        for lo in range(0, rows, step):
            hi = min(rows, lo + step)
            outside = (pos < ks[lo:hi].reshape(-1, 1)) | (pos >= ke[lo:hi].reshape(-1, 1))
            garbage = torch.randn((hi - lo, keys), generator=g).abs() * floor + floor
            logits[lo:hi] = torch.where(outside, garbage, logits[lo:hi])

    return {
        "logits": logits.to(device),
        "ks": ks.to(device),
        "ke": ke.to(device),
    }
