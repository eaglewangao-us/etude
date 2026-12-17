"""Reference for indexer_topk_fp32: the top-k selection of one sparse-attention indexer
layer, in plain torch.

Per row, the `topk` largest values of `logits[t, ks[t]:ke[t]]`, given as offsets into that
range (int32, so position p is column ks[t] + p), with `-1` filling the slots of a row whose
range holds fewer than `topk` positions. Order within a row is not part of the result: the kernels this stands
for choose among equal values as they like, and among the positions of one row they emit no
particular order at all. This reference emits them largest first because something has to be
emitted, and nothing reads that order.

Rows are selected in blocks. The masking a range needs is a second matrix the size of the
logits, which at the largest shapes here is tens of gigabytes; a block at a time bounds it
without changing the result, each row being independent of every other.
"""

from __future__ import annotations

import torch
from torch import nn

# Elements of one masking block. 2**24 fp64 is 128 MiB, small beside the logits matrix the
# caller already holds and large enough that the loop is short.
BLOCK_ELEMS = 1 << 24


class Model(nn.Module):
    def __init__(self, topk: int, causal: int = 0) -> None:
        super().__init__()
        self.topk = int(topk)

    def forward(self, logits: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
        rows, keys = logits.shape
        k = self.topk
        take = min(k, keys)
        dev = logits.device
        out = torch.full((rows, k), -1, dtype=torch.int32, device=dev)
        # How many positions each row has to give, which is also how many of its slots are
        # real: the rest stay -1. Counted from the range rather than from the values, so a
        # row holding a value as low as the padding sentinel is still counted.
        count = (ke.to(torch.int64) - ks.to(torch.int64)).clamp_(min=0, max=k)

        pos = torch.arange(keys, dtype=torch.int64, device=dev)
        step = max(1, BLOCK_ELEMS // max(1, keys))
        for lo in range(0, rows, step):
            hi = min(rows, lo + step)
            col = pos.unsqueeze(0)
            inside = (col >= ks[lo:hi].reshape(-1, 1)) & (col < ke[lo:hi].reshape(-1, 1))
            # Outside the range the values are the scoring call's leftovers, at any
            # magnitude; only the range says which positions exist.
            masked = torch.where(inside, logits[lo:hi], float("-inf"))
            idx = masked.topk(take, dim=1, sorted=True).indices
            rank = torch.arange(take, dtype=torch.int64, device=dev).unsqueeze(0)
            real = rank < count[lo:hi].reshape(-1, 1)
            # Offsets into the row's own window, which is what both engines' prefill entries
            # write and what a decode row, starting at zero, writes either way.
            out[lo:hi, :take] = torch.where(real, idx - ks[lo:hi].reshape(-1, 1), -1).to(
                torch.int32
            )
        return out

