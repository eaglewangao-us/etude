"""indexer_topk_fp32 on a card without a ranged top-k kernel: mask the ranges, then topk.

`torch.topk` ranks a whole row. This call ranks a window of one and pads what a short window
leaves over, so the window has to be written into the values first -- a second matrix the
size of the logits, read and written once more than the kernels this stands for need. That
extra pass is the cost of not having the kernel, and on these shapes it is most of the work:
the call is nothing but a pass over the matrix to begin with.

Rows are handled in blocks so the mask is bounded rather than a second copy of the whole
matrix. The blocking is this implementation's own and changes no result, each row being
independent of every other; a card with the kernel does not pay it.

Only PyTorch, so it runs on every card etude knows.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "pytorch/masked topk"
ETUDE_STATE = "emulated"
ETUDE_NOTE = (
    "纯 PyTorch 基线：没有带逐行范围的 top-k kernel，先把范围外的值改写成负无穷再 torch.topk，"
    "范围不足的行按行长补 -1；按行分块只为把掩码的内存限住，不改变结果"
)

# Elements of one masking block: 2**24 fp32 is 64 MiB.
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
        count = (ke.to(torch.int64) - ks.to(torch.int64)).clamp_(min=0, max=k)
        pos = torch.arange(keys, dtype=torch.int64, device=dev).unsqueeze(0)
        rank = torch.arange(take, dtype=torch.int64, device=dev).unsqueeze(0)
        step = max(1, BLOCK_ELEMS // max(1, keys))
        for lo in range(0, rows, step):
            hi = min(rows, lo + step)
            inside = (pos >= ks[lo:hi].reshape(-1, 1)) & (pos < ke[lo:hi].reshape(-1, 1))
            masked = torch.where(inside, logits[lo:hi], float("-inf"))
            # Sorted, though the result's order is not compared: a row short of k blanks its
            # lowest-ranked slots, and only a sorted selection says which those are. Asking
            # instead whether any row is short would read a device tensor on the host, which
            # a graph capture forbids.
            idx = masked.topk(take, dim=1, sorted=True).indices
            real = rank < count[lo:hi].reshape(-1, 1)
            out[lo:hi, :take] = torch.where(real, idx - ks[lo:hi].reshape(-1, 1), -1).to(
                torch.int32
            )
        return out
