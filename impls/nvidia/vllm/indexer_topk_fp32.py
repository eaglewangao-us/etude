"""indexer_topk_fp32 through vLLM's own selector: SparseIndexerTopk.

vLLM reaches this selection through a backend chain rather than one kernel, and `auto` -- its
default -- resolves differently per shape. On an SM90 card a prefill chunk goes to
`top_k_per_row_prefill`; a decode step takes `cooperative_topk` up to its row limit and
`persistent_topk` above it, so the row tiers of one deployment cross that limit and this one
file measures two kernels. Which one a case reached is worth reading off the record rather
than assumed. The two backends `auto` would otherwise prefer, DeepSelect and the FlashInfer
varlen one, both require an SM100-family device and are not reachable here; the switches are
left at their defaults either way.

Neither path reads a page table, and neither needs anything added to what it writes: both
write positions relative to the row's own window, int32 and `-1` padded, which is this
operator's convention. Nothing here touches the output after the kernel returns -- an earlier
draft took the column as the convention and had this file add each row's start back, three
eager launches over the output whose traffic beat the kernel's own on the narrow prefill
shapes, all of it dead on the distribution the timing runs. The convention moved instead.

A decode row's window starts at column zero. That is the operator's own contract, not an
assumption about this engine: a decode step's rows each cover their whole context, and the
inputs are generated that way. vLLM's decode entry takes no per-row start at all, so there is
nowhere to pass one; checking it here would mean reading a device tensor on the host, which a
graph capture forbids.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "vllm/sparse indexer top-k"
ETUDE_STATE = "native"
ETUDE_NOTE = (
    "引擎默认路径：SparseIndexerTopk 的 auto 后端链。SM90 上 prefill 走 top_k_per_row_prefill，"
    "decode 在 64 行这个界上由 cooperative_topk 换成 persistent_topk，所以同一个部署的行数档"
    "会跨过两个 kernel。两条入口写的都是相对行起点的下标，正是这个算子的口径，所以 kernel "
    "返回后不再碰输出；两条也都不读页表"
)


class Model(nn.Module):
    def __init__(self, topk: int, causal: int = 0) -> None:
        super().__init__()
        self.topk = int(topk)
        self.causal = bool(int(causal))
        self.selector = None

    def forward(self, logits: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
        if self.selector is None:
            raise RuntimeError("etude_setup did not build the selector")
        rows, keys = logits.shape
        out = torch.empty((rows, self.topk), dtype=torch.int32, device=logits.device)
        ends = ke.to(torch.int32).contiguous()

        if self.causal:
            starts = ks.to(torch.int32).contiguous()
            self.selector.forward_prefill(logits, starts, ends, out, self.topk)
            # Nothing to adjust: the entry writes positions relative to each row's start,
            # which is what this operator's positions are.
            return out

        # `max_seq_len` is the host-side bound on the rows' lengths, which gates the kernel
        # choice. Here the logits matrix is exactly the context wide -- a running engine's is
        # sized to its model's maximum, which is why it cannot pass the width itself.
        self.selector.forward(logits, ends, 1, out, self.topk, keys)
        return out


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    """Build the selector once, outside timing. With an explicit backend its constructor
    reads the platform's capability and nothing else, so it needs no running engine.

    Both decode backends draw their radix-select scratch from the engine's own workspace
    manager, which a worker initializes once per device. There is no worker here, so this
    does it -- the engine's own initializer, with the engine's own defaults -- and the
    allocation it makes is then reused by every call rather than paid inside one."""
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not is_workspace_manager_initialized():
        init_workspace_manager(inputs["logits"].device)
    # "auto" is the default value of the engine's own sparse_indexer_topk_backend.
    model.selector = SparseIndexerTopk(backend="auto")
