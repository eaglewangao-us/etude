"""indexer_topk_fp32 through SGLang's own top-k: the DeepSeek-V4 top-k v2 kernel.

With the engine's defaults -- the sgl-kernel top-k backend, `SGLANG_DSA_FUSE_TOPK` on and
`SGLANG_OPT_USE_TOPK_V2` on -- the indexer's selection goes to this kernel through two entry
points, and this file calls the same two: the ragged one for a prefill chunk, whose rows each
select over their own window of a contiguous-KV score matrix, and the paged one for a decode
step, which fuses the selection with a gather through the indexer's page table.

The paged entry is handed an identity page table. Its documented mapping is
`table[row, p / page_size] * page_size + p % page_size`, so a table whose row is
`0, 1, 2, ...` maps every selected position to itself, which is the offset into the row's
window this operator's output names -- a decode row's window starting at column zero, the
offset and the column are the same thing there anyway. The gather still happens: which output
mode the kernel compiles is a template parameter resolved from whether a page table was
passed, so passing one -- identity or not --
builds and runs the same instantiation the engine runs, over a table of the same width. The
alternative the kernel offers, passing no table at all, compiles the gather out and would
time a kernel the engine never launches.

The plan the paged entry needs is built per call rather than in `etude_setup`. It is
`plan_topk_v2` over the same lengths the transform receives, and those lengths come from the
key range, which is an input: `etude_setup` runs with the non-weight inputs zeroed, so a plan
prepared there would be a plan for empty rows. A server builds it once per forward and every
indexer layer in that step reads the one plan, so this call carries per layer what the engine
pays once per step -- 21 or 45 times as often, by the layer counts of the two models here.
That is the same gap the scoring operator's decode schedule has, and for the same reason.

`logits` is written in place by the ragged entry -- the few columns ahead of each row's
window that its aligned read base pulls in. Those columns belong to no row this call selects
for and the operator does not declare them written, so nothing compares them; every run here
is handed its own copy of the inputs, and the write lands in the same columns every time.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "sglang/DeepSeek-V4 top-k v2"
ETUDE_STATE = "native"
ETUDE_NOTE = (
    "引擎默认路径：sgl-kernel 后端、SGLANG_DSA_FUSE_TOPK 与 SGLANG_OPT_USE_TOPK_V2 均默认开，"
    "prefill 走 ragged 入口、decode 走 paged 入口（页表变换与选择融合在一次下发里）。"
    "paged 入口喂恒等页表，按其文档的映射公式等于原位，gather 照常执行、与引擎同一个模板实例"
)

# The pool page size the indexer's own table uses.
PAGE_SIZE = 64


class Model(nn.Module):
    def __init__(self, topk: int, causal: int = 0) -> None:
        super().__init__()
        self.topk = int(topk)
        self.causal = bool(int(causal))
        self.table: torch.Tensor | None = None
        self.offsets: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
        rows, keys = logits.shape
        if logits.dtype != torch.float32 or logits.stride(1) != 1 or logits.stride(0) % 4 != 0:
            raise RuntimeError(
                "the v2 kernel takes fp32 scores with unit row stride and a row stride that is "
                f"a multiple of 4, got {logits.dtype} with strides {logits.stride()}"
            )
        lengths = (ke.to(torch.int32) - ks.to(torch.int32)).contiguous()
        out = torch.empty((rows, self.topk), dtype=torch.int32, device=logits.device)

        if self.causal:
            from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

            # The kernel writes `selected_position + out_offsets[i]`. The engine's own
            # convention is out_offsets == row_starts, which makes that the column; this
            # operator's positions are offsets into the window, so the offsets are zero. The
            # add happens either way, over the same tensor, so this costs the kernel nothing
            # and spares the other engine a pass it would otherwise need to undo.
            if self.offsets is None or self.offsets.shape[0] != rows:
                raise RuntimeError("etude_setup did not build the output offsets for this shape")
            topk_transform_ragged_v2(
                logits,
                lengths,
                out_offsets=self.offsets,
                out_indices=out,
                row_starts=ks.to(torch.int32).contiguous(),
            )
            return out

        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2, topk_transform_paged_v2

        if self.table is None or self.table.shape[0] != rows:
            raise RuntimeError("etude_setup did not build the page table for this shape")
        if self.table.shape[1] != -(-keys // PAGE_SIZE):
            raise RuntimeError("the page table does not cover this shape's keys")
        plan = plan_topk_v2(lengths)
        topk_transform_paged_v2(logits, lengths, self.table, out, PAGE_SIZE, plan)
        return out


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    """The identity page table the decode entry needs, and the zero offsets the prefill entry
    writes its positions against. Both depend on the shape alone, which is why they can be
    built here at all: every non-weight input is zeroed while this runs, so anything derived
    from the key range -- the plan, above all -- cannot be."""
    rows, keys = inputs["logits"].shape
    if model.causal:
        model.table = None
        model.offsets = torch.zeros(rows, dtype=torch.int32, device=inputs["logits"].device)
        return
    model.offsets = None
    pages = -(-keys // PAGE_SIZE)
    model.table = (
        torch.arange(pages, dtype=torch.int32, device=inputs["logits"].device)
        .unsqueeze(0)
        .expand(rows, pages)
        .contiguous()
    )
