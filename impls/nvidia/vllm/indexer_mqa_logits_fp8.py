"""indexer_mqa_logits_fp8 the way vLLM runs it in its sparse-attention indexer.

Read from vLLM v0.35.0. The kernels underneath are the same two DeepGEMM ones SGLang calls,
but vLLM reaches them through its own wrappers, which is why this is a code path of its own
rather than a copy: `vllm.utils.deep_gemm.fp8_fp4_mqa_logits` for a prefill chunk and
`fp8_fp4_paged_mqa_logits` for a decode step, both unified FP8/FP4 entry points that take the
query as a `(values, scales)` pair (vllm/model_executor/layers/sparse_attn_indexer.py:1077
and :1294). vLLM does not ship the `deep_gemm` package; the implementations come from its own
lazily bound wrappers, and the indexer refuses to build on CUDA without them
(sparse_attn_indexer.py:1464).

Two differences from SGLang's wrappers that this call shows:

- `max_seqlen_k` is required here, not defaulted;
- there is no `clean_logits` flag. The engine masks nothing at this call, leaving the invalid
  positions of a prefill chunk to the top-k that reads the logits next, which takes each row's
  end with it. The operator's output is the -inf form, so this call writes that mask itself.
  A decode step needs none: every row covers its whole context.

The query's quantization and the gate folding are the engine's own fused kernel
(`fused_indexer_q_rope_quant`, sparse_attn_indexer.py:341), called here with a rotation that
is the identity -- cos 1, sin 0. On the GLM-5.3 shapes the engine would rotate the query's
first 64 dimensions in this same kernel, which is a stage outside this operator, and the
identity leaves the rest of the kernel exactly what the operator asks for: the amax over the
head, a scale on the ue8m0 grid, the saturating cast, and the gate multiplied by that scale,
the softmax scale and the head-count scale (:337). The rotation is exact at the identity --
the kernel rounds its result through bf16, and the query is bf16 already -- so nothing of the
measured arithmetic is changed by standing it down.

The paged cache is built once in `etude_setup`, outside timing, as in the SGLang path and for
the same reason: in the engine it is the KV pool's own buffer, paged before the indexer runs.
Its layout is the kernel's -- 64 keys to a page, their 128 e4m3 bytes first and their fp32
scales after -- and vLLM states it as `[num_blocks, block_size, 1, D+4]` in the wrapper's own
documentation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "vllm/sparse-attention indexer MQA logits"
ETUDE_STATE = "native"
ETUDE_NOTE = (
    "vLLM 的稀疏注意力索引器打分：prefill 走 fp8_fp4_mqa_logits，decode 走 "
    "fp8_fp4_paged_mqa_logits，都是 vLLM 自己的 FP8/FP4 统一封装，kernel 与 SGLang 同源但"
    "调用层不同；量化与 gate 折叠用引擎自己的融合 kernel，旋转置为恒等。"
)
ETUDE_COMPUTE_FORMAT = "fp8"

PAGE_TOK = 64
TOK_STRIDE = 132
ROPE_HALF = 32


def _pack_pages(k: torch.Tensor, k_scale: torch.Tensor) -> torch.Tensor:
    """The indexer cache as the kernel addresses it: [pages, 64, 1, 132].

    A page holds all of its keys' value bytes and then all of their scale bytes, not one key's
    value and scale interleaved with the next's.
    """
    keys, dim = k.shape
    if dim + 4 != TOK_STRIDE:
        # The kernel's stride is 128 value bytes plus one fp32 scale. A different head width
        # would need a kernel built for it; silently packing to this one reads back as garbage
        # rather than as an error, so refuse here instead.
        raise RuntimeError(f"head width {dim} does not match the kernel's {TOK_STRIDE - 4}")
    pages = -(-keys // PAGE_TOK)
    pad = pages * PAGE_TOK - keys
    vals = k.view(torch.uint8)
    scales = k_scale.to(torch.float32).view(torch.uint8).reshape(keys, 4)
    if pad:
        vals = torch.cat([vals, torch.zeros(pad, dim, dtype=torch.uint8, device=k.device)])
        scales = torch.cat([scales, torch.zeros(pad, 4, dtype=torch.uint8, device=k.device)])
    buf = torch.empty((pages, PAGE_TOK * (dim + 4)), dtype=torch.uint8, device=k.device)
    buf[:, : PAGE_TOK * dim] = vals.reshape(pages, PAGE_TOK * dim)
    buf[:, PAGE_TOK * dim :] = scales.reshape(pages, PAGE_TOK * 4)
    return buf.view(pages, PAGE_TOK, 1, TOK_STRIDE)


class Model(nn.Module):
    def __init__(self, causal: int = 0) -> None:
        super().__init__()
        self.causal = bool(int(causal))
        self.pages: torch.Tensor | None = None
        self.table: torch.Tensor | None = None
        self.identity: torch.Tensor | None = None
        self.positions: torch.Tensor | None = None
        self.sm_count: int | None = None
        self.quant = None

    def _quantize(self, q: torch.Tensor, gate: torch.Tensor):
        if self.quant is None or self.positions is None or self.identity is None:
            raise RuntimeError("etude_setup did not run: the quantizer has no rotation to use")
        rows, heads, dim = q.shape
        return self.quant(
            self.positions.expand(rows),
            q.contiguous(),
            self.identity.expand(rows, self.identity.shape[1]),
            gate.contiguous(),
            dim**-0.5,
            heads**-0.5,
            True,
        )

    def forward(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
    ) -> torch.Tensor:
        from vllm.utils.deep_gemm import (
            fp8_fp4_mqa_logits,
            fp8_fp4_paged_mqa_logits,
            get_paged_mqa_logits_metadata,
        )

        rows, heads, dim = q.shape
        keys = k.shape[0]
        q8, w = self._quantize(q, gate)

        if self.causal:
            out = fp8_fp4_mqa_logits(
                (q8, None), (k, k_scale.to(torch.float32)), w, ks, ke, keys
            )
            # This wrapper has no `clean_logits`, so the -inf outside each row's range is
            # written here. Two fills rather than one mask: each holds a single [rows, keys]
            # bool at a time instead of the four a combined expression would keep alive, which
            # on the largest prefill shape is the difference between one temporary and four of
            # 4 GiB. The cost that remains -- two passes over the logits, one per bound -- is
            # this path's own: the engine leaves the invalid positions to the top-k, which
            # takes each row's end with it, and gets the mask for nothing. On a distribution
            # whose rows all start at zero the second pass writes nothing and reads the whole
            # matrix anyway.
            pos = torch.arange(keys, device=q.device).unsqueeze(0)
            out.masked_fill_(pos >= ke.reshape(-1, 1), float("-inf"))
            out.masked_fill_(pos < ks.reshape(-1, 1), float("-inf"))
            return out

        if self.pages is None or self.pages.shape[0] != -(-keys // PAGE_TOK):
            raise RuntimeError("etude_setup did not build the paged cache for this shape")
        if self.table is None or self.table.shape[0] != rows:
            raise RuntimeError("etude_setup did not build the decode state for this shape")
        if self.sm_count is None:
            self.sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
        # Inside the call, not setup. A server computes this schedule once a step for every
        # indexer layer in it, so this call carries per layer what the engine pays once; it
        # cannot be hoisted, because the context lengths are an activation and etude zeroes
        # every non-weight input during setup so that no implementation can precompute from
        # their values.
        ctx = ke.to(torch.int32).reshape(-1, 1).contiguous()
        schedule = get_paged_mqa_logits_metadata(ctx, PAGE_TOK, self.sm_count)
        out = fp8_fp4_paged_mqa_logits(
            (q8.view(rows, 1, heads, dim), None),
            self.pages,
            w,
            ctx,
            self.table,
            schedule,
            self.table.shape[1] * PAGE_TOK,
        )
        return out[:, :keys]


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    from vllm.model_executor.layers.sparse_attn_indexer import fused_indexer_q_rope_quant

    q = inputs["q"]
    rows = q.shape[0]
    dev = q.device
    model.quant = fused_indexer_q_rope_quant
    # One row of cos 1, sin 0, read by every query row: the kernel's rotary stage is outside
    # this operator and the identity stands it down exactly, the query being bf16 already.
    model.identity = torch.zeros(1, 2 * ROPE_HALF, dtype=torch.float32, device=dev)
    model.identity[:, :ROPE_HALF] = 1.0
    model.positions = torch.zeros(1, dtype=torch.int64, device=dev)
    if not model.causal:
        model.pages = _pack_pages(inputs["k"], inputs["k_scale"])
        pages = model.pages.shape[0]
        # Only the key cache and its table. The cache is a weight, so etude leaves it alone
        # during setup; every other input is zeroed, so nothing taken from the context lengths
        # can be prepared here.
        model.table = torch.arange(pages, dtype=torch.int32, device=dev).repeat(rows, 1)
