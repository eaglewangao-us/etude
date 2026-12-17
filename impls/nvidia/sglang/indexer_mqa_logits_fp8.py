"""indexer_mqa_logits_fp8 the way SGLang runs it in its DSA indexer.

Read from SGLang v1.0.0. The indexer scores a prefill chunk and a decode step with two
different kernels, and this takes each where the engine takes it
(python/sglang/srt/layers/attention/dsa/dsa_indexer.py:1987 and :1759):

- a prefill chunk goes to `fp8_mqa_logits(q, (k, k_scale), weights, ks, ke)` over the
  chunk's flat keys. The engine passes `clean_logits=False` and leaves the invalid positions
  to the top-k that reads the logits next; this asks for `True`, because the operator's
  output is the -inf form and this flag is the kernel's own way of writing it. The call
  therefore pays for a fill the engine defers by one call;
- a decode step goes to `fp8_paged_mqa_logits` over the indexer cache's pages, with the
  per-row context lengths, a page table and the kernel's schedule metadata.

Which one a call is comes from the shape's `causal`, not from the data: the boundary
distribution rewrites some rows' ranges, so ranges alone cannot say.

The engine hands the kernel the gate with three factors already folded in -- the head-count
scale, the query row's own quantization scale and the softmax scale -- and that folding is
in this call because the query's quantization is (.../dsa/dsa_indexer.py:728-760). The
32-head padding the engine applies for DeepGEMM is a no-op at 32 heads, which is what both
GLM models have (.../dsa/dsa_indexer.py:1279-1288).

The paged cache is built once in `etude_setup`, outside timing. In the engine it is the KV
pool's own buffer, already paged before the indexer ever runs, so packing it is setup, not
part of the call; counting it in would charge this operator for work the engine does not do
here. Its layout is the kernel's, not a configuration: 64 keys to a page, their 128 e4m3 bytes
first and their fp32 scales after, 8448 bytes to a page, fixed in paged_mqa_logits.cuh as
PAGE_TOK and TOK_STRIDE and asserted rather than negotiated ("only support page size 64",
.../dsa/dsa_indexer.py:1492).
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "sglang/DSA indexer MQA logits"
ETUDE_STATE = "native"
ETUDE_NOTE = (
    "SGLang 的 DSA 索引器打分：prefill 走 fp8_mqa_logits（ragged），引擎传 clean_logits=False 把遮罩"
    "留给下一步的 top-k，这里传 True 以写出算子要求的 -inf；decode 走 fp8_paged_mqa_logits（分页缓存，"
    "页内先放 64 个键的值、再放 64 个 scale）；分页和调度元数据都在 etude_setup 里建、不计时"
)
ETUDE_COMPUTE_FORMAT = "fp8"

# paged_mqa_logits.cuh: PAGE_TOK and TOK_STRIDE (128 K bytes + 4 scale). The kernel's own
# constants; SGLang asserts page_size == 64 rather than passing one of its choosing.
PAGE_TOK = 64
TOK_STRIDE = 132


def _quant_and_gate(q: torch.Tensor, gate: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The engine's own quantizer and gate fold, in one launch.

    `indexer_q_quant_head_gate` is the kernel SGLang runs for an indexer whose query carries no
    rotary part (`_fused_q_quant`'s `skip_rope` branch, .../dsa/dsa_indexer.py:1338-1341), and
    it is exactly this operator's two stages: e4m3 on the ue8m0 grid per row per head, then the
    gate multiplied by that scale, by the head-count scale it applies itself and by the softmax
    scale it is handed. The rotary branch of the same call fuses two further stages that this
    operator does not include, which is why this one is the faithful entry point rather than
    the other. Writing these stages out in eager torch instead would add about ten launches to
    every call and an fp32 copy of the query to every prefill, and would charge this path for
    work the engine does not do.

    Two things this kernel settles, measured against a reference that folds the gate in fp32:
    its e4m3 bytes are identical, and its gate is up to 0.4 % away, because it rounds
    `gate * heads**-0.5` through bf16 before applying the two remaining factors -- its own
    docstring says so. That rounding is this kernel's, and this kernel is the engine's own on
    every model whose indexer has no rotary part, the Flash models among them. On GLM-5.3 the
    engine's query kernel is the rotary one instead, a JIT CUDA kernel whose gate arithmetic is
    not visible from Python and which cannot be called with its rotary stage stood down -- an
    identity rotation through its cache layout does not reproduce the plain quantization. So on
    those shapes the quantization measured here is the engine's no-rotary kernel standing in
    for the rotary one's first stage, and the 0.4 % is not evidence about the kernel the engine
    would have run there.
    """
    from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate

    q8, w = indexer_q_quant_head_gate(q.contiguous(), gate.contiguous(), dim**-0.5, "ue8m0")
    return q8, w.reshape(w.shape[0], w.shape[1])


def _pack_pages(k: torch.Tensor, k_scale: torch.Tensor) -> torch.Tensor:
    """The flat cache as the indexer's pool stores it, which is how the kernel reads it.

    A page is block-separated, not interleaved: "Each physical page stores all key bytes
    followed by all scale bytes" (SGLang srt/mem_cache/index_key_cache.py, move()). So a page
    is 64 keys of 128 e4m3 bytes, then 64 fp32 scales -- 8448 bytes either way, which is why
    writing it interleaved at a 132-byte stride reads back as garbage rather than as an error.
    The 4-D view the engine then takes of it is a shape the kernel accepts, not a description
    of the bytes (dsa_indexer.py:1578).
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
        z = torch.zeros(pad, dim, dtype=torch.uint8, device=k.device)
        vals = torch.cat([vals, z])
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
        self.block_table: torch.Tensor | None = None
        self.sm_count: int | None = None

    def _decode_state(self, k: torch.Tensor, rows: int):
        pages = self.pages
        table = self.block_table
        if pages is None or pages.shape[0] != -(-k.shape[0] // PAGE_TOK):
            # The exact page count, not a lower bound: a cache built for more keys would make
            # the table wider and the kernel would be given a longer context than there is.
            raise RuntimeError("etude_setup did not build the paged cache for this shape")
        if table is None or table.shape[0] != rows:
            # Every row of these shapes carries the same context, so every row reads the
            # same pages in order; a server's table differs per request and is built the
            # same way, one page id per column.
            table = (
                torch.arange(pages.shape[0], dtype=torch.int32, device=k.device)
                .unsqueeze(0)
                .expand(rows, pages.shape[0])
                .contiguous()
            )
            self.block_table = table
        return pages, table

    def forward(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
    ) -> torch.Tensor:
        import deep_gemm

        rows, heads, dim = q.shape
        q8, w = _quant_and_gate(q, gate, dim)
        if self.causal:
            # clean_logits=True: the operator's output is -inf outside each row's range, and
            # this is the kernel's own way of writing it. The engine passes False and leaves
            # the masking to the top-k it calls next, which is the operator after this one.
            return deep_gemm.fp8_mqa_logits(
                q8, (k, k_scale.to(torch.float32)), w, ks, ke, clean_logits=True
            )
        pages, table = self._decode_state(k, rows)
        if self.sm_count is None:
            self.sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
        # The context lengths as the engine passes them, [rows, 1] (dsa_indexer.py:1566), and
        # the kernel's schedule over them -- both inside the call, not setup. A server builds
        # the schedule once a step and every indexer layer in it reads that one
        # (dsa_indexer.py:1508-1511, falling back to building its own at :1569-1572), so this
        # call carries per layer what the engine pays once per step. It cannot be moved: the
        # lengths are an activation, and etude zeroes every non-weight input during setup
        # precisely so that an implementation cannot precompute from their values.
        ctx = ke.to(torch.int32).reshape(-1, 1).contiguous()
        schedule = deep_gemm.get_paged_mqa_logits_metadata(ctx, PAGE_TOK, self.sm_count)
        # q is [batch, next_n, heads, dim] here while the gate stays flat over batch*next_n,
        # which is how the engine chunks them (dsa_indexer.py:1605, :1634). A decode step's
        # rows are already one per draft token, so next_n is 1.
        out = deep_gemm.fp8_paged_mqa_logits(
            q8.view(rows, 1, heads, dim),
            pages,
            w,
            ctx,
            table,
            schedule,
            table.shape[1] * PAGE_TOK,
            # The paged kernel asserts `not clean_logits`; it cannot write the -inf form. It
            # does not have to: a decode step's rows each cover their whole context, so there
            # is nothing outside a range to write. The columns past the context are the page
            # padding, which is why the result is cut back to the keys that exist.
            clean_logits=False,
        )
        return out[:, : k.shape[0]]


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    if not model.causal:
        # Only the key cache is built here. It is a weight, so etude leaves it alone during
        # setup; everything else is zeroed, which is why nothing derived from the context
        # lengths can be prepared here.
        model.pages = _pack_pages(inputs["k"], inputs["k_scale"])
        model.block_table = None
