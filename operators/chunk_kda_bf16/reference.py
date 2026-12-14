"""KDA prefill reference implementation: the chunked delta rule over whole sequences.

One KDA layer's chunked core in a prefill step, as both engines call it: from the short
convolution's output (q | k | v packed in one row, as the convolution writes it) and the raw
gate and beta inputs to the core output that the
gated RMSNorm reads, with each sequence's recurrent state read from its pool slot and the
final state written back. Inside: the decay gate, beta, the L2 normalisation of q and k, and
the delta rule. The convolution before (causal_conv1d_bf16) and the norm after
(gated_rms_norm_bf16) are other operators. Pure PyTorch.

The delta rule is evaluated in its chunked form (chunks of 64 tokens, never straddling two
sequences), the form FLA writes as `naive_chunk_kda` and the engines' kernels implement: per
chunk, the intra-chunk scores, the inverse of the unit lower-triangular system, w and u, the
corrected values v_new = u - w S, the output (q e^g) S + Aqk v_new, and the state carried to
the next chunk. In exact arithmetic it is the token-by-token recurrence (S *= exp(g);
v' = (v - S k) beta; S += v' k^T; o = S q): chunking is an implementation choice, not a
semantic property; tests/test_kda.py holds the two together at fp64.

Everything accumulates in promote_types(qkv.dtype, float32): bf16 inputs in fp32, float64
inputs stay float64 end to end (the golden run).

Two classes, the golden and the same-precision reference kept apart:
- `Model` keeps every intermediate in the accumulation precision. Run on fp64 inputs it is the
  golden; run on the bf16 inputs it is what `etude check` holds to the thresholds.
- `Bench`, the same-precision reference, rounds to the working dtype what a chunked
  implementation feeds its matrix multiplies: the normalised q and k, the gate-factored q and
  k that form the intra-chunk scores between 16-token sub-blocks, the inverted intra-chunk
  system, w and u, the state copy each chunk reads, v_new, the decayed q and k and the
  intra-chunk scores. Accumulation and the carried state stay fp32. Held to the token-by-
  token fp32 recurrence, SGLang's Triton chunk_kda fails the standard on these roundings
  alone (on H20, 2026-12-12:
  every case and distribution tried), while against Bench it passes with its error at Bench's
  own. An implementation that rounds the carried state itself to bf16 does not (vLLM's
  FlashKDA on SM90 does: see shapes.md). At fp64 the rounding is a no-op, so Bench and Model
  give the same golden.

The recurrent state sits in a pool of slots, [slots, H, V, K] fp32 as both engines keep it;
`state_indices` names each sequence's slot and `cu_seqlens` where each sequence starts in the
packed token dimension. Slots the index does not name are left alone.
"""

from __future__ import annotations

import torch
import torch.nn as nn

CHUNK = 64  # FLA's chunk size (FLA_CHUNK_SIZE; SGLang's chunk_kda)
SUB = 16  # the sub-chunk the intra-chunk scores are formed in (FLA's chunk_kda intra kernels)
L2_EPS = 1e-6  # inside the square root, both engines
LOWER_BOUND = -5.0  # linear_attn_config.gate_lower_bound, both models


class Model(nn.Module):
    # round what a chunked implementation feeds its matrix multiplies (Bench)
    round_operands = False

    def __init__(self, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.h = int(num_heads)
        self.d = int(head_dim)
        self._cached: tuple | None = None

    def _layout(self, cu_seqlens: torch.Tensor, state_indices: torch.Tensor) -> tuple:
        """The sequences' boundaries and slots on the host. Read once and kept while the same
        two tensors come back unmodified, as an engine reads its per-step metadata once for
        all layers (FLA's tensor_cache does the same for SGLang's chunk indices): a timed
        replay then copies nothing back from the device, which graph capture forbids."""
        key = (cu_seqlens._version, state_indices._version)
        c = self._cached
        if c is None or c[0] is not cu_seqlens or c[1] is not state_indices or c[2] != key:
            bounds = [int(x) for x in cu_seqlens.tolist()]
            c = self._cached = (cu_seqlens, state_indices, key, bounds, state_indices.tolist())
        return c[3], c[4]

    def forward(
        self,
        qkv: torch.Tensor,  # [T, 3*H*D] bf16, the convolution's output q | k | v (after SiLU)
        g_raw: torch.Tensor,  # [T, H*D] bf16, the decay gate's input (f_b output)
        b_raw: torch.Tensor,  # [T, H] bf16, beta's input
        ssm_state: torch.Tensor,  # [slots, H, D, D] fp32 pool as [H, V, K], updated in place
        a_log: torch.Tensor,  # [H] fp32
        dt_bias: torch.Tensor,  # [H*D] fp32
        state_indices: torch.Tensor,  # [N] int32, each sequence's slot
        cu_seqlens: torch.Tensor,  # [N + 1] int32, where each sequence starts
    ) -> torch.Tensor:
        h, d = self.h, self.d
        work = qkv.dtype
        acc = torch.promote_types(work, torch.float32)
        t = qkv.shape[0]
        q, k, v = qkv.split(h * d, dim=-1)

        def r(x: torch.Tensor) -> torch.Tensor:
            """An operand of a matrix multiply, in the working dtype (Bench only)."""
            return x.to(work).to(acc) if self.round_operands else x

        # the decay gate per head and K channel, in natural-log space; beta
        gate = g_raw.to(acc).reshape(t, h, d) + dt_bias.to(acc).reshape(1, h, d)
        gate = LOWER_BOUND * torch.sigmoid(torch.exp(a_log.to(acc)).reshape(1, h, 1) * gate)
        beta = torch.sigmoid(b_raw.to(acc))  # [T, H]

        # L2 normalisation of q and k over K; the q scale is applied in the products
        def l2(x: torch.Tensor) -> torch.Tensor:
            x = x.to(acc).reshape(t, h, d)
            return r(x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + L2_EPS))

        qn, kn = l2(q), l2(k)
        vv = v.to(acc).reshape(t, h, d)
        scale = d**-0.5

        out = torch.empty((t, h, d), dtype=acc, device=qkv.device)
        bounds, slots = self._layout(cu_seqlens, state_indices)
        for seq, slot in enumerate(slots):
            s = ssm_state[slot].to(acc).transpose(-1, -2)  # [H, K, V]
            for c0 in range(bounds[seq], bounds[seq + 1], CHUNK):
                c1 = min(c0 + CHUNK, bounds[seq + 1])
                out[c0:c1], s = self._chunk(
                    qn[c0:c1], kn[c0:c1], vv[c0:c1], gate[c0:c1], beta[c0:c1], s, scale, r
                )
            ssm_state[slot] = s.transpose(-1, -2).to(ssm_state.dtype)
        out = out.reshape(t, h * d)
        return out if acc == torch.float64 else out.to(work)

    @staticmethod
    def _chunk(q, k, v, g, beta, s, scale, r):
        """One chunk of n tokens, all heads: q, k, v, g [n, H, D], beta [n, H], the carried
        state s [H, K, V]. Returns the chunk's output [n, H, V] and the next state."""
        q, k, v, g = (x.transpose(0, 1) for x in (q, k, v, g))  # [H, n, D]
        beta = beta.transpose(0, 1)  # [H, n]
        n = q.shape[1]
        gc = g.cumsum(1)  # [H, n, K], decay accumulated within the chunk
        eye = torch.eye(n, dtype=q.dtype, device=q.device)
        causal = torch.ones(n, n, dtype=torch.bool, device=q.device).tril(0)
        strict = causal.tril(-1)

        # The intra-chunk scores x_i . k_j e^(gc_i - gc_j), j <= i, in 16-token sub-blocks:
        # within a sub-block exactly (exp(gc_i - gc_j) <= 1, gc only falls; the upper
        # triangle is masked before the exp, where it would overflow); below it as a matrix
        # multiply of x e^(gc - gr) and k e^(gr - gc), both factors <= 1 with gr the row
        # sub-block's first token, its operands in the working dtype
        dg = gc.unsqueeze(2) - gc.unsqueeze(1)  # [H, n(i), n(j), K]
        dg = dg.masked_fill(~causal.unsqueeze(-1), 0.0).exp()

        def scores(x: torch.Tensor) -> torch.Tensor:
            sc = torch.einsum("hik,hjk,hijk->hij", x, k, dg)
            for i0 in range(SUB, n, SUB):
                i1 = min(i0 + SUB, n)
                gr = gc[:, i0 : i0 + 1]
                left = r(x[:, i0:i1] * (gc[:, i0:i1] - gr).exp())
                right = r(k[:, :i0] * (gr - gc[:, :i0]).exp())
                sc[:, i0:i1, :i0] = left @ right.transpose(-1, -2)
            return sc

        # (I + strictly-lower(beta_i k_i . k_j e^(gc_i - gc_j)))^-1 diag(beta): w, u
        a = (scores(k) * beta.unsqueeze(-1)).masked_fill(~strict, 0.0)
        tinv = torch.linalg.solve_triangular(eye + a, eye.expand_as(a), upper=False)
        tinv = r(tinv * beta.unsqueeze(1))
        w = r(tinv @ r(k * gc.exp()))
        u = r(tinv @ r(v))

        # the state as this chunk reads it; the corrected values; the output
        h = r(s)
        v_new = r(u - w @ h)
        aqk = scores(q).masked_fill(~causal, 0.0) * scale
        o = r(q * (scale * gc.exp())) @ h + r(aqk) @ v_new

        # carry the state across the chunk: decay to its last token, add its updates
        last = gc[:, -1:, :]  # [H, 1, K]
        s = s * last.transpose(1, 2).exp() + r(k * (last - gc).exp()).transpose(1, 2) @ v_new
        return o.transpose(0, 1), s


class Bench(Model):
    """The same-precision reference: Model, rounding what a chunked implementation feeds
    its matrix multiplies to the working dtype (see the module docstring)."""

    round_operands = True
