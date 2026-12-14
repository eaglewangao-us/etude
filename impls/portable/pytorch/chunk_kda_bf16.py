"""chunk_kda_bf16 with nothing but PyTorch's own operators.

Needs no inference framework, so it runs wherever etude runs: the place to start on a new
card, and the framework-free point of comparison next to the engines' chunked kernels. PyTorch
decides which kernels run and how many.

The chunked delta rule in chunks of 64 tokens per sequence: the intra-chunk scores and the
inverse of the unit lower-triangular system are formed in fp32 for many chunks at once, then
the chunks of a sequence run one after another for the state they carry. The matrix
multiplies take bf16 operands with fp32 accumulation, the precision the engines' chunked
kernels feed their tensor cores: w, u, v_new = u - w S and the output (one product over the
concatenated [q e^g | Aqk] and [S ; v_new]) each round once, and the carried state stays fp32.
The state is read from and written back to the slots `state_indices` names.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ETUDE_NAME = "pytorch/kda-chunk-eager"
ETUDE_STATE = "native"
ETUDE_NOTE = "只用 PyTorch 自带算子写的 KDA 分块 prefill（块长 64），不依赖任何推理框架；矩阵乘 bf16 操作数、fp32 累加，块间状态 fp32"

LOWER_BOUND = -5.0
L2_EPS = 1e-6
CHUNK = 64
SCORE_BYTES = 256 << 20  # the pairwise decay tensor of a group of chunks, at most


class Model(nn.Module):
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
        qkv: torch.Tensor,
        g_raw: torch.Tensor,
        b_raw: torch.Tensor,
        ssm_state: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        h, d = self.h, self.d
        t = qkv.shape[0]
        bf = qkv.dtype
        q, k, v = qkv.split(h * d, dim=-1)

        gate = g_raw.float().view(t, h, d) + dt_bias.view(1, h, d)
        gate = LOWER_BOUND * torch.sigmoid(a_log.exp().view(1, h, 1) * gate)
        beta = torch.sigmoid(b_raw.float())

        def l2(x: torch.Tensor) -> torch.Tensor:
            x = x.float().reshape(t, h, d)
            return (x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + L2_EPS)).to(bf)

        qn, kn = l2(q), l2(k)
        vv = v.reshape(t, h, d)
        out = torch.empty((t, h, d), dtype=bf, device=qkv.device)
        bounds, slots = self._layout(cu_seqlens, state_indices)
        for seq, slot in enumerate(slots):
            lo, hi = bounds[seq], bounds[seq + 1]
            if hi > lo:
                out[lo:hi] = self._sequence(
                    qn[lo:hi], kn[lo:hi], vv[lo:hi], gate[lo:hi], beta[lo:hi], ssm_state, slot
                )
        return out.view(t, h * d)

    def _sequence(self, q, k, v, g, beta, pool, slot):
        """One sequence of L tokens: q, k, v [L, H, D] bf16, g [L, H, D] and beta [L, H]
        fp32. Writes its final state into pool[slot]; returns its output [L, H, D] bf16."""
        h, d = self.h, self.d
        length = q.shape[0]
        nc = -(-length // CHUNK)
        pad = nc * CHUNK - length

        def chunks(x: torch.Tensor) -> torch.Tensor:
            # padded tokens carry k = v = 0, beta = 0 and a log decay of 0: they add nothing
            x = torch.nn.functional.pad(x, (0, 0) * (x.dim() - 1) + (0, pad))
            return x.view(nc, CHUNK, *x.shape[1:]).transpose(1, 2)  # [nc, H, C, ...]

        qc, kc, vc, gc, bc = (chunks(x) for x in (q, k, v, g, beta))
        gc = gc.cumsum(2)  # decay accumulated within each chunk
        qf, kf = qc.float(), kc.float()
        causal = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).tril()
        strict = causal.tril(-1)
        eye = torch.eye(CHUNK, device=q.device)

        a = torch.empty((nc, h, CHUNK, CHUNK), device=q.device)
        aqk = torch.empty_like(a)
        group = max(1, SCORE_BYTES // (h * CHUNK * CHUNK * d * 4))
        for c0 in range(0, nc, group):
            c1 = min(c0 + group, nc)
            g_ = gc[c0:c1]
            # exp(gc_i - gc_j) for j <= i; masked before the exp, where it would overflow
            dg = (g_.unsqueeze(3) - g_.unsqueeze(2)).masked_fill(~causal[..., None], 0).exp()
            a[c0:c1] = torch.einsum("chik,chjk,chijk->chij", kf[c0:c1], kf[c0:c1], dg)
            aqk[c0:c1] = torch.einsum("chik,chjk,chijk->chij", qf[c0:c1], kf[c0:c1], dg)
            del dg
        a = (a * bc.unsqueeze(-1)).masked_fill(~strict, 0)
        tinv = torch.linalg.solve_triangular(eye + a, eye.expand_as(a), upper=False)
        tinv = (tinv * bc.unsqueeze(-2)).to(q.dtype)
        w = tinv @ (kf * gc.exp()).to(q.dtype)  # bf16 operands, fp32 accumulation, bf16 out
        u = tinv @ vc
        scale = d**-0.5
        qg = (qf * (scale * gc.exp())).to(q.dtype)
        aqk = (aqk.masked_fill(~causal, 0) * scale).to(q.dtype)
        last = gc[:, :, -1:, :]  # [nc, H, 1, K]
        kd = (kf * (last - gc).exp()).to(q.dtype).transpose(-1, -2)  # [nc, H, K, C]
        decay = last.transpose(-1, -2).exp()  # [nc, H, K, 1]

        o = torch.empty((nc, h, CHUNK, d), dtype=q.dtype, device=q.device)
        s = pool[slot].transpose(-1, -2).float()  # [H, K, V]
        for c in range(nc):
            hb = s.to(q.dtype)
            v_new = torch.baddbmm(u[c], w[c], hb, alpha=-1)  # u - w S, rounded once
            o[c] = torch.cat([qg[c], aqk[c]], -1) @ torch.cat([hb, v_new], -2)
            s = s * decay[c] + kd[c].float() @ v_new.float()  # exact bf16 products in fp32
        pool[slot] = s.transpose(-1, -2).to(pool.dtype)
        return o.transpose(1, 2).reshape(nc * CHUNK, h, d)[:length]
