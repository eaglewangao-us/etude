"""A card's INT8 matrix-multiply rate, in Triton (spec item gemm_int8).

A tiled matmul with int8 operands and an int32 accumulator (`tl.dot(.., out_dtype=tl.int32)`),
with no vendor-specific setting. The sweep covers the tile shape, the program order, the
launch shape and which axis of B is contiguous; the item reports the best layout, and the
record keeps the rate of each. On H20-3e at 12288 it reaches 121.4 TOP/s with an
N-contiguous B and 277.4 with a K-contiguous one (torch._int_mm: 77.5 and 183.3).

Every configuration's result is checked bit for bit against an exact reference before it is
timed: for operands in [-127, 127] and these K, an int32 accumulator holds each dot product
exactly (127 * 127 * 12288 < 2^31).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import triton
import triton.language as tl

CHECK_SIZE = 512  # the square the correctness check uses, large enough to span several tiles


@triton.jit
def _gemm_int8(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """C = A @ B for int8 A, B and int32 C. One program per output tile, grouped along M so
    that the programs in flight share B tiles in L2."""
    pid = tl.program_id(0)
    pid_m_count = tl.cdiv(M, BLOCK_M)
    pid_n_count = tl.cdiv(N, BLOCK_N)
    per_group = GROUP_M * pid_n_count
    group = pid // per_group
    first_m = group * GROUP_M
    group_m = min(pid_m_count - first_m, GROUP_M)
    pid_m = first_m + (pid % per_group) % group_m
    pid_n = (pid % per_group) // group_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # A masked load in this loop keeps the compiler from pipelining it: measured on
        # H20-3e the masked form stalls at 115 TOP/s. K is a multiple of BLOCK_K for every
        # square this item measures, so EVEN_K is the path that gets timed; the masked path
        # keeps the kernel correct for anything else.
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            left = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=offs_k[None, :] < left, other=0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < left, other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


class TritonInt8Gemm:
    """The tiled int8 matmul with a sweep of tile and launch shapes.

    The sweep is the same for every vendor; only the num_warps choices come from the backend.
    """

    def __init__(
        self,
        num_warps: tuple[int, ...] = (4, 8),
        num_stages: tuple[int, ...] = (3, 4, 6),
        label: str = "triton-int8-gemm",
    ) -> None:
        self.num_warps = tuple(num_warps)
        self.num_stages = tuple(num_stages)
        self.label = label

    def describe(self) -> dict[str, Any]:
        return {
            "impl": self.label,
            "language": "triton",
            "triton": triton.__version__,
            "accumulator": "int32",
            "num_warps": list(self.num_warps),
            "num_stages": list(self.num_stages),
        }

    # (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
    def configs(self) -> list[tuple[int, int, int, int, int, int]]:
        shapes = (
            (128, 256, 128),
            (128, 128, 128),
            (256, 128, 128),
            (128, 256, 256),
            (128, 128, 256),
            (64, 256, 256),
        )
        return [
            (m, n, k, 8, w, s)
            for (m, n, k) in shapes
            for w in self.num_warps
            for s in self.num_stages
            if w >= 8 or m * n <= 128 * 128  # a 128x256 tile on 4 warps spills more than it gains
        ]

    @staticmethod
    def key(cfg: tuple[int, int, int, int, int, int]) -> str:
        names = ("bm", "bn", "bk", "group", "warps", "stages")
        return ",".join(f"{n}={v}" for n, v in zip(names, cfg))

    def matmul(
        self, a: torch.Tensor, b: torch.Tensor, cfg: tuple[int, int, int, int, int, int]
    ) -> tuple[torch.Tensor, Callable[[], None], int]:
        """(out, launch, flops) for C = a @ b. `flops` counts 2mnk, as the other GEMM items do."""
        bm, bn, bk, group, warps, stages = cfg
        m, k = a.shape
        k2, n = b.shape
        assert k == k2 and a.dtype == torch.int8 and b.dtype == torch.int8
        c = torch.empty((m, n), dtype=torch.int32, device=a.device)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)

        def launch() -> None:
            _gemm_int8[grid](
                a,
                b,
                c,
                m,
                n,
                k,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                c.stride(0),
                c.stride(1),
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                GROUP_M=group,
                EVEN_K=(k % bk == 0),
                num_warps=warps,
                num_stages=stages,
            )

        return c, launch, 2 * m * n * k

    def check(
        self,
        dev: torch.device,
        cfg: tuple[int, int, int, int, int, int],
        k_contiguous: bool = False,
    ) -> None:
        """Raise unless this configuration's product is exact, on the given operand layout.
        The reference is an fp64 matmul on the host, which is exact for these operands (every
        partial sum is an integer below 2^31) and asks nothing of the card: a card without a
        usable fp64 matmul would otherwise fail every configuration on the reference rather
        than on the kernel. Called once per configuration and layout -- a kernel that is right
        on one square is right on the others, and a compile this card refuses fails here
        rather than once per size."""
        m = CHECK_SIZE
        a = torch.randint(-127, 128, (m, m), dtype=torch.int8, device=dev)
        b = torch.randint(-127, 128, (m, m), dtype=torch.int8, device=dev)
        if k_contiguous:
            b = b.t()
        c, launch, _ = self.matmul(a, b, cfg)
        launch()
        # On the host: a card without a usable fp64 matmul would otherwise fail every
        # configuration on the reference rather than on the kernel. 512 cubed takes a few ms.
        want = (a.cpu().to(torch.float64) @ b.cpu().to(torch.float64)).to(torch.int32)
        c = c.cpu()
        if not torch.equal(c, want):
            bad = int((c != want).sum())
            raise RuntimeError(
                f"int8 matmul config {self.key(cfg)} is wrong in {bad} of {m * m} elements: "
                "the kernel is not computing the product it is timed on"
            )
