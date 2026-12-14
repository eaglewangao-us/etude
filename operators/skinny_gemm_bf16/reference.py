"""Dense bf16 GEMM reference implementation on the decode step's few rows,
y = x @ weight.T. Pure PyTorch; the same computation as gemm_bf16's.

Accumulation dtype is promote_types(x.dtype, float32): bf16 inputs accumulate in fp32
(the same-precision reference), float64 inputs stay in float64 end to end (the golden run).
The output is bf16, or fp32 where the call site keeps the fp32 accumulator
(out_dtype="fp32", e.g. DeepSeek-V4.1-Flash's compressor projection).
"""

from __future__ import annotations

import torch
import torch.nn as nn

OUT_DTYPES = ("bf16", "fp32")


class Model(nn.Module):
    def __init__(self, out_dtype: str = "bf16") -> None:
        super().__init__()
        if out_dtype not in OUT_DTYPES:
            raise ValueError(f"out_dtype must be one of {OUT_DTYPES}, got {out_dtype!r}")
        self.out_fp32 = out_dtype == "fp32"

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        acc = torch.promote_types(x.dtype, torch.float32)
        y = x.to(acc) @ weight.to(acc).T
        return y if self.out_fp32 else y.to(x.dtype)
