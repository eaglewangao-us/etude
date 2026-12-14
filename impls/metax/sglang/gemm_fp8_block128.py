"""gemm_fp8_block128 with MetaX's SGLang: unsupported.

The engine serves this format with Fp8LinearMethod (block_quant=True), which keeps the weight
in FP8 and dispatches to triton_w8a8_block_fp8_linear, a Triton matmul with an FP8 dot.
MetaX's Triton backend has no FP8 dot, and there is no other path. On this card the same
call sites are measured as gemm_w8a8_int8.
"""

from __future__ import annotations

ETUDE_NAME = "metax/sglang.Fp8LinearMethod block128"
ETUDE_STATE = "unsupported"
ETUDE_NOTE = "沐曦 SGLang 不支持 FP8 块量化：引擎这条路径的矩阵乘是 Triton 的 FP8 dot，沐曦 Triton 后端没有，也没有别的回退"
