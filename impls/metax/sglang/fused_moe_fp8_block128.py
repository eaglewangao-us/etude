"""fused_moe_fp8_block128 with MetaX's SGLang: unsupported.

Measured on the card, not inferred from the dense FP8 result. The engine serves this format
with Fp8MoEMethod, whose interface is the one etude drives on other cards, and the layer
builds, loads an FP8 block-scaled checkpoint and reaches the call. What the default path has
no kernel for is the grouped GEMM: asked for an FP8 block-scaled tiling at a group size of
128, the vendor's kernel library offers none and the engine's own assertion ends the call.

It is not a shape left untuned: four cases spanning both expert banks of etude's set and the
whole token range -- decode at 1 and 16 tokens, prefill at 8192 -- stop the same way.

So this card has no FP8 block-scaled fused MoE, as it has no FP8 block-scaled GEMM, and the
format its deployments actually serve is W8A8. etude has no INT8 MoE operator yet, so these
call sites are not yet measured on this card.
"""

from __future__ import annotations

ETUDE_NAME = "metax/sglang.Fp8MoEMethod block128"
ETUDE_STATE = "unsupported"
ETUDE_NOTE = "沐曦 SGLang 不支持 FP8 块量化的融合 MoE：引擎接口齐全、层能建起来，但分组 GEMM 拿不到 FP8 块量化的切分，调用被引擎自己的断言终止；decode 1/16 token 与 prefill 8192 token、两种专家库几何都停在同一处"
