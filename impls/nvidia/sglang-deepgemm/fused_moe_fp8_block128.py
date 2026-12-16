"""fused_moe_fp8_block128 the way SGLang runs it where a deployment pins the DeepGEMM runner.

Read from SGLang v1.0.0. `--moe-runner-backend deep_gemm` reaches the MoE path as a server
arg: `initialize_moe_config` seeds the runtime flags from what was published
(python/sglang/srt/layers/moe/utils.py:556-580), and the runner the Fp8MoEMethod builds is
the one those flags name (.../utils.py:604-608). Left at the engine's own "auto" the flags
fall through to the Triton fused_moe kernel, which is what impls/nvidia/sglang measures.

A code path of its own, not a switch on the default one: two of the GLM-5.3-Flash SGLang
deployments in the public shape set pin it (operators/deployments.toml, glm53flash-sglang-ll
and glm53flash-sglang-ht), so both paths are deployed and both are worth measuring, while
etude's rule is that a vendor's switches stay at their defaults on the default path.

Everything else -- the layer, the bank, the runner config, where the call begins and ends --
is impls/nvidia/sglang/fused_moe_fp8_block128.py, imported rather than copied so the two
cannot drift apart. etude loads an implementation from a file path, and so does this.
"""

from __future__ import annotations

import importlib.util
import pathlib

_BASE = pathlib.Path(__file__).resolve().parents[1] / "sglang" / "fused_moe_fp8_block128.py"
_spec = importlib.util.spec_from_file_location("etude_nvidia_sglang_fused_moe", _BASE)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load the default SGLang path from {_BASE}")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

ETUDE_NAME = "sglang/Fp8MoEMethod block128, deep_gemm runner"
ETUDE_STATE = "native"
ETUDE_NOTE = (
    "SGLang 的 FP8 块量化 MoE 专家层，runner 按部署钉死的 deep_gemm（GLM-5.3-Flash 的两个"
    "官方部署都带 --moe-runner-backend deep_gemm）；其余与默认路径同一份实现"
)
ETUDE_COMPUTE_FORMAT = "fp8"


class Model(_base.Model):
    RUNNER_BACKEND = "deep_gemm"


etude_setup = _base.etude_setup
