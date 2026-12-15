"""fused_moe_fp8_block128 the way vLLM runs it on Hopper.

Read from vLLM v0.35.0. A block-quantized FP8 MoE layer is a RoutedExperts whose
quant_method is an Fp8MoEMethod built from an Fp8Config with weight_block_size [128, 128]
and a dynamic activation scheme (vllm/model_executor/layers/quantization/fp8.py:179-228,
:817-853). The layer's experts are run by `apply(layer, x, topk_weights, topk_ids,
shared_experts, shared_experts_input)` (:875-898), which takes the hidden states together
with the routing already chosen and returns the combined output; the gate GEMM, the top-k
and the shared expert sit outside it. That is this operator's boundary, and the shared
expert is passed as None. The engine reaches `apply` through RoutedExperts.forward_modular
(vllm/model_executor/layers/fused_moe/routed_experts.py:1435-1470), which is what is called
here.

The kernel is the engine's own choice. select_fp8_moe_backend walks a priority list and
takes the first experts class that supports the config (.../oracle/fp8.py:467-541); on SM90
with a block-scaled FP8 checkpoint and ep_size 1 it moves TRITON to the front
(.../oracle/fp8.py:130-140), so the routed experts run as TritonExperts: per-token group-128
quantization of the activations in prepare, a Triton fused_moe GEMM over the gate_up
weights, SwiGLU (clamped when the layer has a swiglu_limit), a second group-128 quantization,
a Triton GEMM over the down weights that applies the routing weights, and a moe_sum over
the top-k slots (.../experts/triton_moe.py:311-829). At ep_size > 1 the same function moves
FLASHINFER_CUTLASS to the front instead (:136-137). The card under test replays one card's
share of the deployment as a single rank holding the bank the shape names, so ep_size is 1
here; the parallelism that produced that bank is in the shape, not in this file
(shapes.md). The expert weights are not rewritten at load time on this path: TritonExperts
has no prepare_fp8_weights (.../oracle/fp8.py:564-574). Whatever the engine picks is what
gets measured.

`routed_scaling_factor` stays at the layer's default 1.0 and `apply_router_weight_on_input`
False: both GLM-5.3 and GLM-5.3-Flash fold their 2.5 into the top-k weights before the
experts run, so this operator's `topk_weights` already carry it and the routing weights are
applied once, in the down GEMM.

`swiglu_limit` goes where a server's FusedMoE factory puts it, on both the layer and the
FusedMoEConfig (.../layer.py:404, :457): the layer's value reaches the quant config's
gemm1_clamp_limit (fp8.py:853) and the config's is what the activation reads when that is
unset (.../activation.py:181-185) and what makes the oracle filter out backends that cannot
clamp (.../config.py:1394-1397).

The layer is a real RoutedExperts, built from the same FusedMoEConfig and ExpertMapManager
a server builds (layer.py:243-410), so every attribute the method reads off it is the
engine's own. The inputs are not the engine's to change: the layer is given copies of the
bank, as a server's layer owns its weights. The layer setup, the weight load, the kernel
build and the first forward (whatever Triton compiles for this shape) happen in
`etude_setup`, outside timing, as they do once at startup in a server.

Four pieces of engine state the method reads, which a server has and a bare process does
not. Each is set to what a server sets it to, and to nothing else:

- a current VllmConfig. The FP8 MoE oracle reads `model_config.hf_text_config.model_type`
  to decide whether to auto-disable DeepGEMM (.../oracle/fp8.py:516-523); that list holds
  only Blackwell capabilities (vllm/utils/deep_gemm.py:33-42), so on SM90 no value changes
  the choice and none is claimed here. `model_config.dtype` is the MoE input dtype the
  factory reads (.../layer.py:365-372). The rest of the config is read from its defaults
  (scheduler, parallel and kernel config feed the FusedMoEConfig and ExpertMapManager). The
  config is entered once for the process, as a server has one config for its lifetime.
- `torch.get_default_dtype()` is the model dtype while the layer is built, as a server
  loads a model under the model's dtype; it is restored after.
- the parallel groups, at one rank. FusedMoEParallelConfig.make reads the tensor-parallel
  rank (.../config.py:1189-1260), and the Triton path asks the distributed state for
  its sizes.
- the workspace manager. The modular kernel takes its scratch from
  `current_workspace_manager()` (.../modular_kernel.py:1301-1304), which asserts it exists
  (vllm/v1/worker/workspace.py:341-352); a worker creates it before it builds the model
  runner (vllm/v1/worker/gpu_worker.py:628). It is left unlocked: a server locks it after
  its profiling run, and etude's first forward per shape is that run.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import types

import torch
import torch.nn as nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
    model_parallel_is_initialized,
)
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    MoEActivation,
    RoutedExperts,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.layer import make_parallel_config
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.v1.worker.workspace import init_workspace_manager

ETUDE_NAME = "vllm/Fp8MoEMethod block128"
ETUDE_STATE = "native"
ETUDE_NOTE = "vLLM 的 FP8 块量化 MoE 专家层 Fp8MoEMethod（weight_block_size [128,128]、动态激活），apply 收下已选好的路由；SM90 上 ep_size 1 时 oracle 把 Triton 排在最前，落到 TritonExperts（激活按 128 一组量化、Triton fused_moe 两次分组 GEMM，中间 SwiGLU 与二次量化）"
ETUDE_COMPUTE_FORMAT = "fp8"

BLOCK = 128
_MODEL_DTYPE = torch.bfloat16
_stack = contextlib.ExitStack()
_config: VllmConfig | None = None


def _remove_quietly(path: str) -> None:
    """Take the rendezvous file away at exit; it is empty and the run is over either way."""
    with contextlib.suppress(OSError):
        os.remove(path)


def _engine_state(device: torch.device) -> VllmConfig:
    """The engine state a quantized MoE layer needs, set up once for this process."""
    global _config
    if _config is None:
        if not model_parallel_is_initialized():
            with set_current_vllm_config(VllmConfig()):  # model_config None: no MoE branch
                # A file rendezvous named for the process, not a fixed port: etude runs the
                # cards of a host as parallel processes, and a fixed port lets one of them
                # bind and the rest fail with EADDRINUSE. One rank talks to itself, so the
                # store only has to exist.
                init_file = f"/tmp/vllm-etude-{os.getpid()}"
                with contextlib.suppress(FileNotFoundError):
                    os.remove(init_file)
                atexit.register(_remove_quietly, init_file)
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    local_rank=torch.cuda.current_device(),
                    distributed_init_method=f"file://{init_file}",
                    backend="nccl",
                )
                ensure_model_parallel_initialized(1, 1)
        cfg = VllmConfig()
        cfg.model_config = types.SimpleNamespace(
            dtype=_MODEL_DTYPE, hf_text_config=types.SimpleNamespace(model_type=None)
        )
        _stack.enter_context(set_current_vllm_config(cfg))
        init_workspace_manager(device)
        _config = cfg
    return _config


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    was = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(was)


class Model(nn.Module):
    def __init__(self, swiglu_limit: float | None = None) -> None:
        super().__init__()
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        self.layer: RoutedExperts | None = None
        self.topk = 0

    def prepare(
        self,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        topk: int,
    ) -> None:
        """Build the layer, load the bank into it and build the kernel, as a server does
        once at startup."""
        cfg = _engine_state(w13.device)
        experts, gate_up, hidden = w13.shape
        inter = gate_up // 2

        # What FusedMoE's factory builds before the layer (layer.py:243-410), at one rank:
        # tp/dp/pcp 1 and no expert parallelism, so every expert is local and there is no
        # expert map.
        parallel = make_parallel_config(
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            is_sequence_parallel=False,
            parallel_config=cfg.parallel_config,
        )
        expert_map_manager = ExpertMapManager(
            max_num_batched_tokens=cfg.scheduler_config.max_num_batched_tokens,
            top_k=topk,
            global_num_experts=experts,
            num_redundant_experts=0,
            num_expert_group=None,
            moe_parallel_config=parallel,
            placement_strategy=cfg.parallel_config.expert_placement_strategy,
            enable_eplb=False,
        )
        moe_config = FusedMoEConfig(
            num_experts=experts,
            experts_per_token=topk,
            hidden_dim=hidden,
            intermediate_size=inter,
            num_local_experts=expert_map_manager.local_num_experts,
            num_logical_experts=experts,
            moe_parallel_config=parallel,
            in_dtype=_MODEL_DTYPE,
            moe_backend=cfg.kernel_config.moe_backend,
            max_num_tokens=cfg.scheduler_config.max_num_batched_tokens,
            elastic_ep_max_dp_size=cfg.parallel_config.elastic_ep_max_dp_size,
            activation=MoEActivation.from_str("silu"),
            device=cfg.device_config.device,
            # What the GLM top-k is: sigmoid scores with a correction bias, grouped
            # (config.py:133-140, :178-183).
            routing_method=RoutingMethodType.DeepSeekV3,
            swiglu_limit=self.swiglu_limit,
        )
        quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[BLOCK, BLOCK],
        )
        # The parameters are allocated empty on the card (a server loads onto its device)
        # and overwritten below.
        with _default_dtype(_MODEL_DTYPE), torch.device(w13.device):
            layer = RoutedExperts(
                "etude.experts",
                _MODEL_DTYPE,
                moe_config,
                quant_config,
                expert_map_manager=expert_map_manager,
                swiglu_limit=self.swiglu_limit,
            )
            with torch.no_grad():
                # Copies: process_weights_after_loading hands them to replace_parameter, and
                # etude's inputs are not this implementation's to change. A server's layer
                # owns its weights the same way.
                layer.w13_weight.data = w13.clone()
                layer.w2_weight.data = w2.clone()
                layer.w13_weight_scale_inv.data = w13_scale.to(torch.float32).clone()
                layer.w2_weight_scale_inv.data = w2_scale.to(torch.float32).clone()
            layer.quant_method.process_weights_after_loading(layer)
        self.layer = layer
        self.topk = topk

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.layer is None
            or self.layer.w13_weight.shape != w13.shape
            or self.topk != topk_ids.shape[1]
        ):
            self.prepare(w13, w13_scale, w2, w2_scale, topk_ids.shape[1])
        out = self.layer.forward_modular(x, topk_weights, topk_ids)
        assert isinstance(out, torch.Tensor), "the experts deferred their finalize"
        return out


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    model.prepare(
        inputs["w13"],
        inputs["w13_scale"],
        inputs["w2"],
        inputs["w2_scale"],
        int(inputs["topk_ids"].shape[1]),
    )
    # The first call compiles whatever Triton this shape needs and grows the workspace to
    # it, which a server does once in its profiling run. The activations are zero during
    # setup, so this only fixes the shapes, not any values.
    model(
        inputs["x"],
        inputs["topk_ids"],
        inputs["topk_weights"],
        inputs["w13"],
        inputs["w13_scale"],
        inputs["w2"],
        inputs["w2_scale"],
    )
    torch.cuda.synchronize(inputs["x"].device)
