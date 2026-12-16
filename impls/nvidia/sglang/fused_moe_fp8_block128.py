"""fused_moe_fp8_block128 the way SGLang runs it on Hopper.

Read from SGLang v1.0.0. A block-quantized FP8 MoE layer holds an Fp8MoEMethod whose
quant_config carries weight_block_size [128, 128] and a dynamic activation scheme
(python/sglang/srt/layers/quantization/fp8.py:1650-1680, 2075-2100). The layer's experts are
run by `apply(layer, dispatch_output)`, which takes the hidden states together with the
routing already chosen and returns the combined output (.../fp8.py:3373-3380); the gate
GEMM, the top-k and any shared expert sit outside it, which is where this operator's
boundary is. The runner the method dispatches to is the one `create_moe_runner` built from
the MoeRunnerConfig: Triton's fused_moe kernel by default, DeepGEMM's grouped FP8 GEMMs
where the deployment asks for them. Whichever it picks is what gets measured.

`inplace=False`: the runner's default writes the combined result over the hidden states it
was given, and etude's inputs are not an implementation's to change (the integrity check
would see it). A server allocates that buffer per step, so nothing of the engine's own path
changes.

`routed_scaling_factor` stays None: both GLM-5.3 and GLM-5.3-Flash fold their 2.5 into the
top-k weights before the experts run, so this operator's `topk_weights` already carry it and
the runner must not apply it again.

The layer setup, the weight load and any JIT precompile happen in `etude_setup`, outside
timing, as they do once at load in a server.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod

ETUDE_NAME = "sglang/Fp8MoEMethod block128"
ETUDE_STATE = "native"
ETUDE_NOTE = "SGLang 的 FP8 块量化 MoE 专家层 Fp8MoEMethod（weight_block_size [128,128]、动态激活），apply 收下已选好的路由；runner 按默认 auto，在 H20-3e 上解析为 Triton runner，两次分组 GEMM 都是 fused_moe_kernel（计算格式 fp8）"
ETUDE_COMPUTE_FORMAT = "fp8"

BLOCK = 128

_PUBLISHED = False


def _publish_runtime_context(runner_backend: str = "auto") -> None:
    """Bring up the process-wide state a server has at startup, for one rank on one card.

    Four things the MoE path reads and nothing outside an engine sets: SGLang's published
    config (its Triton runner reads the `exec` namespace when it looks up a tuned kernel
    config for the shape), the scheduler's global ServerArgs, the MoE runtime flags that
    `initialize_moe_config` seeds from what was published -- a server calls it once per
    process after publish (python/sglang/srt/layers/moe/utils.py:556-580) -- and the
    parallel groups (the kernel sequence asks the TP group whether its allocation is
    symmetric).

    Published at tp/ep/pp = 1: the card under test replays one card's share of the
    deployment, and the parallelism that produced that share is in the shape, not here
    (shapes.md). The role is the model-executing process, which is what this stands in for;
    "dummy" is the model path SGLang's own kernel tests publish with, resolving without
    reading a checkpoint config, which a container with no network could not do anyway. The
    gloo backend is theirs too -- one rank communicates with nobody, and this only has to
    answer the group's questions. Defaults otherwise: `runner_backend` is the engine's own
    "auto" unless a deployment pins one, so the engine's choices stay the ones measured.
    """
    global _PUBLISHED
    if _PUBLISHED:
        return
    import os

    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.runtime_context import SpawnRanks, publish, publish_role
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    args = ServerArgs(
        model_path="dummy",
        tp_size=1,
        ep_size=1,
        pp_size=1,
        moe_runner_backend=runner_backend,
    )
    set_global_server_args_for_scheduler(args)
    if publish_role() is None:
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0))
    initialize_moe_config()
    # A free port per process, not a fixed one: etude runs the cards of a host in parallel
    # processes, and a fixed port lets one of them bind and the rest fail with EADDRINUSE.
    # The rendezvous is this process talking to itself (world size 1), so any free port does.
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    for key, value in (
        ("MASTER_ADDR", "127.0.0.1"),
        ("MASTER_PORT", str(free_port)),
        ("RANK", "0"),
        ("WORLD_SIZE", "1"),
        ("LOCAL_RANK", "0"),
    ):
        os.environ.setdefault(key, value)
    if not torch.distributed.is_initialized():
        init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
    if not model_parallel_is_initialized():
        initialize_model_parallel(backend="gloo")
    _PUBLISHED = True


class Model(nn.Module):
    # What `--moe-runner-backend` is published as. "auto" is the engine's own default, which
    # is what this path measures; impls/nvidia/sglang-deepgemm pins the one two of the
    # GLM-5.3-Flash deployments ask for (operators/deployments.toml).
    RUNNER_BACKEND = "auto"

    def __init__(self, swiglu_limit: float | None = None) -> None:
        super().__init__()
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        self.method = Fp8MoEMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[BLOCK, BLOCK],
            )
        )
        self.layer: torch.nn.Module | None = None
        self.topk = 0

    def prepare(
        self,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        topk: int,
    ) -> None:
        """Build the layer, load the bank into it and build the runner, as a server does
        once at startup."""
        _publish_runtime_context(self.RUNNER_BACKEND)
        experts, gate_up, hidden = w13.shape
        inter = gate_up // 2
        layer = torch.nn.Module()
        config = MoeRunnerConfig(
            num_experts=experts,
            num_local_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=inter,
            top_k=topk,
            params_dtype=torch.bfloat16,
            activation="silu",
            is_gated=True,
            swiglu_limit=self.swiglu_limit,
            inplace=False,
        )
        # What a real FusedMoE layer carries and this path reads off it. The card under test
        # replays one card's share of the deployment, so its own view is a single rank
        # holding the bank the shape names; the parallelism that produced that bank is in
        # the shape, not here (shapes.md). should_fuse_routed_scaling_factor_in_topk says
        # the routed scaling factor is already in the top-k weights -- it is, both models
        # fold their 2.5 in before the experts run -- so the runner does not apply it again.
        for attr, value in {
            "use_presharded_weights": False,
            "moe_ep_size": 1,
            "moe_tp_size": 1,
            "moe_tp_rank": 0,
            "num_experts": experts,
            "num_local_experts": experts,
            "intermediate_size_per_partition": inter,
            "should_fuse_routed_scaling_factor_in_topk": True,
            "routing_method_type": 2,  # RoutingMethodType.DeepSeekV3, what noaux_tc is
            # create_weights already reads the runner config off the layer, so it is set
            # before the weights exist and handed to create_moe_runner afterwards.
            "moe_runner_config": config,
        }.items():
            setattr(layer, attr, value)
        self.method.create_weights(
            layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=inter,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **kw: None,
        )
        layer = layer.to(w13.device)
        with torch.no_grad():
            # Copies: process_weights_after_loading is free to rewrite what it is given, and
            # etude's inputs are not this implementation's to change. A server's layer owns
            # its weights the same way.
            layer.w13_weight.data = w13.clone()
            layer.w2_weight.data = w2.clone()
            layer.w13_weight_scale_inv.data = w13_scale.to(torch.float32).clone()
            layer.w2_weight_scale_inv.data = w2_scale.to(torch.float32).clone()
        self.method.process_weights_after_loading(layer)
        self.method.create_moe_runner(layer, config)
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
        out = self.method.apply(
            self.layer,
            StandardDispatchOutput(
                hidden_states=x,
                hidden_states_scale=None,
                # router_logits is carried for the paths that recompute a routing; this one
                # arrives already decided, so the field is the shape the engine would pass.
                topk_output=StandardTopKOutput(
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    router_logits=torch.empty(
                        (x.shape[0], w13.shape[0]), dtype=torch.float32, device=x.device
                    ),
                ),
            ),
        )
        return out.hidden_states


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    # Also runs whatever JIT the runner compiles for this bank's shape, which a server runs
    # once at startup too.
    model.prepare(
        inputs["w13"],
        inputs["w13_scale"],
        inputs["w2"],
        inputs["w2_scale"],
        int(inputs["topk_ids"].shape[1]),
    )
