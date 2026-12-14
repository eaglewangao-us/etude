"""gemm_w8a8_int8 as SGLang runs it on a MetaX card.

A compressed-tensors `int-quantized` checkpoint (weights int8 per channel, activations int8
per token dynamic) is served by CompressedTensorsW8A8Int8: weight [N, K] int8 and
weight_scale [N, 1] fp32, the activation quantized by per_token_quant_int8, the product by
int8_scaled_mm. The scheme is built directly, with the three arguments
CompressedTensorsConfig.get_scheme gives these layers; `logical_widths` is [N].

The layer setup happens in `etude_setup`, outside timing.
"""

from __future__ import annotations

import importlib

import torch
import torch.nn as nn

_schemes = importlib.import_module(
    "sglang.srt.layers.quantization.compressed_tensors.schemes"
)
CompressedTensorsW8A8Int8 = _schemes.CompressedTensorsW8A8Int8

ETUDE_NAME = "sglang/CompressedTensorsW8A8Int8"
ETUDE_STATE = "native"
ETUDE_NOTE = "沐曦镜像里 SGLang 的 compressed-tensors INT8 方案 CompressedTensorsW8A8Int8（权重 per-channel 静态、激活 per-token 动态对称）：per_token_quant_int8 + int8_scaled_mm"
ETUDE_COMPUTE_FORMAT = "int8"


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scheme = CompressedTensorsW8A8Int8(
            strategy="channel", is_static_input_scheme=False, input_symmetric=True
        )
        self.layer: torch.nn.Module | None = None

    def prepare(self, weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
        """Build the layer and load the weight into it, as a server does once at startup."""
        n, k = weight.shape
        layer = torch.nn.Module()
        layer.logical_widths = [n]
        self.scheme.create_weights(
            layer=layer,
            output_partition_sizes=[n],
            input_size_per_partition=k,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **kw: None,
        )
        layer = layer.to(weight.device)
        w = layer.weight
        if tuple(w.shape) != (n, k):
            raise RuntimeError(
                f"the scheme created weight {tuple(w.shape)}, not the checkpoint's "
                f"[out_features, in_features] = {(n, k)}. This implementation loads the "
                "checkpoint's layout; transposing on a shape guess would be silently wrong "
                "wherever out_features == in_features."
            )
        with torch.no_grad():
            # A copy: process_weights_after_loading is free to rewrite what it is given, and
            # etude's inputs are not this implementation's to change.
            w.data = weight.clone()
            loaded = []
            for name, p in layer.named_parameters():
                if "scale" in name and p.numel() == n:
                    p.data = weight_scale.reshape(p.shape).to(p.dtype).clone()
                    loaded.append(name)
        if not loaded:
            raise RuntimeError(
                "no per-channel scale parameter to load the weight scale into; the scheme "
                f"created {[n for n, _ in layer.named_parameters()]}. A renamed parameter "
                "would otherwise leave the scale uninitialised and the result meaningless."
            )
        self.scheme.process_weights_after_loading(layer)
        self.layer = layer

    def forward(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        if self.layer is None or self.layer.weight.numel() != weight.numel():
            self.prepare(weight, weight_scale)  # etude_setup does this outside timing
        return self.scheme.apply_weights(self.layer, x, bias=None)


def etude_setup(model: Model, inputs: dict[str, torch.Tensor]) -> None:
    model.prepare(inputs["weight"], inputs["weight_scale"])
