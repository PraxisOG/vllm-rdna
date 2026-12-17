# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CompressedTensors MoE W8A16 using the fused RDNA2 (gfx1030) HIP kernel.

Uses ``moe_w8a16_gemm_rdna2`` — a single HIP kernel launch per GEMM that
handles expert routing + INT8 dequant + dot product with atomic output.

Weight format (per expert):
  - Checkpoint: offset-binary int8 packed in int32 [E, N, K/4]
  - Runtime: signed int8 [E, K, N]
  - Scales [E, groups, N] in activation dtype
  - Zero points [E, groups, N] in activation dtype (optional, fp16 zero)
"""

import os

import torch

from vllm import _custom_ops as ops
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (  # noqa: E501
    CompressedTensorsWNA16MoEBase,
)
from vllm.model_executor.utils import replace_parameter

# Same router as W4A16. Limits follow route_zero_impl in rdna_fused_glue.cu.
_ROUTE_ZERO = os.environ.get("VLLM_RDNA_MOE_ROUTE_HIP", "1") != "0" and hasattr(
    torch.ops._rocm_C, "rdna_moe_route_zero"
)
_ROUTE_ZERO_MAX_ENTRIES = 1024
_ROUTE_ZERO_MAX_EXPERTS = 1024


logger = init_logger(__name__)
_PREFILL = envs.VLLM_RDNA2_W8A16_PREFILL


def _block_size_m(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    gate_up_size: int,
    channel_scales: bool,
    aligned: bool = True,
) -> int:
    # Limit the fast path to the tested Qwen4-35B expert geometry. Both
    # projections must use the same padding and routing metadata.
    if (
        _PREFILL
        and num_tokens >= 512
        and top_k == 8
        and (hidden_size, intermediate_size, gate_up_size) == (2048, 512, 1024)
        and channel_scales
        and aligned
    ):
        return 16
    return 1 if num_tokens <= 4 else 4


class CompressedTensorsWNA16RDNA2W8A16MoEMethod(CompressedTensorsWNA16MoEBase):
    """Use native HIP after the standard compressed-tensors shard loader."""

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> None:
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not self.symmetric or self.num_bits != 8 or self.moe.has_bias:
            raise ValueError("RDNA2 W8A16 requires symmetric, bias-free INT8 experts")
        if layer.w13_weight_scale.dtype != torch.float16:
            raise ValueError("RDNA2 W8A16 requires FP16 activations and scales")
        for prefix in ("w13", "w2"):
            name = f"{prefix}_weight_packed"
            packed = getattr(layer, name)
            # Each little-endian word contains four consecutive K values.
            # Flipping bit 7 converts offset binary to two's complement exactly.
            signed = packed.view(torch.int8).transpose(1, 2).contiguous()
            signed.bitwise_xor_(-128)
            replace_parameter(layer, name, signed)
            scale_name = f"{prefix}_weight_scale"
            scales = getattr(layer, scale_name).transpose(1, 2).contiguous()
            replace_parameter(layer, scale_name, scales)

        device = layer.w13_weight_packed.device
        act_dtype = layer.w13_weight_scale.dtype

        N_gate_up = layer.w13_weight_packed.shape[2]
        intermediate = N_gate_up // 2 if self.moe.is_act_and_mul else N_gate_up

        top_k = self.moe.experts_per_token
        capture_size = getattr(self.moe, "max_capture_size", 0) or 0
        buf_size = max(16 * top_k, min(capture_size * top_k, _ROUTE_ZERO_MAX_ENTRIES))
        layer.rdna2_w1_buf = torch.zeros(
            buf_size,
            N_gate_up,
            dtype=act_dtype,
            device=device,
        )
        layer.rdna2_act_buf = torch.empty(
            buf_size,
            intermediate,
            dtype=act_dtype,
            device=device,
        )
        layer.rdna2_empty_tw = torch.empty(0, device=device)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        activation = (
            layer.activation
            if isinstance(layer.activation, MoEActivation)
            else MoEActivation.from_str(layer.activation)
        )
        N_gate_up = layer.w13_weight_packed.shape[2]
        intermediate_size = N_gate_up // 2 if activation.is_gated else N_gate_up

        num_tokens = x.shape[0]
        hidden_size = layer.w2_weight_packed.shape[2]
        device = x.device
        dtype = x.dtype

        if hasattr(layer, "global_num_experts") and layer.global_num_experts > 0:
            global_num_experts = layer.global_num_experts
        else:
            global_num_experts = layer.w13_weight_packed.shape[0]

        expert_map = layer.expert_map if hasattr(layer, "expert_map") else None

        top_k = topk_weights.shape[-1] if topk_weights.numel() > 0 else 1
        apply_router_weight_on_input = getattr(
            layer, "apply_router_weight_on_input", False
        )

        total_tokens = num_tokens * top_k

        block_size_m = _block_size_m(
            num_tokens,
            top_k,
            hidden_size,
            intermediate_size,
            N_gate_up,
            layer.w13_weight_scale.shape[1] == layer.w2_weight_scale.shape[1] == 1,
            # The activation tile uses 16-byte loads. A contiguous view can
            # still start partway into a storage allocation.
            aligned=x.storage_offset() % 8 == 0,
        )
        if block_size_m == 16:
            logger.info_once("RDNA2 W8A16 prefill active (16 rows, full K)")

        if total_tokens <= layer.rdna2_w1_buf.shape[0]:
            w1_out = layer.rdna2_w1_buf[:total_tokens]
            act_out = layer.rdna2_act_buf[:total_tokens]
        else:
            w1_out = torch.empty(
                total_tokens,
                N_gate_up,
                dtype=dtype,
                device=device,
            )
            act_out = torch.empty(
                total_tokens,
                intermediate_size,
                dtype=dtype,
                device=device,
            )

        out = torch.empty(num_tokens, hidden_size, dtype=dtype, device=device)
        if (
            _ROUTE_ZERO
            and 0 < total_tokens <= _ROUTE_ZERO_MAX_ENTRIES
            and 0 < global_num_experts <= _ROUTE_ZERO_MAX_EXPERTS
            and dtype == torch.float16
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and (
                expert_map is None
                or (expert_map.dtype == torch.int32 and expert_map.is_contiguous())
            )
        ):
            # Both projections use atomic adds. Route and clear both outputs
            # in a single launch, excluding experts assigned to other ranks.
            routing = ops.rdna_moe_route_zero(
                topk_ids, block_size_m, global_num_experts, expert_map, w1_out, out
            )
        else:
            routing = moe_align_block_size(
                topk_ids,
                block_size_m,
                global_num_experts,
                expert_map,
                ignore_invalid_experts=expert_map is not None,
            )
            w1_out.zero_()
            out.zero_()
        sorted_token_ids, expert_ids, num_tokens_post_padded = routing

        topk_w_float = topk_weights.view(-1).float()
        empty_tw = layer.rdna2_empty_tw

        ops.moe_w8a16_gemm_rdna2(
            x,
            w1_out,
            layer.w13_weight_packed,
            layer.w13_weight_scale,
            getattr(layer, "w13_qzeros", layer.rdna2_empty_tw),
            topk_w_float if apply_router_weight_on_input else empty_tw,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k,
            block_size_m,
            apply_router_weight_on_input,
        )

        apply_moe_activation(activation, act_out, w1_out)

        ops.moe_w8a16_gemm_rdna2(
            act_out,
            out,
            layer.w2_weight_packed,
            layer.w2_weight_scale,
            getattr(layer, "w2_qzeros", layer.rdna2_empty_tw),
            topk_w_float if not apply_router_weight_on_input else empty_tw,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            1,
            block_size_m,
            not apply_router_weight_on_input,
            output_topk=top_k,
        )
        return out
