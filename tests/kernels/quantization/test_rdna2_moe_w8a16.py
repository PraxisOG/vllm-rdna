# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed INT8 expert loading and RDNA2 channel/group scale addressing."""

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16_rdna2_w8a16 import (  # noqa: E501
    CompressedTensorsWNA16RDNA2W8A16MoEMethod,
)
from vllm.platforms import current_platform


def _method(group_size, top_k=1):
    moe = FusedMoEConfig(
        num_experts=2,
        experts_per_token=top_k,
        hidden_dim=128,
        intermediate_size=64,
        num_local_experts=2,
        num_logical_experts=2,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
    )
    weights = QuantizationArgs(
        num_bits=8,
        type="int",
        symmetric=True,
        strategy="channel" if group_size is None else "group",
        group_size=group_size,
    )
    return CompressedTensorsWNA16RDNA2W8A16MoEMethod(weights, None, moe)


@pytest.mark.parametrize("group_size", [None, 32])
def test_load_packed_int8_experts(group_size):
    """Exercise the CT layout before and after the loader's postprocessing."""
    method = _method(group_size)
    layer = torch.nn.Module()
    method.create_weights(layer, 2, 128, 64, torch.float16)
    expected = {}
    for name, n, k in (("w13", 128, 128), ("w2", 128, 64)):
        groups = k // (group_size or k)
        raw = torch.arange(2 * n * k).reshape(2, n, k).to(torch.uint8)
        packed = raw.view(torch.int32)
        scale = torch.arange(1, 2 * n * groups + 1, dtype=torch.float16).view(
            2, n, groups
        )
        assert getattr(layer, name + "_weight_shape").shape == (2, 2)
        getattr(layer, name + "_weight_packed").copy_(packed)
        getattr(layer, name + "_weight_scale").copy_(scale)
        expected[name + "_weight_packed"] = (
            (raw.int() - 128).to(torch.int8).transpose(1, 2)
        )
        expected[name + "_weight_scale"] = scale.transpose(1, 2)
    method.process_weights_after_loading(layer)
    for name, ref in expected.items():
        actual = getattr(layer, name)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)


requires_rdna2 = pytest.mark.skipif(
    not current_platform.is_rocm()
    or not hasattr(torch.ops._rocm_C, "moe_w8a16_gemm_rdna2"),
    reason="RDNA2 INT8 MoE op required",
)


@requires_rdna2
@pytest.mark.parametrize("groups", [1, 8])
@pytest.mark.parametrize("block_m", [1, 4])
def test_scale_belongs_to_each_output_column(groups, block_m):
    """Powers of two and one-hot rows exclude roundoff and reduction order."""
    k, n = 512, 1036
    with torch.device("cuda"):
        x = torch.zeros((block_m, k), dtype=torch.half)
        positions = torch.tensor([0, 72, 288, 504])[:block_m]
        x[torch.arange(block_m), positions] = 1
        w = torch.ones((1, k, n), dtype=torch.int8)
        scale = torch.arange(1, n + 1, dtype=torch.half)[None, None, :]
        scale = (scale * (2.0 ** -torch.arange(groups))[None, :, None]).half()
        output = torch.zeros((block_m, n), dtype=torch.half)
        ops.moe_w8a16_gemm_rdna2(
            x,
            output,
            w,
            scale,
            torch.empty(0),
            torch.empty(0),
            torch.arange(block_m, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([block_m], dtype=torch.int32),
            1,
            block_m,
            False,
        )
        torch.testing.assert_close(
            output, scale[0, positions // (k // groups)], rtol=0, atol=0
        )


@requires_rdna2
def test_weighted_reduction_with_padded_routes():
    """Two experts, a nonlocal route, split K, and a partial K tile."""
    k, n = 264, 260
    with torch.device("cuda"):
        x = torch.zeros((4, k), dtype=torch.half)
        x[:, 0] = 1
        x[:, -1] = torch.arange(1, 5)
        w = torch.zeros((2, k, n), dtype=torch.int8)
        w[0, 0] = (torch.arange(n) % 256 - 128).to(torch.int8)
        w[1, 0] = -3
        w[0, -1] = 5
        w[1, -1] = -7
        scale = torch.ones((2, 1, n), dtype=torch.half)
        scale[1] = 2
        # Token 0 uses routes 0 and 1. Token 1 uses route 2 locally.
        # Route 3 is remote, 4 is the padding sentinel.
        output = torch.zeros((2, n), dtype=torch.half)
        ops.moe_w8a16_gemm_rdna2(
            x,
            output,
            w,
            scale,
            torch.empty(0),
            torch.tensor([0.25, 0.75, 0.5, 0.5], dtype=torch.float32),
            torch.tensor([2, 0, 1, 4, 3, 4], dtype=torch.int32),
            torch.tensor([0, 1, -1], dtype=torch.int32),
            torch.tensor([6], dtype=torch.int32),
            1,
            2,
            True,
            output_topk=2,
        )
        base = w[0, 0].float()
        expected = torch.stack(
            ((base + 5) * 0.25 + (-3 - 14) * 2 * 0.75, (base + 15) * 0.5)
        )
        torch.testing.assert_close(output, expected.half(), rtol=0, atol=0)


@requires_rdna2
@pytest.mark.parametrize("tokens", [1, 13, 513])
def test_routed_moe_matches_dense(tokens, monkeypatch):
    """Exercise the full gate, SiLU and down path with remote expert IDs."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_wna16_rdna2_w8a16 as backend,
    )

    method = _method(None, top_k=2)
    k, n = 128, 64
    with torch.device("cuda"):
        gen = torch.Generator(device="cuda").manual_seed(21)
        layer = SimpleNamespace(
            w13_weight_packed=torch.randint(
                -8, 8, (2, k, 2 * n), dtype=torch.int8, generator=gen
            ),
            w13_weight_scale=torch.full((2, 1, 2 * n), 1 / 64, dtype=torch.half),
            w2_weight_packed=torch.randint(
                -8, 8, (2, n, k), dtype=torch.int8, generator=gen
            ),
            w2_weight_scale=torch.full((2, 1, k), 1 / 32, dtype=torch.half),
            rdna2_w1_buf=torch.empty((32, 2 * n), dtype=torch.half),
            rdna2_act_buf=torch.empty((32, n), dtype=torch.half),
            rdna2_empty_tw=torch.empty(0),
            expert_map=torch.tensor([1, -1, 0], dtype=torch.int32),
            global_num_experts=3,
            activation=MoEActivation.SILU,
        )
        x = torch.randn((tokens, k), dtype=torch.half, generator=gen)
        ids = (torch.arange(tokens * 2, dtype=torch.int32) + 2).view(tokens, 2) % 3
        weights = torch.tensor([0.25, 0.75]).repeat(tokens, 1)
        expected = torch.zeros_like(x, dtype=torch.float32)
        for expert in (0, 1):
            gate_up = x.float() @ layer.w13_weight_packed[expert].float() / 64
            gate, up = gate_up.half().chunk(2, dim=-1)
            act = torch.nn.functional.silu(gate) * up
            down = act.float() @ layer.w2_weight_packed[expert].float() / 32
            mask = layer.expert_map[ids.long()] == expert
            expected += down * (mask * weights).sum(dim=1, keepdim=True)

        for fused in (False, True):
            if fused and not hasattr(torch.ops._rocm_C, "rdna_moe_route_zero"):
                continue
            monkeypatch.setattr(backend, "_ROUTE_ZERO", fused)
            layer.rdna2_w1_buf.fill_(float("nan"))
            got = method.apply(layer, x, weights, ids, None, None)
            torch.testing.assert_close(
                got.float(), expected, atol=4e-3 * expected.abs().max().item(), rtol=0
            )


def test_w8a16_prefill_dispatch(monkeypatch):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_wna16_rdna2_w8a16 as backend,
    )

    monkeypatch.setattr(backend, "_PREFILL", True)
    pick = backend._block_size_m
    assert pick(1, 8, 2048, 512, 1024, True) == 1
    assert pick(511, 8, 2048, 512, 1024, True) == 4
    assert pick(512, 8, 2048, 512, 1024, True) == 16
    assert pick(2048, 8, 2048, 512, 1024, False) == 4
    assert pick(2048, 8, 2048, 512, 1024, True, aligned=False) == 4
    assert pick(2048, 8, 2048, 640, 1280, True) == 4
    monkeypatch.setattr(backend, "_PREFILL", False)
    assert pick(2048, 8, 2048, 512, 1024, True) == 4


@requires_rdna2
@pytest.mark.parametrize("k,n,down", [(2048, 1024, False), (512, 2048, True)])
def test_channel_prefill_signed_bytes(k, n, down):
    """Cover every INT8 code, multiple K tiles, padding and output reduction."""
    with torch.device("cuda"):
        routes = 24
        inputs = routes if down else 3
        x = torch.zeros((inputs, k), dtype=torch.half)
        # Include the final K tile and both even and odd byte positions.
        pos = torch.linspace(0, k - 1, inputs).long()
        x[torch.arange(inputs), pos] = 1
        row = torch.arange(k)[:, None]
        col = torch.arange(n)[None, :]
        w = ((row * 5 + col) % 256 - 128).to(torch.int8)
        w = torch.stack([w, w.flip(1)])
        scale = (2.0 ** (-(col % 4))).half().expand(2, 1, n).contiguous()
        weights = torch.full((routes,), 0.125, dtype=torch.float32)
        ids = torch.arange(routes, dtype=torch.int32)
        pad = torch.full((4,), routes, dtype=torch.int32)
        sorted_ids = torch.cat((ids[::2], pad, ids[1::2], pad))
        out = torch.full((3 if down else routes, n), 1.0, dtype=torch.half)
        ops.moe_w8a16_gemm_rdna2(
            x,
            out,
            w,
            scale,
            torch.empty(0),
            weights if down else torch.empty(0),
            sorted_ids,
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([32], dtype=torch.int32),
            1 if down else 8,
            16,
            down,
            output_topk=8 if down else 0,
        )
        selected = pos if down else pos.repeat_interleave(8)
        ref = w[ids.long() % 2, selected].float() * scale[0].float()
        if down:
            ref = ref.view(3, 8, n).sum(1) / 8
        torch.testing.assert_close(out, (ref + 1).half(), rtol=0, atol=0)
