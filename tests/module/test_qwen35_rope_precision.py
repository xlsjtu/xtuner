"""Long-position RoPE regressions for MLA dtype/device conversion."""

import copy

import pytest
import torch
from torch import Tensor, nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention.concept_qwen35 import NCPQwen35V2MLA, _apply_partial_rope
from xtuner.v1.module.rope import RopeScalingConfig


def _model(yarn: bool) -> NCPQwen35V2MLA:
    scaling = (
        RopeScalingConfig(
            type="yarn",
            factor=8.0,
            original_max_position_embeddings=32768,
            max_position_embeddings=262144,
            beta_fast=32.0,
            beta_slow=1.0,
            mscale=1.0,
            mscale_all_dim=0.0,
        )
        if yarn
        else None
    )
    return NCPQwen35V2MLA(
        hidden_size=32,
        num_attention_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_head_dim=16,
        qk_pos_emb_head_dim=64,
        v_head_dim=16,
        rotary_base=10000.0,
        rms_norm_eps=1e-6,
        rope_scaling_cfg=scaling,
    )


def _positions(device: str) -> Tensor:
    return torch.tensor([[0, 1, 4095, 32767, 32768, 65535, 131071, 262143]], device=device)


@pytest.mark.parametrize("yarn", [False, True], ids=["default", "yarn"])
class TestMLARopePrecision:
    @pytest.mark.parametrize("conversion", ["bfloat16", "half", "to"])
    def test_parent_dtype_conversion_preserves_frequencies(self, yarn: bool, conversion: str) -> None:
        model = _model(yarn)
        expected = model.inv_freq.clone()
        parent = nn.Sequential(model)
        if conversion == "to":
            parent.to(dtype=torch.bfloat16)
        else:
            getattr(parent, conversion)()
        assert next(model.parameters()).dtype in (torch.bfloat16, torch.float16)
        torch.testing.assert_close(model.inv_freq, expected, rtol=0, atol=0)
        parent.float().half().bfloat16()
        torch.testing.assert_close(model.inv_freq, expected, rtol=0, atol=0)
        assert "inv_freq" not in model.state_dict()

    def test_meta_to_empty_restores_frequencies(self, yarn: bool) -> None:
        expected = _model(yarn).inv_freq
        with torch.device("meta"):
            parent = nn.Sequential(_model(yarn))
        parent.bfloat16().to_empty(device="cpu")
        torch.testing.assert_close(parent[0].inv_freq, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_long_position_rotation_matches_fp32_frequencies(self, yarn: bool, dtype: torch.dtype) -> None:
        model = _model(yarn)
        expected_freq = model.inv_freq.clone()
        model.to(dtype=dtype)
        # FP32 input exposes phase error independently of output quantization.
        torch.manual_seed(17)
        x = torch.randn(1, 8, 2, 72)
        args = (model.rope_attention_scaling, model.qk_pos_emb_head_dim)
        expected = _apply_partial_rope(x, _positions("cpu"), expected_freq, *args)
        actual = _apply_partial_rope(x, _positions("cpu"), model.inv_freq, *args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("yarn", [False, True], ids=["default", "yarn"])
class TestMLARopePrecisionCUDA:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
    def test_rotation_output_and_gradients(self, yarn: bool, dtype: torch.dtype, compiled: bool) -> None:
        torch.manual_seed(17)
        model = _model(yarn)
        expected_freq = model.inv_freq.clone().cuda()
        model.to(device="cuda", dtype=dtype)
        torch.testing.assert_close(model.inv_freq, expected_freq, rtol=0, atol=0)
        x = torch.randn(1, 8, 2, 72, device="cuda", dtype=dtype, requires_grad=True)
        reference = x.detach().clone().requires_grad_()
        positions = _positions("cuda")
        args = (model.rope_attention_scaling, model.qk_pos_emb_head_dim)
        function = torch.compile(_apply_partial_rope, fullgraph=True) if compiled else _apply_partial_rope
        with torch.autocast("cuda", dtype=dtype):
            actual = function(x, positions, model.inv_freq, *args)
            expected = _apply_partial_rope(reference, positions, expected_freq, *args)
        upstream = torch.randn_like(actual)
        actual_grad = torch.autograd.grad(actual, x, upstream)[0]
        expected_grad = torch.autograd.grad(expected, reference, upstream)[0]
        tolerance = 0.02 if dtype == torch.bfloat16 else 0.002
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(actual[..., 64:], x[..., 64:], rtol=0, atol=0)

    def test_meta_and_device_round_trip(self, yarn: bool) -> None:
        expected = _model(yarn).inv_freq
        with torch.device("meta"):
            parent = nn.Sequential(_model(yarn))
        parent.to_empty(device="cuda").bfloat16()
        assert parent[0].inv_freq.device.type == "cuda"
        torch.testing.assert_close(parent[0].inv_freq.cpu(), expected, rtol=0, atol=0)
        parent.cpu().half().cuda()
        torch.testing.assert_close(parent[0].inv_freq.cpu(), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_mla_forward_and_backward(self, yarn: bool, dtype: torch.dtype) -> None:
        torch.manual_seed(17)
        original = _model(yarn)
        expected_freq = original.inv_freq.clone().cuda()
        model = original.to(device="cuda", dtype=dtype)
        reference = copy.deepcopy(model)
        reference.inv_freq = expected_freq
        ids = torch.zeros(1, 8, device="cuda", dtype=torch.long)
        context = SequenceContext.from_input_ids((ids,), device="cuda")
        context.position_ids = _positions("cuda")
        x = torch.randn(1, 8, 32, device="cuda", dtype=dtype, requires_grad=True)
        xr = x.detach().clone().requires_grad_()
        actual = model(x, None, context)["projected_output"]
        expected = reference(xr, None, context)["projected_output"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        upstream = torch.randn_like(actual)
        actual.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(x.grad, xr.grad, rtol=0, atol=0)
        for parameter, ref_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=0, atol=0)
