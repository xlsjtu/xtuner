import copy
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from xtuner.v1.module.decoder_layer.dense_decoder_layer import DenseMLP
from xtuner.v1.module.decoder_layer.fused_swiglu import FusedSwiGLUMLP
from xtuner.v1.ops import fused_swiglu as fused_swiglu_ops


def _build_mlp(kind: str, device: str) -> DenseMLP | FusedSwiGLUMLP:
    torch.manual_seed(45)
    if kind == "dense":
        model = DenseMLP(hidden_size=16, intermediate_size=24, hidden_act="silu")
    else:
        model = FusedSwiGLUMLP(16, 24)
    return model.to(device=device, dtype=torch.bfloat16)


def _eager_forward(model: DenseMLP | FusedSwiGLUMLP, x: torch.Tensor) -> torch.Tensor:
    if isinstance(model, DenseMLP):
        return model.down_proj(model.act_fn(model.gate_proj(x), model.up_proj(x)))
    gate, up = model.fc1(x).chunk(2, dim=-1)
    return model.fc2((F.silu(gate.float()) * up.float()).to(gate.dtype))


@pytest.mark.parametrize("kind", ["dense", "fused"])
def test_cpu_input_stays_eager_when_process_default_enables_fused(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", True)
    model = _build_mlp(kind, "cpu")
    assert model.use_fused_swiglu
    module = "dense_decoder_layer" if kind == "dense" else "fused_swiglu"
    fused = Mock(side_effect=AssertionError("CPU input must not launch the Triton kernel"))
    monkeypatch.setattr(f"xtuner.v1.module.decoder_layer.{module}.fused_swiglu", fused)
    x = torch.randn(8, 16, dtype=torch.bfloat16)
    torch.testing.assert_close(model(x), _eager_forward(model, x), rtol=0, atol=0)
    fused.assert_not_called()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize("kind", ["dense", "fused"])
def test_cuda_default_preserves_eager_forward_and_backward(kind: str, backward: bool) -> None:
    assert not fused_swiglu_ops._FUSED_SWIGLU_ENABLED
    model = _build_mlp(kind, "cuda")
    reference_model = copy.deepcopy(model)
    x = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    output = model(x)
    reference = _eager_forward(reference_model, reference_x)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    if backward:
        upstream = torch.randn_like(output)
        gradients = torch.autograd.grad(output, (x, *model.parameters()), upstream)
        reference_gradients = torch.autograd.grad(reference, (reference_x, *reference_model.parameters()), upstream)
        for gradient, reference_gradient in zip(gradients, reference_gradients, strict=True):
            torch.testing.assert_close(gradient, reference_gradient, rtol=0, atol=0)
