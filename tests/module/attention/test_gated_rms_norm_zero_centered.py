"""Stored-gamma initialization, explicit conversion, and local/DTensor
gradients."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, distribute_tensor
from torch.multiprocessing import spawn
from torch.nn import functional as F

from xtuner.v1.module.attention import kda
from xtuner.v1.module.rms_norm.rms_norm import RMSNorm
from xtuner.v1.ops.gated_deltanet import fused_rms_norm_gated as fused
from xtuner.v1.utils.init_weight import default_init_weights


pytestmark = pytest.mark.skipif(not fused.has_fused_rms_norm_gated, reason="requires FLA dependencies")
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _cpu_kernel(x, g, weight, bias, activation, *, residual=None, eps, prenorm=False, residual_in_fp32=False):
    states = x.float() if residual is None else x.float() + residual.float()
    normalized = F.rms_norm(states, (states.shape[-1],), None if weight is None else weight.float(), eps)
    if bias is not None:
        normalized = normalized + bias
    gate = g.float().sigmoid() if activation == "sigmoid" else F.silu(g.float())
    result = (normalized * gate).to(x.dtype)
    residual_out = states if residual_in_fp32 else states.to(x.dtype)
    return (result, residual_out) if prenorm else result


def _reference(x, gate, stored_weight, eps, activation, zero_centered):
    states = x.double()
    normalized = states * torch.rsqrt(states.square().mean(-1, keepdim=True) + eps)
    gain = 1 + stored_weight.double() if zero_centered else stored_weight.double()
    activation_value = gate.double().sigmoid() if activation == "sigmoid" else F.silu(gate.double())
    return normalized * gain * activation_value


@pytest.mark.parametrize("mode", ["default", "zero_centered"])
def test_constructor_reset_model_initializer_and_meta_materialization(mode):
    norm = fused.FusedRMSNormGated(16, type=mode)
    expected = 0 if mode == "zero_centered" else 1
    assert norm.zero_centered == (mode == "zero_centered")
    torch.testing.assert_close(norm.weight, torch.full_like(norm.weight, expected))
    holder = nn.Module()
    holder.o_norm = norm
    with torch.no_grad():
        norm.weight.fill_(9)
        initialized = default_init_weights(holder)
    assert initialized == {"o_norm.weight"}
    torch.testing.assert_close(norm.weight, torch.full_like(norm.weight, expected))
    norm.reset_parameters()
    torch.testing.assert_close(norm.weight, torch.full_like(norm.weight, expected))
    with torch.device("meta"):
        meta = fused.FusedRMSNormGated(16, type=mode)
    meta.to_empty(device="cpu")
    meta.reset_parameters()
    torch.testing.assert_close(meta.weight, torch.full_like(meta.weight, expected))
    # The pre-existing non-gated implementation keeps its own initialization contract.
    ordinary = RMSNorm(16, type=mode)
    torch.testing.assert_close(ordinary.weight, torch.full_like(ordinary.weight, expected))


@pytest.mark.parametrize("mode", ["default", "zero_centered"])
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_cpu_nonzero_stored_weight_forward_and_all_gradients(monkeypatch, mode, activation):
    monkeypatch.setattr(fused, "rms_norm_gated", _cpu_kernel)
    torch.manual_seed(17)
    norm = fused.FusedRMSNormGated(16, eps=1e-6, activation=activation, type=mode)
    with torch.no_grad():
        norm.weight.uniform_(-0.2, 0.4)
    x = torch.randn(1, 9, 3, 16, requires_grad=True)
    gate = torch.randn_like(x, requires_grad=True)
    upstream = torch.randn_like(x)
    actual = norm(x, gate)
    actual.backward(upstream)
    x_ref, gate_ref, weight_ref = [t.detach().double().requires_grad_() for t in (x, gate, norm.weight)]
    expected = _reference(x_ref, gate_ref, weight_ref, norm.eps, activation, mode == "zero_centered")
    expected.backward(upstream.double())
    torch.testing.assert_close(actual.double(), expected, rtol=2e-5, atol=2e-6)
    for value, reference in zip((x.grad, gate.grad, norm.weight.grad), (x_ref.grad, gate_ref.grad, weight_ref.grad)):
        assert value is not None and value.isfinite().all() and value.abs().sum() > 0
        torch.testing.assert_close(value.double(), reference, rtol=2e-5, atol=2e-6)


def test_checkpoint_conversion_is_explicit_nonmutating_and_preserves_keys(monkeypatch):
    monkeypatch.setattr(fused, "rms_norm_gated", _cpu_kernel)
    direct = fused.FusedRMSNormGated(8, activation="sigmoid")
    gamma = fused.FusedRMSNormGated(8, activation="sigmoid", type="zero_centered")
    with torch.no_grad():
        direct.weight.copy_(torch.linspace(0.7, 1.3, 8))
    checkpoint = {key: value.clone() for key, value in direct.state_dict().items()}
    gamma.load_state_dict(checkpoint, strict=True)
    assert list(checkpoint) == list(gamma.state_dict()) == ["weight"]
    assert torch.equal(gamma.weight, checkpoint["weight"])
    x, gate = torch.randn(1, 4, 8), torch.randn(1, 4, 8)
    assert not torch.allclose(direct(x, gate), gamma(x, gate))
    converted = fused.gated_rms_norm_gain_to_gamma(checkpoint["weight"])
    assert converted.data_ptr() != checkpoint["weight"].data_ptr()
    torch.testing.assert_close(checkpoint["weight"], direct.weight)
    gamma.load_state_dict({"weight": converted}, strict=True)
    torch.testing.assert_close(direct(x, gate), gamma(x, gate), rtol=2e-6, atol=1e-7)
    with pytest.raises(TypeError, match="floating point"):
        fused.gated_rms_norm_gain_to_gamma(torch.ones(8, dtype=torch.long))
    with pytest.raises(ValueError, match="Unsupported RMSNorm type"):
        fused.FusedRMSNormGated(8, type="invalid")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_effective_gamma_is_fp32_and_preserves_forward_contract(monkeypatch, dtype):
    captured = {}
    sentinel = object()

    def kernel(*args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return sentinel

    monkeypatch.setattr(fused, "rms_norm_gated", kernel)
    norm = fused.FusedRMSNormGated(8, type="zero_centered").to(dtype)
    with torch.no_grad():
        norm.weight.fill_(0.25)
    x, gate, residual = (torch.randn(1, 4, 8, dtype=dtype) for _ in range(3))
    assert norm(x, gate, residual, prenorm=True, residual_in_fp32=True) is sentinel
    assert captured["args"][0] is x and captured["args"][1] is gate
    weight = captured["args"][2]
    assert weight.dtype == torch.float32
    torch.testing.assert_close(weight, torch.full_like(weight, 1.25))
    assert captured["kwargs"] == dict(residual=residual, eps=norm.eps, prenorm=True, residual_in_fp32=True)


@pytest.mark.parametrize("mode", ["default", "zero_centered"])
def test_kda_config_roundtrip_initialization_and_sequence_path(monkeypatch, mode):
    monkeypatch.setattr(fused, "rms_norm_gated", _cpu_kernel)
    config = kda.KDAConfig(num_heads=2, head_dim=4, rms_norm_type=mode)
    restored = kda.KDAConfig.model_validate_json(config.model_dump_json())
    module = restored.build(hidden_size=8)
    with torch.no_grad():
        default_init_weights(module)
    assert module.o_norm.zero_centered == (mode == "zero_centered")
    expected = 0 if mode == "zero_centered" else 1
    torch.testing.assert_close(module.o_norm.weight, torch.full_like(module.o_norm.weight, expected))
    with torch.no_grad():
        module.o_norm.weight.add_(0.3)

    # Keep actual projections, output norm and SP reshapes; substitute only CUDA operators/collectives.
    def conv(*, x, **kwargs):
        return x, None

    monkeypatch.setattr(kda, "_fla_causal_conv1d", conv)
    monkeypatch.setattr(kda, "chunk_kda", lambda **kwargs: (kwargs["v"], None))
    monkeypatch.setattr(kda, "ulysses_all_to_all", lambda x, **kwargs: x)
    x = torch.randn(1, 7, 8, requires_grad=True)
    context = SimpleNamespace(cu_seq_lens_q=torch.tensor([0, 3, 7]), sequence_parallel_mesh=None, sp_rank=0)
    full = module(x, context)["projected_output"]
    context.sequence_parallel_mesh = SimpleNamespace(size=lambda: 1)
    sp = module.forward_for_sp(x, context)["projected_output"]
    torch.testing.assert_close(full, sp, rtol=0, atol=0)
    upstream = torch.randn_like(full)
    params = (x, module.o_norm.weight)
    direct_grads = torch.autograd.grad(full, params, upstream, retain_graph=True)
    sp_grads = torch.autograd.grad(sp, params, upstream)
    for actual, wanted in zip(direct_grads, sp_grads):
        torch.testing.assert_close(actual, wanted)


def _dtensor_sequence_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        torch.manual_seed(21)
        mesh = DeviceMesh("cpu", [0, 1])
        norm = fused.FusedRMSNormGated(16, type="zero_centered", activation="sigmoid")
        with torch.no_grad():
            norm.weight.uniform_(-0.2, 0.3)
        original = norm.weight.detach().clone()
        norm.weight = nn.Parameter(distribute_tensor(norm.weight.detach(), mesh, [Replicate()]))
        gain = distribute_tensor(original + 1, mesh, [Replicate()])
        converted = fused.gated_rms_norm_gain_to_gamma(gain)
        assert converted.placements == gain.placements
        torch.testing.assert_close(converted.to_local(), original)
        x = torch.randn(1, 8, 16)
        gate = torch.randn_like(x)
        upstream = torch.randn_like(x)
        start = rank * 4
        local_x = x[:, start : start + 4].clone().requires_grad_()
        local_gate = gate[:, start : start + 4].clone().requires_grad_()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(fused, "rms_norm_gated", _cpu_kernel)
            actual = norm(local_x, local_gate)
            actual.backward(upstream[:, start : start + 4])
        x_ref, gate_ref, gamma_ref = [t.double().requires_grad_() for t in (x, gate, original)]
        expected = _reference(x_ref, gate_ref, gamma_ref, norm.eps, "sigmoid", True)
        expected.backward(upstream.double())
        torch.testing.assert_close(actual.double(), expected[:, start : start + 4], rtol=2e-5, atol=2e-6)
        for actual_grad, expected_grad in [(local_x.grad, x_ref.grad), (local_gate.grad, gate_ref.grad)]:
            torch.testing.assert_close(actual_grad.double(), expected_grad[:, start : start + 4], rtol=2e-5, atol=2e-6)
        gamma_grad = norm.weight.grad.to_local()
        dist.all_reduce(gamma_grad)
        torch.testing.assert_close(gamma_grad.double(), gamma_ref.grad, rtol=2e-5, atol=2e-6)
    finally:
        dist.destroy_process_group()


def test_dtensor_gamma_and_sequence_shards_match_full_reference(tmp_path):
    spawn(_dtensor_sequence_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_real_cuda_gamma_kernel_forward_and_all_gradients(dtype, activation):
    torch.manual_seed(9)
    norm = fused.FusedRMSNormGated(128, eps=1e-6, activation=activation, type="zero_centered").cuda().to(dtype)
    with torch.no_grad():
        norm.weight.uniform_(-0.2, 0.3)
    x = torch.randn(1, 23, 4, 128, device="cuda", dtype=dtype, requires_grad=True)
    gate = torch.randn_like(x, requires_grad=True)
    upstream = torch.randn_like(x)
    actual = norm(x, gate)
    actual.backward(upstream)
    x_ref, gate_ref, gamma_ref = [t.detach().double().requires_grad_() for t in (x, gate, norm.weight)]
    expected = _reference(x_ref, gate_ref, gamma_ref, norm.eps, activation, True)
    expected.backward(upstream.double())
    atol, rtol = (0.04, 0.04) if dtype == torch.bfloat16 else (3e-5, 3e-5)
    torch.testing.assert_close(actual.double(), expected, atol=atol, rtol=rtol)
    for actual_grad, expected_grad in [
        (x.grad, x_ref.grad),
        (gate.grad, gate_ref.grad),
        (norm.weight.grad, gamma_ref.grad),
    ]:
        assert actual_grad is not None and actual_grad.isfinite().all()
        torch.testing.assert_close(actual_grad.double(), expected_grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("mode", ["default", "zero_centered"])
def test_inherited_positional_affine_and_factory_arguments_remain_supported(monkeypatch, mode):
    monkeypatch.setattr(fused, "rms_norm_gated", _cpu_kernel)
    norm = fused.FusedRMSNormGated(8, True, 1e-6, "sigmoid", torch.device("cpu"), torch.float64, type=mode)
    assert norm.weight.dtype == torch.float64 and norm.weight.device.type == "cpu"
    assert norm.eps == 1e-6 and norm.activation == "sigmoid"
    no_affine = fused.FusedRMSNormGated(8, False, 1e-6, "sigmoid", type=mode)
    assert no_affine.weight is None and no_affine.state_dict() == {}
    x, gate = torch.randn(1, 4, 8), torch.randn(1, 4, 8)
    expected = _reference(x, gate, torch.ones(8), no_affine.eps, "sigmoid", False)
    torch.testing.assert_close(no_affine(x, gate).double(), expected, rtol=2e-5, atol=2e-6)
