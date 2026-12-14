"""Fullgraph Inductor convolution boundaries with changing packed documents."""

import copy

import pytest
import torch
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention import kda
from xtuner.v1.ops.gated_deltanet import kda_causal_conv1d as boundary


pytestmark = pytest.mark.skipif(not kda.has_fla_kda, reason="requires FLA dependencies")
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _cpu_conv(x, weight, bias, cu_seqlens, activation):
    output = []
    boundaries = [0, x.shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        document = F.pad(x[:, start:end].transpose(1, 2), (weight.shape[-1] - 1, 0))
        value = F.conv1d(document, weight[:, None], bias, groups=x.shape[-1]).transpose(1, 2)
        output.append(F.silu(value))
    return torch.cat(output, dim=1).contiguous()


def _cpu_backward(x, weight, bias, cu_seqlens, activation, dy):
    # Custom-op implementations run below autograd dispatch. Use the analytic
    # convolution/SiLU derivative rather than attempting nested autograd here.
    dx, dw = torch.zeros_like(x), torch.zeros_like(weight)
    db = None if bias is None else torch.zeros_like(bias)
    boundaries = [0, x.shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        document = x[:, start:end]
        padded = F.pad(document.transpose(1, 2), (weight.shape[-1] - 1, 0))
        preactivation = F.conv1d(padded, weight[:, None], bias, groups=x.shape[-1]).transpose(1, 2)
        sigmoid = preactivation.sigmoid()
        dz = dy[:, start:end] * sigmoid * (1 + preactivation * (1 - sigmoid))
        for lag in range(min(end - start, weight.shape[-1])):
            dx[:, start : end - lag] += dz[:, lag:] * weight[:, -1 - lag]
            dw[:, -1 - lag] += (dz[:, lag:] * document[:, : end - start - lag]).sum((0, 1))
        if db is not None:
            db += dz.sum((0, 1))
    return dx, dw, db


def _oracle(x, weight, bias, lengths):
    # Explicit time/channel stencil, independent of either FLA or grouped conv1d.
    documents = []
    start = 0
    for length in lengths:
        values = []
        for time in range(length):
            value = x.new_zeros(x.shape[0], x.shape[-1])
            for lag in range(min(time + 1, weight.shape[-1])):
                value = value + x[:, start + time - lag] * weight[:, 0, -1 - lag]
            if bias is not None:
                value = value + bias
            values.append(value * value.sigmoid())
        documents.append(torch.stack(values, dim=1))
        start += length
    return torch.cat(documents, dim=1).sin() * 0.7


def _check_inductor_boundary(device, dtype, bias):
    torch._dynamo.reset()
    from torch._inductor import metrics

    metrics.reset()
    torch.manual_seed(31)
    module = kda.KDAShortConvolution(hidden_size=8, kernel_size=4, bias=bias, compile_boundary=True).to(device, dtype)
    with torch.no_grad():
        module.weight.uniform_(-0.2, 0.2)
        if module.bias is not None:
            module.bias.uniform_(-0.1, 0.1)
    original_keys = tuple(module.state_dict())

    def step(x, boundaries):
        result, final_state = module(x, cu_seqlens=boundaries)
        assert final_state is None
        return result.sin() * 0.7

    compiled = torch.compile(step, backend="inductor", fullgraph=True, dynamic=True)
    try:
        for lengths in [(16,), (5, 11), (3, 2, 11), (8, 8)]:
            boundaries = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device, dtype=torch.int32)
            # Reproduce the actual model caller; the boundary count changes on the same compiled function.
            torch._dynamo.mark_dynamic(boundaries, 0)
            x = torch.randn(1, sum(lengths), 8, device=device, dtype=dtype, requires_grad=True)
            ref_x = x.detach().double().requires_grad_()
            ref_weight = module.weight.detach().double().requires_grad_()
            ref_bias = None if module.bias is None else module.bias.detach().double().requires_grad_()
            actual = compiled(x, boundaries)
            expected = _oracle(ref_x, ref_weight, ref_bias, lengths)
            upstream = torch.randn_like(actual) * 0.1
            module.zero_grad(set_to_none=True)
            actual.backward(upstream)
            expected.backward(upstream.double())
            atol, rtol = (0.015, 0.04) if dtype == torch.bfloat16 else (2e-5, 2e-5)
            torch.testing.assert_close(actual.double(), expected, atol=atol, rtol=rtol)
            pairs = [(x.grad, ref_x.grad), (module.weight.grad, ref_weight.grad)]
            if ref_bias is not None:
                pairs.append((module.bias.grad, ref_bias.grad))
            for actual_grad, expected_grad in pairs:
                assert actual_grad is not None and actual_grad.isfinite().all()
                torch.testing.assert_close(actual_grad.double(), expected_grad, atol=atol, rtol=rtol)
            assert tuple(module.state_dict()) == original_keys
        from torch._dynamo.utils import counters
        from torch._inductor import metrics

        assert counters["stats"]["unique_graphs"] > 0
        assert metrics.generated_kernel_count > 0
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("bias", [False, True])
def test_cpu_actual_inductor_fullgraph_and_changing_documents(monkeypatch, bias):
    monkeypatch.setattr(boundary, "_fla_forward", _cpu_conv)
    monkeypatch.setattr(boundary, "_fla_backward", _cpu_backward)
    _check_inductor_boundary("cpu", torch.float32, bias)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_real_cuda_inductor_fullgraph_and_changing_documents(dtype, bias):
    _check_inductor_boundary("cuda", dtype, bias)


def test_boundary_is_explicit_and_rejects_unsupported_inference_contracts(monkeypatch):
    config = kda.KDAConfig(num_heads=2, head_dim=4)
    assert not config.conv_compile_boundary
    selected = config.model_copy(update={"conv_compile_boundary": True})
    rebuilt = kda.KDAConfig.model_validate_json(selected.model_dump_json()).build(hidden_size=8)
    assert all(conv.compile_boundary for conv in (rebuilt.q_conv1d, rebuilt.k_conv1d, rebuilt.v_conv1d))
    original = kda.KDAShortConvolution(hidden_size=8, kernel_size=4)
    assert not original.compile_boundary
    keys = tuple(original.state_dict())
    called = []

    def legacy(**kwargs):
        called.append(kwargs)
        return kwargs["x"], None

    monkeypatch.setattr(kda, "_fla_causal_conv1d", legacy)
    x = torch.randn(1, 8, 8)
    assert original(x)[0] is x and len(called) == 1
    original.compile_boundary = True
    assert tuple(original.state_dict()) == keys
    for arguments in [{"cache": torch.zeros(1)}, {"output_final_state": True}, {"residual": x}]:
        with pytest.raises(ValueError, match="stateless training"):
            original(x, **arguments)
    original.backend = "cuda"
    with pytest.raises(ValueError, match="Triton backend"):
        original(x)


@requires_cuda
def test_full_kda_inductor_partial_graph_changing_documents_and_all_gradients():
    # Attention compilation is a separate caller choice; do not relax master fullgraph configs.
    torch._dynamo.reset()
    torch.manual_seed(43)
    module = (
        kda.KDAConfig(
            num_key_heads=2, num_value_heads=4, head_dim=128, conv_compile_boundary=True, rms_norm_type="zero_centered"
        )
        .build(hidden_size=128)
        .cuda()
        .bfloat16()
    )
    module.A_log = torch.nn.Parameter(module.A_log.float())
    module.dt_bias = torch.nn.Parameter(module.dt_bias.float())
    module.init_extra_weights()
    with torch.no_grad():
        module.o_norm.weight.uniform_(-0.15, 0.15)
    reference = copy.deepcopy(module)
    for convolution in (reference.q_conv1d, reference.k_conv1d, reference.v_conv1d):
        convolution.compile_boundary = False
    compiled = torch.compile(module, backend="inductor", fullgraph=False, dynamic=True)
    try:
        for lengths in [(128,), (67, 5, 65)]:
            context = SequenceContext.from_input_ids(
                tuple(torch.ones(1, length, device="cuda", dtype=torch.long) for length in lengths), device="cuda"
            )
            torch._dynamo.mark_dynamic(context.cu_seq_lens_q, 0)
            torch._dynamo.mark_dynamic(context.cu_seq_lens_k, 0)
            x = torch.randn(1, sum(lengths), 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            expected_x = x.detach().clone().requires_grad_()
            module.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            actual = compiled(x, context)
            expected = reference(expected_x, context)
            for name in ("raw_output", "projected_output"):
                torch.testing.assert_close(actual[name], expected[name], rtol=0.03, atol=0.002)
            upstream = torch.randn_like(actual["projected_output"]) * 0.01
            actual["projected_output"].backward(upstream)
            expected["projected_output"].backward(upstream)
            pairs = [("input", x.grad, expected_x.grad)]
            pairs.extend(
                (name, parameter.grad, dict(reference.named_parameters())[name].grad)
                for name, parameter in module.named_parameters()
            )
            for name, actual_grad, expected_grad in pairs:
                assert actual_grad is not None and expected_grad is not None, name
                assert actual_grad.isfinite().all(), name
                relative_error = (
                    actual_grad.float() - expected_grad.float()
                ).norm() / expected_grad.float().norm().clamp_min(1e-8)
                assert relative_error < 0.05, (name, relative_error)
    finally:
        torch._dynamo.reset()
