"""KDA wiring on CPU and real CUDA math against an independent torch
recurrence."""

import copy
import json
import math
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.multiprocessing import spawn
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention import kda


pytestmark = pytest.mark.skipif(not kda.has_fla_kda, reason="requires FLA dependencies")
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _relative_error(actual, expected):
    a, b = actual.detach().float(), expected.detach().float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _torch_reference(module, x, lengths, beta_mode="sigmoid"):
    """Only torch operators: document-local causal conv and per-token delta update."""
    heads, dim = module.num_value_heads, module.head_dim

    def convolve(projection, convolution):
        projected = F.linear(x, projection.weight)
        chunks = []
        offset = 0
        for length in lengths:
            document = projected[:, offset : offset + length].transpose(1, 2)
            document = F.pad(document, (convolution.weight.shape[-1] - 1, 0))
            output = F.conv1d(document, convolution.weight, convolution.bias, groups=projected.shape[-1])
            chunks.append(F.silu(output).transpose(1, 2))
            offset += length
        return torch.cat(chunks, dim=1)

    q = convolve(module.q_proj, module.q_conv1d).reshape(1, -1, module.num_key_heads, dim)
    key = convolve(module.k_proj, module.k_conv1d).reshape_as(q)
    value = convolve(module.v_proj, module.v_conv1d).reshape(1, -1, heads, dim)
    q = q.repeat_interleave(heads // module.num_key_heads, dim=2)
    key = key.repeat_interleave(heads // module.num_key_heads, dim=2)
    # FLA's L2 normalization rounds the normalized Q/K to their input dtype.
    q = (q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)
    key = (key.float() * torch.rsqrt(key.float().square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)
    logits = F.linear(x, module.b_proj.weight).float()
    beta = logits if beta_mode == "missing" else logits.sigmoid()
    if beta_mode == "double":
        beta = beta.sigmoid()
    raw_decay = F.linear(F.linear(x, module.f_a_proj.weight), module.f_b_proj.weight).float()
    raw_decay = raw_decay.reshape(1, -1, heads, dim) + module.dt_bias.float().reshape(heads, dim)
    rate = module.A_log.float().exp().reshape(heads, 1)
    if module.gate_lower_bound is None:
        decay = -rate * F.softplus(raw_decay)
    else:
        decay = module.gate_lower_bound * torch.sigmoid(rate * raw_decay)
        assert (decay >= module.gate_lower_bound).all() and (decay <= 0).all()
    outputs = []
    offset = 0
    for length in lengths:
        state = torch.zeros(heads, dim, dim, device=x.device, dtype=torch.float32)
        for t in range(offset, offset + length):
            kt, vt = key[0, t].float(), value[0, t].float()
            decayed = state * decay[0, t].exp().unsqueeze(-1)
            prediction = (kt.unsqueeze(-1) * decayed).sum(-2)
            update = beta[0, t].unsqueeze(-1) * (vt - prediction)
            state = decayed + kt.unsqueeze(-1) * update.unsqueeze(-2)
            outputs.append(((q[0, t].float() / math.sqrt(dim)).unsqueeze(-1) * state).sum(-2))
        offset += length
    recurrent_output = torch.stack(outputs).unsqueeze(0).to(x.dtype)
    if module.use_full_rank_gate:
        output_gate = F.linear(x, module.g_proj.weight)
    else:
        output_gate = F.linear(F.linear(x, module.g_a_proj.weight), module.g_b_proj.weight)
    output_gate = output_gate.reshape_as(recurrent_output).float().sigmoid()
    normalized = recurrent_output.float() * torch.rsqrt(
        recurrent_output.float().square().mean(-1, keepdim=True) + module.o_norm.eps
    )
    raw_output = (normalized * module.o_norm.weight.float() * output_gate).to(x.dtype).flatten(2)
    return F.linear(raw_output, module.o_proj.weight), raw_output


def _check_reference(monkeypatch, *, hidden_size, key_heads, value_heads, lower_bound, full_rank):
    torch.manual_seed(20261029)
    module = (
        kda.KDAConfig(
            num_key_heads=key_heads,
            num_value_heads=value_heads,
            head_dim=128,
            gate_lower_bound=lower_bound,
            use_full_rank_gate=full_rank,
            rms_norm_eps=1e-6,
        )
        .build(hidden_size=hidden_size)
        .cuda()
        .bfloat16()
    )
    module.A_log = nn.Parameter(module.A_log.float())
    module.init_extra_weights()
    with torch.no_grad():
        module.b_proj.weight.zero_()
        module.b_proj.weight[:, 0] = torch.linspace(-2, 2, value_heads, device="cuda")
    reference = copy.deepcopy(module)
    lengths = (67, 5, 65)
    x = torch.randn(1, sum(lengths), hidden_size, device="cuda", dtype=torch.bfloat16)
    x[..., 0] = 1
    x.requires_grad_()
    expected_x = x.detach().clone().requires_grad_()
    context = SequenceContext.from_input_ids(
        tuple(torch.ones(1, n, device="cuda", dtype=torch.long) for n in lengths), device="cuda"
    )
    real_chunk = kda.chunk_kda
    calls = []

    def checked_chunk(**kwargs):
        expected_beta = module.b_proj(x).float().sigmoid()
        torch.testing.assert_close(kwargs["beta"], expected_beta, rtol=0, atol=0)
        assert "use_beta_sigmoid_in_kernel" not in kwargs
        assert kwargs["use_gate_in_kernel"] and kwargs["use_qk_l2norm_in_kernel"]
        calls.append(kwargs["beta"].detach())
        return real_chunk(**kwargs)

    monkeypatch.setattr(kda, "chunk_kda", checked_chunk)
    result = module(x, context)
    expected, expected_raw = _torch_reference(reference, expected_x, lengths)
    errors = {
        "projected_output": _relative_error(result["projected_output"], expected),
        "raw_output": _relative_error(result["raw_output"], expected_raw),
    }
    assert len(calls) == 1
    assert all(value <= 0.015 for value in errors.values()), errors
    upstream = torch.randn_like(expected) * 0.01
    result["projected_output"].backward(upstream)
    expected.backward(upstream)
    gradients = {"input": (x.grad, expected_x.grad)}
    gradients.update(
        {name: (p.grad, dict(reference.named_parameters())[name].grad) for name, p in module.named_parameters()}
    )
    for name, (actual_grad, expected_grad) in gradients.items():
        assert actual_grad is not None and expected_grad is not None, name
        assert torch.isfinite(actual_grad).all() and torch.isfinite(expected_grad).all(), name
        if expected_grad.count_nonzero() == 0:
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=1e-6, msg=name)
        else:
            errors[name] = _relative_error(actual_grad, expected_grad)
            assert errors[name] <= 0.05, (name, errors[name])
    with torch.no_grad():
        missing, _ = _torch_reference(reference, expected_x, lengths, beta_mode="missing")
        double, _ = _torch_reference(reference, expected_x, lengths, beta_mode="double")
    controls = {"missing": _relative_error(missing, expected), "double": _relative_error(double, expected)}
    assert min(controls.values()) > 0.10, controls
    print(
        "KDA_TORCH_ORACLE "
        + json.dumps(
            dict(
                hidden_size=hidden_size,
                key_heads=key_heads,
                value_heads=value_heads,
                lower_bound=lower_bound,
                full_rank=full_rank,
                errors=errors,
                negative_controls=controls,
            )
        ),
        flush=True,
    )


@requires_cuda
def test_production_kda_matches_independent_torch_forward_and_gradients(monkeypatch):
    _check_reference(monkeypatch, hidden_size=1536, key_heads=12, value_heads=24, lower_bound=-5, full_rank=True)


@requires_cuda
@pytest.mark.parametrize("lower_bound,full_rank", [(None, True), (-5, False)])
def test_optional_kda_gates_match_independent_torch(monkeypatch, lower_bound, full_rank):
    _check_reference(
        monkeypatch, hidden_size=128, key_heads=2, value_heads=4, lower_bound=lower_bound, full_rank=full_rank
    )


@requires_cuda
def test_real_kernel_single_token_beta_matches_analytic_formula():
    torch.manual_seed(17)
    heads, dim = 24, 128
    q = torch.zeros(1, 24, heads, dim, device="cuda", dtype=torch.bfloat16)
    q[..., 0] = 1
    values = torch.randn_like(q)
    logits = torch.linspace(-8, 8, heads, device="cuda").reshape(1, 1, heads).expand(1, 24, heads)
    logits = logits.clone().requires_grad_()
    output, _ = kda.chunk_kda(
        q=q,
        k=q,
        v=values,
        g=torch.zeros_like(q),
        beta=logits.sigmoid(),
        A_log=torch.zeros(heads, device="cuda"),
        dt_bias=torch.zeros(heads * dim, device="cuda"),
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5,
        state_v_first=True,
        cu_seqlens=torch.arange(25, device="cuda", dtype=torch.int32),
    )
    expected = values.float() * logits.sigmoid().unsqueeze(-1) / (math.sqrt(dim) * (1 + 1e-6))
    torch.testing.assert_close(output.float(), expected, rtol=0.01, atol=1e-7)
    upstream = torch.randn_like(output)
    actual_grad = torch.autograd.grad(output, logits, upstream)[0]
    expected_grad = torch.autograd.grad(expected, logits, upstream.float())[0]
    error = _relative_error(actual_grad, expected_grad)
    assert error <= 0.01, error
    print(
        "KDA_ANALYTIC_BETA " + json.dumps(dict(output_error=_relative_error(output, expected), gradient_error=error))
    )


def _install_cpu_kernels(monkeypatch, *, mock_collectives=True):
    """Replace GPU computations only; retain production projections, conv
    materialization and head/SP wiring."""

    def causal_conv(*, x, weight, bias, cu_seqlens, **kwargs):
        assert kwargs["initial_state"] is None and not kwargs["output_final_state"]
        assert kwargs["activation"] == "silu"
        outputs = []
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
            document = F.pad(x[:, start:end].transpose(1, 2), (weight.shape[-1] - 1, 0))
            outputs.append(F.silu(F.conv1d(document, weight[:, None], bias, groups=x.shape[-1])).transpose(1, 2))
        return torch.cat(outputs, dim=1), None

    def recurrent_kernel(**kwargs):
        assert kwargs["state_v_first"] is True
        assert kwargs["use_gate_in_kernel"] and kwargs["use_qk_l2norm_in_kernel"]
        assert kwargs["initial_state"] is None and not kwargs["output_final_state"]
        assert "use_beta_sigmoid_in_kernel" not in kwargs
        q, key, value = [kwargs[name] for name in ("q", "k", "v")]
        heads, dim = value.shape[-2:]
        assert q.shape == key.shape == value.shape == kwargs["g"].shape
        q, key = [
            (t.float() * torch.rsqrt(t.float().square().sum(-1, keepdim=True) + 1e-6)).to(t.dtype) for t in (q, key)
        ]
        raw = kwargs["g"].float() + kwargs["dt_bias"].reshape(heads, dim)
        rate = kwargs["A_log"].exp().reshape(heads, 1)
        decay = kwargs["lower_bound"] * (rate * raw).sigmoid() if kwargs["safe_gate"] else -rate * F.softplus(raw)
        output = []
        boundaries = kwargs["cu_seqlens"].tolist()
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            state = value.new_zeros(heads, dim, dim, dtype=torch.float32)
            for t in range(start, end):
                k_t = key[0, t].float()
                state = decay[0, t].exp()[:, :, None] * state
                delta = kwargs["beta"][0, t, :, None] * (value[0, t].float() - torch.einsum("hk,hkv->hv", k_t, state))
                state = state + torch.einsum("hk,hv->hkv", k_t, delta)
                output.append(torch.einsum("hk,hkv->hv", q[0, t].float(), state) / math.sqrt(dim))
        return torch.stack(output)[None].to(value.dtype), None

    def gated_norm(self, x, g):
        normalized = F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps)
        return (normalized * g.float().sigmoid()).to(x.dtype)

    monkeypatch.setattr(kda, "_fla_causal_conv1d", causal_conv)
    monkeypatch.setattr(kda, "chunk_kda", recurrent_kernel)
    monkeypatch.setattr(kda.FusedRMSNormGated, "forward", gated_norm)
    if mock_collectives:
        monkeypatch.setattr(kda, "ulysses_all_to_all", lambda x, **kwargs: x)


@pytest.fixture
def cpu_kda_kernels(monkeypatch):
    _install_cpu_kernels(monkeypatch)


@pytest.mark.parametrize("sp", [False, True])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("full_rank", [False, True])
def test_cpu_grouped_wiring_matches_independent_recurrence(cpu_kda_kernels, sp, lower_bound, full_rank):
    torch.manual_seed(81)
    module = kda.KDAConfig(
        num_key_heads=2, num_value_heads=4, head_dim=4, gate_lower_bound=lower_bound, use_full_rank_gate=full_rank
    ).build(hidden_size=8)
    module.init_extra_weights()
    reference = copy.deepcopy(module)
    x = torch.randn(1, 7, 8, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    lengths = (3, 4)
    ctx = SimpleNamespace(
        cu_seq_lens_q=torch.tensor([0, 3, 7], dtype=torch.int32),
        sequence_parallel_mesh=SimpleNamespace(size=lambda: 1) if sp else None,
        sp_rank=0,
    )
    method = module.forward_for_sp if sp else module.forward
    actual = method(x, ctx)
    expected, expected_raw = _torch_reference(reference, y, lengths)
    torch.testing.assert_close(actual["projected_output"], expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual["raw_output"], expected_raw, rtol=2e-5, atol=2e-6)
    upstream = torch.randn_like(expected)
    actual["projected_output"].backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, y.grad, rtol=2e-4, atol=2e-5)
    for name, parameter in module.named_parameters():
        wanted = dict(reference.named_parameters())[name].grad
        assert parameter.grad is not None and wanted is not None, name
        torch.testing.assert_close(parameter.grad, wanted, rtol=2e-4, atol=2e-5, msg=name)
    changed = x.detach().clone()
    changed[:, :3] += 10
    with torch.no_grad():
        isolated = method(changed, ctx)["projected_output"]
    torch.testing.assert_close(isolated[:, 3:], actual["projected_output"][:, 3:], rtol=0, atol=0)
    tail_grad = torch.autograd.grad(method(x, ctx)["projected_output"][:, 3:].sum(), x)[0]
    assert tail_grad[:, :3].count_nonzero() == 0


def _cpu_sp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        with pytest.MonkeyPatch.context() as monkeypatch:
            _install_cpu_kernels(monkeypatch, mock_collectives=False)
            for full_rank in (True, False):
                torch.manual_seed(23)
                module = kda.KDAConfig(
                    num_key_heads=2, num_value_heads=4, head_dim=4, use_full_rank_gate=full_rank
                ).build(hidden_size=8)
                module.init_extra_weights()
                documents = tuple(torch.ones(1, n, dtype=torch.long) for n in (3, 5))
                full_ctx = SequenceContext.from_input_ids(documents, device="cpu")
                x = torch.randn(1, 8, 8, requires_grad=True)
                upstream = torch.randn_like(x)
                expected = module(x, full_ctx)["projected_output"]
                expected.backward(upstream)
                expected_x_grad = x.grad.clone()
                expected_grads = {name: p.grad.clone() for name, p in module.named_parameters()}
                module.zero_grad(set_to_none=True)
                ctx = SequenceContext.from_input_ids(documents, device="cpu").split(mesh)
                start = rank * 4
                local_x = x.detach()[:, start : start + 4].clone().requires_grad_()
                actual = module(local_x, ctx)["projected_output"]
                actual.backward(upstream[:, start : start + 4])
                torch.testing.assert_close(actual, expected[:, start : start + 4], rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(local_x.grad, expected_x_grad[:, start : start + 4], rtol=2e-4, atol=2e-5)
                for name, parameter in module.named_parameters():
                    assert parameter.grad is not None, name
                    dist.all_reduce(parameter.grad)
                    torch.testing.assert_close(parameter.grad, expected_grads[name], rtol=2e-4, atol=2e-5, msg=name)
    finally:
        dist.destroy_process_group()


def test_cpu_grouped_sp_real_collectives_match_full_sequence(tmp_path):
    spawn(_cpu_sp_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)
