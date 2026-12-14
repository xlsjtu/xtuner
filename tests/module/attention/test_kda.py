"""CPU checks of the real FLA call boundary without launching GPU kernels."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from xtuner.v1.module.attention import kda


pytestmark = pytest.mark.skipif(not kda.has_fla_kda, reason="FLA KDA dependencies unavailable")


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"num_heads": 4}, (4, 4)),
        ({"num_key_heads": 2, "num_value_heads": 4}, (2, 4)),
        ({"num_heads": 4, "num_key_heads": 2}, (2, 4)),
    ],
)
def test_head_count_config_and_round_trip(kwargs, expected):
    config = kda.KDAConfig(head_dim=128, **kwargs)
    assert (config.num_key_heads, config.num_value_heads) == expected
    assert config.num_heads == expected[1]
    assert kda.KDAConfig.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"num_heads": 0},
        {"num_value_heads": 4, "num_key_heads": 0},
        {"num_value_heads": 4, "num_key_heads": 3},
        {"num_heads": 2, "num_value_heads": 4},
    ],
)
def test_invalid_head_counts_are_rejected(kwargs):
    with pytest.raises(ValueError):
        kda.KDAConfig(head_dim=128, **kwargs)


def test_sp_rejects_nondivisible_key_heads():
    attention = kda.KDAConfig(num_key_heads=3, num_value_heads=6, head_dim=4).build(hidden_size=8)
    context = SimpleNamespace(sequence_parallel_mesh=SimpleNamespace(size=lambda: 2), sp_rank=0)
    with pytest.raises(AssertionError, match="num_key_heads"):
        attention.forward_for_sp(torch.randn(1, 4, 8), context)


def _expanded_head_reference(grouped):
    reference = (
        kda.KDAConfig(
            num_heads=grouped.num_value_heads,
            head_dim=grouped.head_dim,
            use_full_rank_gate=grouped.use_full_rank_gate,
        )
        .build(hidden_size=grouped.hidden_size)
        .to(grouped.q_proj.weight)
    )
    state = grouped.state_dict()
    for name in list(state):
        if name.startswith(("q_proj.", "k_proj.", "q_conv1d.", "k_conv1d.")):
            tensor = state[name]
            state[name] = (
                tensor.reshape(grouped.num_key_heads, grouped.head_dim, *tensor.shape[1:])
                .repeat_interleave(grouped.num_value_heads // grouped.num_key_heads, dim=0)
                .reshape(-1, *tensor.shape[1:])
            )
    reference.load_state_dict(state)
    return reference


@pytest.mark.parametrize("sp", [False, True])
def test_grouped_projections_and_gradients_match_expanded_heads(monkeypatch, sp):
    torch.manual_seed(9)
    grouped = kda.KDAConfig(num_key_heads=2, num_value_heads=4, head_dim=4).build(hidden_size=8)
    reference = _expanded_head_reference(grouped)
    monkeypatch.setattr(kda.KDAShortConvolution, "forward", lambda self, x, **kwargs: (x, None))
    monkeypatch.setattr(kda, "ulysses_all_to_all", lambda x, **kwargs: x)
    for attention in (grouped, reference):
        monkeypatch.setattr(attention.o_norm, "forward", lambda x, g: x * g.sigmoid())

    def core(**kwargs):
        q, k, v, g = (kwargs[key] for key in ("q", "k", "v", "g"))
        assert q.shape == k.shape == v.shape == g.shape == (1, 4, 4, 4)
        assert kwargs["beta"].shape == (1, 4, 4)
        return (q * k + v) * g.sigmoid() * kwargs["beta"].unsqueeze(-1), None

    monkeypatch.setattr(kda, "chunk_kda", core)
    ctx = SimpleNamespace(
        cu_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
        sequence_parallel_mesh=SimpleNamespace(size=lambda: 1) if sp else None,
        sp_rank=0,
    )
    x = torch.randn(1, 4, 8, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    method = "forward_for_sp" if sp else "forward"
    actual = getattr(grouped, method)(x, ctx)["projected_output"]
    expected = getattr(reference, method)(y, ctx)["projected_output"]
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad)
    for name, parameter in grouped.named_parameters():
        wanted = dict(reference.named_parameters())[name].grad
        if wanted is None:
            assert parameter.grad is None
            continue
        if name.startswith(("q_proj.", "k_proj.")):
            wanted = wanted.reshape(2, 2, 4, *wanted.shape[1:]).sum(dim=1).reshape_as(parameter)
        torch.testing.assert_close(parameter.grad, wanted)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("full_rank_gate", [True, False])
def test_grouped_cuda_matches_expanded_weights_and_gradients(full_rank_gate):
    from xtuner.v1.data_proto import SequenceContext

    torch.manual_seed(9)
    grouped = (
        kda.KDAConfig(num_key_heads=12, num_value_heads=24, head_dim=128, use_full_rank_gate=full_rank_gate)
        .build(hidden_size=128)
        .cuda()
        .bfloat16()
    )
    grouped.init_extra_weights()
    reference = _expanded_head_reference(grouped)
    ctx = SequenceContext.from_input_ids(
        (torch.ones(1, 80, dtype=torch.long, device="cuda"), torch.ones(1, 48, dtype=torch.long, device="cuda")),
        device="cuda",
    )
    x = torch.randn(1, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    actual = grouped(x, ctx)["projected_output"]
    expected = reference(y, ctx)["projected_output"]
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    upstream = torch.randn_like(actual) * 0.01
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, y.grad, rtol=0.08, atol=0.02)
    for name, parameter in grouped.named_parameters():
        wanted = dict(reference.named_parameters())[name].grad
        assert wanted is not None and parameter.grad is not None, name
        if name.startswith(("q_proj.", "k_proj.", "q_conv1d.", "k_conv1d.")):
            wanted = wanted.reshape(12, 2, 128, *wanted.shape[1:]).sum(dim=1).reshape_as(parameter)
        torch.testing.assert_close(parameter.grad, wanted, rtol=0.08, atol=0.02, msg=name)


@pytest.mark.parametrize("sp", [False, True])
@pytest.mark.parametrize("key_heads", [1, 2])
def test_sigmoid_beta_reaches_fla_with_gradients(monkeypatch, sp, key_heads):
    from fla.ops.kda.chunk import ChunkKDAFunction

    torch.manual_seed(0)
    attention = kda.KDAConfig(num_heads=2, num_key_heads=key_heads, head_dim=4).build(hidden_size=8)
    with torch.no_grad():
        attention.b_proj.weight.zero_()
        attention.b_proj.weight[:, 0] = torch.tensor([-2.0, 2.0])

    # Convolution and gated norm kernels need CUDA. Keep the projections and
    # actual FLA Python entrypoint, intercepting only the GPU computations.
    monkeypatch.setattr(kda.KDAShortConvolution, "forward", lambda self, x, **kwargs: (x, None))
    monkeypatch.setattr(attention.o_norm, "forward", lambda x, g: x * g.sigmoid())
    monkeypatch.setattr(kda, "ulysses_all_to_all", lambda x, **kwargs: x)
    real_chunk_kda = kda.chunk_kda

    def checked_chunk_kda(**kwargs):
        assert "use_beta_sigmoid_in_kernel" not in kwargs
        assert kwargs["state_v_first"] is True
        return real_chunk_kda(**kwargs)

    monkeypatch.setattr(kda, "chunk_kda", checked_chunk_kda)
    seen = {}

    def kernel_boundary(*args):
        seen["beta"] = args[4]
        seen["cu_seqlens"] = args[12]
        return args[2] * args[4].unsqueeze(-1), None

    monkeypatch.setattr(ChunkKDAFunction, "apply", kernel_boundary)
    hidden_states = torch.ones(1, 4, 8, requires_grad=True)
    boundaries = torch.tensor([0, 2, 4], dtype=torch.int32)
    context = SimpleNamespace(
        cu_seq_lens_q=boundaries,
        sequence_parallel_mesh=SimpleNamespace(size=lambda: 1) if sp else None,
        sp_rank=0,
    )
    # A size-one mesh exercises every SP call site without collectives.
    forward = attention.forward_for_sp if sp else attention.forward
    output = forward(hidden_states, context)["projected_output"]
    expected = torch.tensor([-2.0, 2.0]).sigmoid().view(1, 1, 2).expand(1, 4, 2)
    torch.testing.assert_close(seen["beta"], expected, rtol=0, atol=0)
    assert seen["cu_seqlens"] is boundaries
    output.square().sum().backward()
    assert torch.isfinite(hidden_states.grad).all()
    assert torch.isfinite(attention.b_proj.weight.grad).all()
    assert attention.b_proj.weight.grad.count_nonzero() > 0


@pytest.mark.parametrize("full_rank", [True, False])
def test_legacy_equal_head_checkpoint_loads_strictly(full_rank):
    legacy = kda.KDAConfig.model_validate(
        dict(num_heads=4, head_dim=4, conv_kernel_size=4, use_full_rank_gate=full_rank)
    )
    module = legacy.build(hidden_size=8)
    module.init_extra_weights()
    shapes = {name: tuple(tensor.shape) for name, tensor in module.state_dict().items()}
    expected = {
        "A_log": (4,),
        "dt_bias": (16,),
        "q_proj.weight": (16, 8),
        "k_proj.weight": (16, 8),
        "v_proj.weight": (16, 8),
        "q_conv1d.weight": (16, 1, 4),
        "k_conv1d.weight": (16, 1, 4),
        "v_conv1d.weight": (16, 1, 4),
        "f_a_proj.weight": (4, 8),
        "f_b_proj.weight": (16, 4),
        "b_proj.weight": (4, 8),
        "o_norm.weight": (4,),
        "o_proj.weight": (8, 16),
    }
    expected.update(
        {"g_proj.weight": (16, 8)}
        if full_rank
        else {
            "g_a_proj.weight": (4, 8),
            "g_b_proj.weight": (16, 4),
        }
    )
    assert shapes == expected
    explicit = kda.KDAConfig(num_key_heads=4, num_value_heads=4, head_dim=4, use_full_rank_gate=full_rank)
    restored = explicit.build(hidden_size=8)
    restored.load_state_dict(module.state_dict(), strict=True)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, module.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("sp", [False, True])
def test_save_on_checkpoint_replay(monkeypatch, enabled, sp):
    config = kda.KDAConfig(num_heads=2, head_dim=4)
    assert config.save_on_checkpoint_replay is False
    config.save_on_checkpoint_replay = enabled
    attention = config.build(hidden_size=8)
    monkeypatch.setattr(kda.KDAShortConvolution, "forward", lambda self, x, **kwargs: (x, None))
    monkeypatch.setattr(attention.o_norm, "forward", lambda x, g: x * g.sigmoid())
    monkeypatch.setattr(kda, "ulysses_all_to_all", lambda x, **kwargs: x)
    routes = []

    def core(**kwargs):
        routes.append(kwargs.get("disable_recompute"))
        return kwargs["v"], None

    monkeypatch.setattr(kda, "chunk_kda", core)
    ctx = SimpleNamespace(
        cu_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
        sequence_parallel_mesh=SimpleNamespace(size=lambda: 1) if sp else None,
        sp_rank=0,
    )
    forward = attention.forward_for_sp if sp else attention.forward

    def run(x):
        return forward(x, ctx)["projected_output"]

    x = torch.randn(1, 4, 8, requires_grad=True)
    ordinary = run(x)
    replayed = checkpoint(run, x, use_reentrant=True)
    (ordinary + replayed).sum().backward()
    assert routes == [None, None, True if enabled else None]
