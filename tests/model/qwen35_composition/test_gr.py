"""GR equations, integration, gradients, initialization and frozen controls."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.utils.checkpoint import checkpoint

from xtuner.v1.model.moe.qwen3_5_gr import Qwen3_5_GRMoEConfig
from xtuner.v1.module.attention import GatedDeltaNetConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer
from xtuner.v1.module.residual.gated_residual import GatedResidualBlock, GRConfig, gr_input_expand
from xtuner.v1.utils import ForwardState
from xtuner.v1.utils.init_weight import default_init_weights

from ._config import build_config


def test_reference_formula_and_gradients():
    torch.manual_seed(17)
    gr = GatedResidualBlock(16, GRConfig())
    x = torch.randn(2, 3, 4, 16, requires_grad=True)
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (gr.norm + 1)
    flat = normalized.flatten(-2) / 4
    gates = torch.sigmoid(gr.up(torch.nn.functional.silu(gr.down(flat)))).view_as(x)
    expected = (gates * normalized).sum(-2) / 4
    read, context = gr.read(x)
    torch.testing.assert_close(read, expected)
    expected_write = x + (2 * gr.write_gate(flat).sigmoid()).unsqueeze(-1) * read.unsqueeze(-2)
    actual = gr.write(x, read, context)
    torch.testing.assert_close(actual, expected_write)
    params = (x, *gr.parameters())
    a = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    b = torch.autograd.grad(expected_write.square().sum(), params)
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-5)


def test_reentrant_outer_recompute_and_state_dict():
    torch.manual_seed(18)
    gr = GatedResidualBlock(16, GRConfig())
    other = copy.deepcopy(gr)
    x = torch.randn(1, 5, 4, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()

    def run(module, states):
        read, context = module.read(states)
        return module.write(states, read.tanh(), context)

    direct = run(gr, x)
    replay = checkpoint(lambda states: run(other, states), y, use_reentrant=True)
    direct.sum().backward()
    replay.sum().backward()
    torch.testing.assert_close(direct, replay)
    torch.testing.assert_close(x.grad, y.grad)
    for a, b in zip(gr.parameters(), other.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
    restored = GatedResidualBlock(16, GRConfig())
    restored.load_state_dict(gr.state_dict(), strict=True)
    torch.testing.assert_close(run(restored, x), direct)


@pytest.mark.parametrize("checkpoint_route", [True, False])
@pytest.mark.parametrize("direct", ["0", "1"])
def test_nested_checkpoint_replay_env_matches_plain_autograd(monkeypatch, direct, checkpoint_route):
    """XTuner's reentrant checkpointing must match plain autograd with and
    without the direct nested-replay fast path."""

    torch.manual_seed(23)

    class CheckpointedGR(nn.Module):
        def __init__(self):
            super().__init__()
            self.gr = GatedResidualBlock(16, GRConfig(checkpoint_route=checkpoint_route))

        def forward(self, states):
            read, context = self.gr.read(states)
            return self.gr.write(states, read.tanh(), context)

    base = CheckpointedGR()
    reference = copy.deepcopy(base)
    x = torch.randn(1, 5, 4, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()

    from xtuner.v1.model.utils import checkpointing as checkpointing_utils

    replay_probes = {"replaying": 0}
    real_replaying = checkpointing_utils._activation_checkpoint_replaying

    def counting_replaying():
        replaying = real_replaying()
        replay_probes["replaying"] += int(replaying)
        return replaying

    monkeypatch.setattr(checkpointing_utils, "_activation_checkpoint_replaying", counting_replaying)
    monkeypatch.setenv("XTUNER_GR_NESTED_REPLAY_DIRECT", direct)
    wrapped = checkpointing_utils.apply_activation_checkpointing(copy.deepcopy(base))
    actual = wrapped(x)
    actual.sum().backward()

    expected = reference(y)
    expected.sum().backward()

    if direct == "1":
        assert replay_probes["replaying"] > 0
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, y.grad)
    for parameter, expected_parameter in zip(wrapped.parameters(), reference.parameters(), strict=True):
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, expected_parameter.grad)


def test_write_checkpoint_does_not_retain_unused_flat(monkeypatch):
    monkeypatch.setenv("XTUNER_GR_NESTED_REPLAY_DIRECT", "0")
    torch.manual_seed(24)
    block = GatedResidualBlock(16, GRConfig(checkpoint_route=False, checkpoint_write=True))
    reference = copy.deepcopy(block)
    reference.checkpoint_route = True
    x = torch.randn(2, 5, 4, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()

    def run(module, states):
        read, context = module.read(states)
        return module.write(states, read.tanh(), context), context

    actual, context = run(block, x)
    expected, _ = run(reference, y)
    assert context.flat is None and context.scales is None
    weights = torch.randn_like(actual)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, y.grad)
    for parameter, expected_parameter in zip(block.parameters(), reference.parameters(), strict=True):
        assert parameter.grad is not None and expected_parameter.grad is not None
        torch.testing.assert_close(parameter.grad, expected_parameter.grad)


def test_real_moe_pre_and_post_hooks_keep_norm_and_combine():
    class Attention(nn.Module):
        def forward(self, hidden_states, **kwargs):
            return {"projected_output": hidden_states * 0.2}

    class Gate(nn.Module):
        def forward(self, hidden_states, *args):
            return {"seen": hidden_states}

    layer = MoEDecoderLayer.__new__(MoEDecoderLayer)
    nn.Module.__init__(layer)
    layer.attn_gr = GatedResidualBlock(16, GRConfig())
    layer.mlp_gr = GatedResidualBlock(16, GRConfig())
    layer.input_layernorm = nn.LayerNorm(16)
    layer.post_attention_layernorm = nn.LayerNorm(16)
    layer.self_attn, layer.gate = Attention(), Gate()
    layer.gate.router = SimpleNamespace()
    layer.layer_idx, layer.n_shared_experts, layer.hidden_factor = 0, 1, 1.0
    states = gr_input_expand(torch.randn(1, 5, 16), 4)
    ctx = SimpleNamespace(rollout_routed_experts=None)
    residual, routed_input, router, _, context = layer._pre_moe_forward(
        states, ctx, (None, None), ForwardState.TRAINING
    )
    read, _ = layer.attn_gr.read(states)
    expected_residual = layer.attn_gr.write(states, layer.input_layernorm(read) * 0.2)
    torch.testing.assert_close(residual, expected_residual)
    expected_read, _ = layer.mlp_gr.read(expected_residual)
    torch.testing.assert_close(routed_input, layer.post_attention_layernorm(expected_read))
    assert router["seen"] is routed_input
    routed, shared = routed_input * 0.3, routed_input * 0.4
    actual = layer._post_moe_forward(routed, residual, shared, context)
    torch.testing.assert_close(actual, layer.mlp_gr.write(residual, routed + shared))
    with pytest.raises(NotImplementedError):
        layer._pre_moe_forward(states, ctx, (None, None), ForwardState.PREFILLING)


def test_model_meta_construction_and_parameter_ownership(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **kw: None)
    cfg = build_config(tmp_path, "r1").model_cfg
    with torch.device("meta"):
        model = cfg.build()
    assert len(model.layers) == 48
    assert all(layer.attn_gr is not None and layer.mlp_gr is not None for layer in model.layers.values())
    assert model.final_gr.write_gate is None
    assert sum(isinstance(m, GatedResidualBlock) for m in model.modules()) == 97
    assert len(list(model.parameters())) == len({id(p) for p in model.parameters()})
    assert "final_gr.norm" in dict(model.named_parameters())


@pytest.mark.parametrize("controller_name", ["attn_gr", "renamed_controller"])
def test_optimizer_gr_groups_and_existing_parameters(tmp_path, monkeypatch, controller_name):
    import xtuner.v1.config.optim as optim_module
    from xtuner.v1.config.optim import MuonConfig

    monkeypatch.setattr(optim_module.dist, "get_rank", lambda: 0)

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(n_routed_experts=1)
            self.linear = nn.Linear(16, 16)
            setattr(self, controller_name, GatedResidualBlock(16, GRConfig()))
            self.final_gr = GatedResidualBlock(16, GRConfig(), use_combine=False)
            # Simulate FSDP's Parameter replacement, discarding custom attributes.
            for module in self.modules():
                for name, param in list(module.named_parameters(recurse=False)):
                    setattr(module, name, nn.Parameter(param.detach().clone()))

        def trainable_parameters(self):
            return list(self.named_parameters())

    model = Toy()
    optimizer = MuonConfig(lr=0.001, weight_decay=0.1).build(model)
    groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    assert groups[id(model.linear.weight)]["algorithm"] == "muon"
    for name, param in model.named_parameters():
        if name.startswith((controller_name + ".", "final_gr.")):
            assert groups[id(param)]["algorithm"] == "adamw"
            assert groups[id(param)]["weight_decay"] == (0.0 if name.endswith(".norm") else 0.1)


@pytest.mark.parametrize("branches", [1, 4, 6])
def test_generic_initialization_honors_gr_owned_weights(monkeypatch, branches):
    module = GatedResidualBlock(32, GRConfig(num_branches=branches, init_std=0.07))
    stds = []
    original = nn.init.normal_

    def record(tensor, mean=0.0, std=1.0, **kwargs):
        stds.append(std)
        return original(tensor, mean=mean, std=std, **kwargs)

    monkeypatch.setattr(nn.init, "normal_", record)
    initialized = default_init_weights(module)
    assert initialized == {"norm", "down.weight", "up.weight", "write_gate.weight"}
    assert stds == [0.07, 0.07, 0.07]
    assert torch.count_nonzero(module.norm) == 0


def test_invalid_gr_geometry_is_rejected():
    for kwargs in ({"num_branches": 0}, {"eps": 0}, {"init_std": 0}):
        with pytest.raises(ValueError):
            GRConfig(**kwargs)


def test_moe_rejects_flat_cache():
    from xtuner.v1.model.moe.qwen3_5_gr import Qwen3_5_GRMoEConfig

    with pytest.raises(ValueError, match="cached normalized inputs"):
        Qwen3_5_GRMoEConfig(gr_config=GRConfig(checkpoint_cache_flat=True))


def test_gr_config_roundtrip_preserves_concrete_modules(tmp_path):
    config = build_config(tmp_path, "r1").model_cfg
    restored = type(config).model_validate_json(config.model_dump_json())
    assert type(restored.linear_attention) is type(config.linear_attention)
    assert type(restored.router) is type(config.router)
    assert type(restored.lm_loss_cfg) is type(config.lm_loss_cfg)
    assert restored.model_dump() == config.model_dump()


@pytest.mark.parametrize("variant", ["default-gr", "r1", "n1", "x1"])
def test_native_attention_parameters_bypass_bf16_fsdp(tmp_path, variant):
    """Native GR/GDN and inherited KDA compositions retain the parent FP32
    contract."""
    config = (
        Qwen3_5_GRMoEConfig(num_hidden_layers=4, max_window_layers=4, compile_cfg=False)
        if variant == "default-gr"
        else build_config(tmp_path, variant).model_cfg
    )
    with torch.device("meta"), patch("torch.cuda.Stream", return_value=None):
        model = config.build()
    fp32_suffixes = ("A_log", "dt_bias")
    if isinstance(config.linear_attention, GatedDeltaNetConfig):
        fp32_suffixes += ("norm.weight",)
    # KDA's o_norm retains the parent's BF16 policy; only GDN's norm is excluded.
    expected = {
        f"layers.{index}.self_attn.{suffix}"
        for index, layer_type in enumerate(config.layers_type)
        if layer_type == "linear_attention"
        for suffix in fp32_suffixes
    }
    assert expected
    assert expected <= dict(model.named_parameters()).keys()
    for name in expected:
        spec = model.load_spec_mapping[name]
        assert spec.global_hf_keys == [name]
        assert model._get_save_dtype(spec.global_hf_keys[0], torch.bfloat16) == torch.float32

    mesh = Mock(ndim=1)
    model._world_mesh = mesh
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    with (
        patch("xtuner.v1.model.base.fully_shard") as shard,
        patch("xtuner.v1.model.base.distribute_tensor", side_effect=lambda tensor, *_: tensor),
    ):
        # MoE wraps each decoder before its root; match that name-resolution path.
        model._fully_shard(mesh, policy, True, None, module=model.layers["0"])
        layer_ignored = shard.call_args.kwargs["ignored_params"]
        assert layer_ignored is not None
        assert {name for name, param in model.named_parameters() if param in layer_ignored} == {
            name for name in expected if name.startswith("layers.0.")
        }
        model._fully_shard(mesh, policy, True, None)
    ignored = shard.call_args.kwargs["ignored_params"]
    assert ignored is not None
    assert model._fsdp_ignored_param_names == expected
    assert {name for name, param in model.named_parameters() if param in ignored} == expected
    for name, param in model.named_parameters():
        if name in expected:
            assert param.dtype == torch.float32
        else:
            # A decay precision fix must not disable BF16 for projection/expert weights.
            keys = model.load_spec_mapping[name].global_hf_keys
            assert all(model._get_save_dtype(key, torch.bfloat16) == torch.bfloat16 for key in keys)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused GR runs on CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("read_only,checkpoint_route", [(True, True), (False, True), (False, False)])
def test_fused_read_values_and_all_gradients(dtype, read_only, checkpoint_route):
    torch.manual_seed(31)
    block = GatedResidualBlock(
        64,
        GRConfig(fused_read=True, checkpoint_cache_scales=True, checkpoint_route=checkpoint_route),
        use_combine=not read_only,
    ).to(device="cuda", dtype=dtype)
    reference = copy.deepcopy(block)
    reference.fused_read = False
    x = torch.randn(2, 19, 4, 64, device="cuda", dtype=dtype, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    grad = torch.randn_like(x if not read_only else x[:, :, 0])

    def run(module, branches):
        value, route = module.read(branches)
        if not read_only:
            value = module.write(branches, value.tanh(), route)
        return (value, *torch.autograd.grad(value, (branches, *module.parameters()), grad))

    for result, wanted in zip(run(block, x), run(reference, ref_x), strict=True):
        if dtype == torch.float32:
            torch.testing.assert_close(result, wanted, atol=2e-5, rtol=2e-5)
        else:
            # Tensor-core results are BF16. Compare the entire tensor, including every gate parameter.
            assert (result.float() - wanted.float()).norm() <= 0.015 * wanted.float().norm() + 1e-6
