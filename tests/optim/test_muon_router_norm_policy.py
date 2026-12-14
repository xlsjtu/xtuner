"""Existing regex policies select router AdamW and decay the stored norm
parameter."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

import xtuner.v1.engine.train_engine as engine_module
from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEGate
from xtuner.v1.module.rms_norm.rms_norm import RMSNorm
from xtuner.v1.module.router import NoAuxRouterConfig
from xtuner.v1.ops.gated_deltanet.fused_rms_norm_gated import FusedRMSNormGated, has_fused_rms_norm_gated


pytestmark = pytest.mark.skipif(not has_fused_rms_norm_gated, reason="FLA gated norm dependency unavailable")


class PolicyModel(nn.Module):
    def __init__(self, tied=False):
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=4)
        self.mlp = nn.Module()
        self.mlp.gate = MoEGate(
            hidden_size=8,
            n_routed_experts=4,
            num_experts_per_tok=2,
            router_config=NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sigmoid",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
        )
        self.mlp.gate_proj = nn.Linear(8, 8, bias=False)
        self.input_layernorm = RMSNorm(8)
        self.post_attention_layernorm = RMSNorm(8, type="zero_centered")
        self.self_attn = nn.Module()
        self.self_attn.norm = FusedRMSNormGated(8)
        self.embed_tokens = nn.Embedding(8, 8)
        self.lm_head = nn.Linear(8, 8, bias=False)
        if tied:
            self.norm_alias = self.post_attention_layernorm.weight
        self.frozen = nn.Parameter(torch.ones(8), requires_grad=False)
        with torch.no_grad():
            for param in self.parameters():
                param.copy_(torch.linspace(0.4, 0.8, param.numel()).reshape_as(param))

    def trainable_parameters(self):
        return [(name, param) for name, param in self.named_parameters() if param.requires_grad]

    def get_muon_metadata(self):
        return {"param_options": {self.post_attention_layernorm.weight: {"weight_decay": 0.17}}}


@pytest.fixture(scope="module")
def cpu_mesh(tmp_path_factory):
    rendezvous = tmp_path_factory.mktemp("router_norm_policy") / "rendezvous"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0])
    finally:
        dist.destroy_process_group()


def build(mesh, overrides=None, concept_muon=False, placement=Replicate(), tied=False):
    model = PolicyModel(tied=tied)
    old_parameters = list(model.parameters())
    replacements = {}
    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            if id(param) not in replacements:
                replacements[id(param)] = nn.Parameter(
                    distribute_tensor(param.detach(), mesh, [placement]),
                    requires_grad=param.requires_grad,
                )
            module.register_parameter(name, replacements[id(param)])
    assert {id(param) for param in old_parameters}.isdisjoint(id(param) for param in model.parameters())
    cfg = MuonConfig(
        concept_muon=concept_muon,
        lr=0.02,
        weight_decay=0.1,
        one_d_weight_decay=0.03,
        embedding_weight_decay=0.04,
        lm_head_weight_decay=0.05,
        param_overrides=overrides or {},
    )
    return model, cfg.build(model)


def groups(optimizer):
    return {id(param): group for group in optimizer.param_groups for param in group["params"]}


def policies(router_adamw=True):
    rules = {
        r"^post_attention_layernorm\.weight$": {"weight_decay": 0.07},
        r"^input_layernorm\.weight$": {"weight_decay": 0.09},
        r"^self_attn\.norm\.weight$": {"weight_decay": 0.08},
    }
    if router_adamw:
        rules[r"(?:^|\.)gate\.weight$"] = {"algorithm": "adamw", "weight_decay": 0.06}
    return rules


@pytest.mark.parametrize("concept_muon", (False, True))
@pytest.mark.parametrize("placement", (Replicate(), Shard(0)))
@pytest.mark.parametrize("router_adamw", (False, True))
def test_explicit_roles_and_decay_after_parameter_replacement(cpu_mesh, concept_muon, placement, router_adamw):
    model, opt = build(cpu_mesh, policies(router_adamw), concept_muon, placement)
    resolved = groups(opt)
    assert set(resolved) == {id(param) for _, param in model.trainable_parameters()}
    assert len(resolved) == sum(len(group["params"]) for group in opt.param_groups)
    expected = (
        (model.mlp.gate.weight, "adamw" if router_adamw else "muon", 0.06 if router_adamw else 0.1),
        (model.mlp.gate_proj.weight, "muon", 0.1),
        (model.post_attention_layernorm.weight, "adamw", 0.07),
        (model.input_layernorm.weight, "adamw", 0.09),
        (model.self_attn.norm.weight, "adamw", 0.08),
        (model.embed_tokens.weight, "adamw", 0.04),
        (model.lm_head.weight, "adamw", 0.05),
    )
    for param, algorithm, decay in expected:
        assert resolved[id(param)]["algorithm"] == algorithm
        assert resolved[id(param)]["weight_decay"] == decay
    if router_adamw:
        assert resolved[id(model.mlp.gate.weight)]["clip_grad"]


def test_legacy_defaults_do_not_move_router_or_reparameterize_gamma(cpu_mesh):
    model, opt = build(cpu_mesh)
    resolved = groups(opt)
    assert MuonConfig().param_overrides == {}
    assert resolved[id(model.mlp.gate.weight)]["algorithm"] == "muon"
    for module in (model.input_layernorm, model.post_attention_layernorm, model.self_attn.norm):
        assert resolved[id(module.weight)]["algorithm"] == "adamw"
        assert resolved[id(module.weight)]["weight_decay"] == 0.03
        torch.testing.assert_close(module.weight.to_local(), torch.linspace(0.4, 0.8, 8))


@pytest.mark.parametrize("concept_muon", (False, True))
@pytest.mark.parametrize("zero_initialized", (False, True))
def test_zero_gradient_decay_acts_on_stored_gamma(cpu_mesh, concept_muon, zero_initialized):
    model, opt = build(cpu_mesh, policies(), concept_muon)
    gamma = model.post_attention_layernorm.weight
    if zero_initialized:
        gamma.data.zero_()
    before = gamma.to_local().detach().clone()
    gamma.grad = torch.zeros_like(gamma)
    opt.step()
    expected = before * (1 - 0.02 * 0.07)
    torch.testing.assert_close(gamma.to_local(), expected, rtol=0, atol=0)
    # Effective gain is 1 + gamma. Decaying it would be a different algorithm.
    assert not torch.allclose(1 + gamma.to_local(), (1 + before) * (1 - 0.02 * 0.07))


@pytest.mark.parametrize("tied", (False, True))
def test_tied_gamma_alias_uses_one_override_and_one_optimizer_slot(cpu_mesh, tied):
    model, opt = build(cpu_mesh, policies(), tied=tied)
    resolved = groups(opt)
    assert resolved[id(model.post_attention_layernorm.weight)]["weight_decay"] == 0.07
    assert len(resolved) == sum(len(group["params"]) for group in opt.param_groups)
    if tied:
        assert model.norm_alias is model.post_attention_layernorm.weight


def test_conflicting_tied_gamma_alias_rules_rejected(cpu_mesh):
    rules = policies() | {r"^norm_alias$": {"weight_decay": 0.02}}
    with pytest.raises(ValueError, match="Conflicting parameter overrides.*weight_decay"):
        build(cpu_mesh, rules, tied=True)


def engine(mesh, overrides):
    result = object.__new__(TrainEngine)
    result.model, result.optimizer = build(mesh, overrides)
    result.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=False)
    result.has_freeze_params = True
    result.optim_cfg = SimpleNamespace(fused_grad_clip=False)
    return result


def test_enabling_router_adamw_rejects_incompatible_dcp_groups(cpu_mesh, tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = engine(cpu_mesh, {})
    source.optimizer.initialize_state_for_checkpoint()
    checkpoint = tmp_path / "checkpoint"
    source.save_dcp(checkpoint)
    restored = engine(cpu_mesh, policies())
    with pytest.raises(ValueError, match="parameter-group (membership|count|algorithm)"):
        restored.load_dcp(checkpoint, load_args=False)
