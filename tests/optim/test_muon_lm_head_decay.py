# Copyright (c) OpenMMLab. All rights reserved.
"""LM-head category defaults, explicit overrides and real DCP restores."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Shard, distribute_tensor

import xtuner.v1.engine.train_engine as engine_module
from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.engine.train_engine import TrainEngine


class HeadModel(nn.Module):
    def __init__(self, tied=False, head_first=False, metadata_decay=None):
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=1)
        embedding, head = nn.Embedding(8, 4), nn.Linear(4, 8, bias=True)
        if tied:
            head.weight = embedding.weight
        modules = [("embed_tokens", embedding), ("lm_head", head)]
        for name, module in reversed(modules) if head_first else modules:
            self.add_module(name, module)
        self.proj = nn.Linear(4, 4, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(4))
        self.frozen = nn.Parameter(torch.ones(4), requires_grad=False)
        self.metadata_decay = metadata_decay
        with torch.no_grad():
            for index, param in enumerate(self.parameters()):
                param.copy_(torch.linspace(0.1, 0.9, param.numel()).reshape_as(param) + index * 0.01)

    def trainable_parameters(self):
        return [(name, param) for name, param in self.named_parameters() if param.requires_grad]

    def get_muon_metadata(self):
        options = {}
        if self.metadata_decay is not None:
            options[self.lm_head.weight] = {"algorithm": "adamw", "weight_decay": self.metadata_decay}
        return {"param_options": options, "split_sizes": {self.proj.weight: (2, 2)}}


@pytest.fixture(scope="module")
def cpu_mesh(tmp_path_factory):
    rendezvous = tmp_path_factory.mktemp("lm_head_decay") / "rendezvous"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0])
    finally:
        dist.destroy_process_group()


def build(mesh, head_decay, concept_muon=False, param_overrides=None, **model_args):
    model = HeadModel(**model_args)
    replacements = {}
    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            if id(param) not in replacements:
                replacements[id(param)] = nn.Parameter(
                    distribute_tensor(param.detach(), mesh, [Shard(0)]), requires_grad=param.requires_grad
                )
            module.register_parameter(name, replacements[id(param)])
    if param_overrides is None:
        param_overrides = {}
    cfg = MuonConfig(
        lr=0.02,
        weight_decay=0.1,
        embedding_weight_decay=0.02,
        one_d_weight_decay=0.03,
        param_overrides=param_overrides,
        lm_head_weight_decay=head_decay,
        concept_muon=concept_muon,
    )
    return model, cfg.build(model)


def group_map(optimizer):
    return {id(param): group for group in optimizer.param_groups for param in group["params"]}


@pytest.mark.parametrize("head_decay", [None, 0.0, 0.07])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("head_first", [False, True])
@pytest.mark.parametrize("concept_muon", [False, True])
def test_lm_head_decay_and_updates(cpu_mesh, head_decay, tied, head_first, concept_muon):
    model, optimizer = build(cpu_mesh, head_decay, concept_muon, tied=tied, head_first=head_first)
    groups = group_map(optimizer)
    assert len(groups) == sum(len(group["params"]) for group in optimizer.param_groups)
    assert set(groups) == {id(param) for _, param in model.trainable_parameters()}
    assert (model.embed_tokens.weight is model.lm_head.weight) == tied
    assert groups[id(model.proj.weight)]["algorithm"] == "muon"
    assert groups[id(model.proj.weight)]["weight_decay"] == 0.1
    assert groups[id(model.norm_weight)]["weight_decay"] == 0.03
    if concept_muon:
        assert optimizer._muon_split_sizes[model.proj.weight] == (2, 2)
    # None retains the historical first-name grouping for tied Parameters.
    expected_head = head_decay if head_decay is not None else (0.02 if tied and not head_first else 0.1)
    expected_bias = head_decay if head_decay is not None else 0.03
    expected_embed = expected_head if tied else 0.02
    expected = {
        id(model.lm_head.weight): expected_head,
        id(model.embed_tokens.weight): expected_embed,
        id(model.lm_head.bias): expected_bias,
        id(model.norm_weight): 0.03,
    }
    refs, ref_groups = {}, []
    for name, param in model.trainable_parameters():
        if id(param) not in expected:
            continue
        group = groups[id(param)]
        assert group["algorithm"] == "adamw" and group["clip_grad"] and group["adamw_foreach"]
        assert group["weight_decay"] == expected[id(param)]
        reference = nn.Parameter(param.detach().to_local().clone())
        refs[param] = reference
        ref_groups.append({"params": [reference], "weight_decay": expected[id(param)]})
    reference_optimizer = torch.optim.AdamW(ref_groups, lr=0.02, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    for step in range(2):
        for index, (param, reference) in enumerate(refs.items()):
            param.grad = torch.full_like(param, 0.125 + index * 0.025 + step * 0.05)
            reference.grad = param.grad.to_local().clone()
        optimizer.step()
        reference_optimizer.step()
        for param, reference in refs.items():
            torch.testing.assert_close(param.to_local(), reference, rtol=2e-6, atol=1e-7)
            for key, ref_key in (("momentum", "exp_avg"), ("variance", "exp_avg_sq")):
                torch.testing.assert_close(
                    optimizer.state[param][key].to_local(),
                    reference_optimizer.state[reference][ref_key],
                    rtol=2e-6,
                    atol=1e-7,
                )
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("head_decay", [None, 0.0])
@pytest.mark.parametrize("concept_muon", [False, True])
def test_model_metadata_precedes_head_category_default(cpu_mesh, tied, head_decay, concept_muon):
    model, optimizer = build(cpu_mesh, head_decay, concept_muon, tied=tied, metadata_decay=0.19)
    expected = 0.19 if concept_muon else (head_decay if head_decay is not None else (0.02 if tied else 0.1))
    assert group_map(optimizer)[id(model.lm_head.weight)]["weight_decay"] == expected


@pytest.mark.parametrize("head_decay", [None, 0.0, 0.07])
def test_lm_head_decay_config_roundtrip(head_decay):
    assert MuonConfig().param_overrides == {}
    overrides = {} if head_decay is None else {r"(?:^|\.)lm_head\.": {"weight_decay": head_decay}}
    cfg = MuonConfig(lm_head_weight_decay=head_decay, param_overrides=overrides)
    assert MuonConfig.model_validate_json(cfg.model_dump_json()).model_dump() == cfg.model_dump()


def make_engine(mesh, head_decay, concept_muon, tied):
    engine = object.__new__(TrainEngine)
    engine.model, engine.optimizer = build(mesh, head_decay, concept_muon, tied=tied)
    engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=False)
    engine.has_freeze_params = True
    engine.optim_cfg = SimpleNamespace(fused_grad_clip=False)
    return engine


def update(engine):
    for _, param in engine.model.trainable_parameters():
        param.grad = torch.full_like(param, 0.125)
    engine.optimizer.step()
    engine.optimizer.zero_grad(set_to_none=True)


def assert_same_run(actual, expected):
    for actual_param, expected_param in zip(actual.model.parameters(), expected.model.parameters()):
        torch.testing.assert_close(actual_param.to_local(), expected_param.to_local(), rtol=0, atol=0)
        actual_state, expected_state = actual.optimizer.state[actual_param], expected.optimizer.state[expected_param]
        assert actual_state.keys() == expected_state.keys()
        for key, value in actual_state.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value.to_local(), expected_state[key].to_local(), rtol=0, atol=0)
            else:
                assert value == expected_state[key]
    assert [g["step"] for g in actual.optimizer.param_groups] == [g["step"] for g in expected.optimizer.param_groups]


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("concept_muon", [False, True])
@pytest.mark.parametrize("load_args", [False, True])
def test_lm_head_decay_dcp_resume(cpu_mesh, tmp_path, monkeypatch, tied, concept_muon, load_args):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, 0.0, concept_muon, tied)
    restored = make_engine(cpu_mesh, 0.07, concept_muon, tied)
    for _ in range(2):
        update(source)
    checkpoint = tmp_path / "checkpoint"
    source.save_dcp(checkpoint)
    restored.load_dcp(checkpoint, load_args=load_args)
    expected_decay = 0.0 if load_args else 0.07
    assert group_map(restored.optimizer)[id(restored.model.lm_head.weight)]["weight_decay"] == expected_decay
    if not load_args:
        for param in source.model.lm_head.parameters():
            group_map(source.optimizer)[id(param)]["weight_decay"] = 0.07
    assert_same_run(restored, source)
    update(source)
    update(restored)
    assert_same_run(restored, source)
    assert (restored.model.lm_head.weight is restored.model.embed_tokens.weight) == tied


@pytest.mark.parametrize("tied", [False, True])
def test_enabling_head_override_rejects_changed_dcp_groups(cpu_mesh, tmp_path, monkeypatch, tied):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, None, False, tied)
    update(source)
    checkpoint = tmp_path / "checkpoint"
    source.save_dcp(checkpoint)
    restored = make_engine(cpu_mesh, 0.0, False, tied)
    with pytest.raises(ValueError, match="parameter-group (membership|count)"):
        restored.load_dcp(checkpoint, load_args=False)


@pytest.mark.parametrize("head_first", [False, True])
def test_conflicting_tied_alias_decay_is_rejected(cpu_mesh, head_first):
    overrides = {
        r"^embed_tokens\.": {"weight_decay": 0.02},
        r"^lm_head\.": {"weight_decay": 0.0},
    }
    with pytest.raises(ValueError, match="Conflicting parameter overrides.*weight_decay"):
        build(cpu_mesh, 0.0, tied=True, head_first=head_first, param_overrides=overrides)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("concept_muon", [False, True])
def test_explicit_decay_precedes_model_and_head_defaults(cpu_mesh, tied, concept_muon):
    model, optimizer = build(
        cpu_mesh,
        0.0,
        concept_muon,
        tied=tied,
        metadata_decay=0.19,
        param_overrides={r"^lm_head\.": {"weight_decay": 0.07}},
    )
    group = group_map(optimizer)[id(model.lm_head.weight)]
    assert (group["algorithm"], group["weight_decay"]) == ("adamw", 0.07)


def test_head_decay_does_not_override_explicit_muon_algorithm(cpu_mesh):
    model, optimizer = build(cpu_mesh, 0.0, param_overrides={r"^lm_head\.weight$": {"algorithm": "muon"}})
    group = group_map(optimizer)[id(model.lm_head.weight)]
    assert (group["algorithm"], group["weight_decay"]) == ("muon", 0.1)
