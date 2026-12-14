"""Native module policies and LongCat scheduling preserve explicit
ownership."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, distribute_tensor

from xtuner.v1.config.optim import AdamWConfig, LRConfig, MuonConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig, LongCatNgramEmbedding
from xtuner.v1.module.longcat_ngram.optim import configure_ngram_optimizer
from xtuner.v1.optim.param_policy import AdamWPolicy, collect_adamw_policies
from xtuner.v1.utils.lr_scheduler import build_lr_scheduler


class PolicyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Parameter(torch.ones(4, 4))
        self.gamma = nn.Parameter(torch.ones(4))

    def get_optimizer_param_options(self):
        return {self.projection: AdamWPolicy("default"), self.gamma: AdamWPolicy("explicit_decay", 0.0)}


class ExpertBank(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.count = count
        self.fused_w1w3 = nn.Parameter(torch.ones(2 * count * 4, 4))
        self.fused_w2 = nn.Parameter(torch.ones(count * 4, 4))

    def get_muon_expert_counts(self):
        return {self.fused_w1w3: 2 * self.count, self.fused_w2: self.count}


class PolicyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=8)
        self.control = PolicyModule()
        self.normal = nn.Linear(4, 4)
        self.banks = nn.ModuleList([ExpertBank(2), ExpertBank(3)])
        self.frozen = nn.Parameter(torch.ones(4), requires_grad=False)

    def trainable_parameters(self):
        return [(name, parameter) for name, parameter in self.named_parameters() if parameter.requires_grad]


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("longcat_policy") / "store"
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0])
    finally:
        dist.destroy_process_group()


def groups(optimizer):
    return {id(parameter): group for group in optimizer.param_groups for parameter in group["params"]}


@pytest.mark.parametrize("kind", ("adamw", "muon", "concept_muon"))
def test_module_policy_and_actual_expert_counts(mesh, kind):
    model = PolicyModel()
    if kind != "adamw":
        for module in model.modules():
            for name, parameter in list(module.named_parameters(recurse=False)):
                module.register_parameter(
                    name,
                    nn.Parameter(
                        distribute_tensor(parameter.detach(), mesh, [Replicate()]),
                        requires_grad=parameter.requires_grad,
                    ),
                )
    config = (
        AdamWConfig(weight_decay=0.2, one_d_weight_decay=0.03)
        if kind == "adamw"
        else MuonConfig(weight_decay=0.2, one_d_weight_decay=0.03, concept_muon=kind == "concept_muon")
    )
    optimizer = config.build(model)
    resolved = groups(optimizer)
    assert set(resolved) == {id(parameter) for _, parameter in model.trainable_parameters()}
    assert sum(len(group["params"]) for group in optimizer.param_groups) == len(resolved)
    assert resolved[id(model.control.projection)]["weight_decay"] == 0.2
    assert resolved[id(model.control.gamma)]["weight_decay"] == 0.0
    assert resolved[id(model.normal.bias)]["weight_decay"] == 0.03
    if kind != "adamw":
        assert resolved[id(model.control.projection)]["algorithm"] == "adamw"
        assert resolved[id(model.normal.weight)]["algorithm"] == "muon"
        for bank in model.banks:
            assert resolved[id(bank.fused_w1w3)]["num_experts"] == 2 * bank.count
            assert resolved[id(bank.fused_w2)]["num_experts"] == bank.count


def test_user_decay_override_retains_module_algorithm(mesh):
    model = PolicyModel()
    for module in model.modules():
        for name, parameter in list(module.named_parameters(recurse=False)):
            module.register_parameter(
                name,
                nn.Parameter(
                    distribute_tensor(parameter.detach(), mesh, [Replicate()]), requires_grad=parameter.requires_grad
                ),
            )
    config = MuonConfig(param_overrides={"control.gamma": {"weight_decay": 0.07}})
    resolved = groups(config.build(model))
    assert resolved[id(model.control.gamma)]["algorithm"] == "adamw"
    assert resolved[id(model.control.gamma)]["weight_decay"] == 0.07
    config = MuonConfig(param_overrides={"control.projection": {"algorithm": "muon"}})
    with pytest.raises(ValueError, match="Conflicting optimizer algorithms"):
        config.build(model)


def test_invalid_and_conflicting_module_policies():
    model = PolicyModel()
    model.get_optimizer_param_options = lambda: {model.control.gamma: AdamWPolicy("explicit_decay", 0.1)}
    with pytest.raises(ValueError, match="Conflicting explicit optimizer policies"):
        collect_adamw_policies(model)
    model.get_optimizer_param_options = lambda: {model.control.gamma: {"algorithm": "adamw"}}
    with pytest.raises(TypeError, match="AdamWPolicy"):
        collect_adamw_policies(model)
    model.get_optimizer_param_options = lambda: {nn.Parameter(torch.ones(1)): AdamWPolicy("default")}
    with pytest.raises(ValueError, match="unregistered"):
        collect_adamw_policies(model)


@pytest.mark.parametrize("state", ("configured", "scheduled", "updated"))
def test_table_group_configuration_rejects_late_mutation(state):
    module = LongCatNgramEmbedding(LongCatNgramConfig(table_parameter_budget=1000), 17, 24, 2)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.001)
    if state == "configured":
        configure_ngram_optimizer(module, optimizer)
    elif state == "scheduled":
        torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1)
    else:
        for parameter in module.parameters():
            parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
    with pytest.raises(ValueError, match="Configure LongCat groups once"):
        configure_ngram_optimizer(module, optimizer)


@pytest.mark.parametrize("style", ("linear", "cosine", "wsd", "wsd_minus_sqrt"))
def test_native_schedule_preserves_table_multiplier_through_resume(style):
    def make():
        parameters = [nn.Parameter(torch.ones(())) for _ in range(3)]
        optimizer = torch.optim.SGD(
            [
                {"params": parameters[:1], "lr": 0.001},
                {"params": parameters[1:2], "lr": 0.005, "lr_multiplier": 5.0},
                {"params": parameters[2:], "lr": 0.0005},
            ],
            lr=0.001,
        )
        config = LRConfig(
            lr_type=style,
            lr_min=0.0001,
            warmup_steps=2,
            decay_steps=10,
            wsd_decay_steps=3 if style.startswith("wsd") else None,
        )
        return optimizer, build_lr_scheduler(optimizer, config, 10)

    optimizer, scheduler = make()
    for step in range(13):
        rates = scheduler.get_last_lr()
        assert rates[1] == pytest.approx(rates[0] * 5)
        if step >= 10:
            assert rates[0] == pytest.approx(0.0001)
            assert rates[2] == pytest.approx(0.00005 if style == "wsd_minus_sqrt" else 0.0001)
        if step == 6:
            restored_optimizer, restored_scheduler = make()
            restored_scheduler.load_state_dict(scheduler.state_dict())
            restored_optimizer.load_state_dict(optimizer.state_dict())
            assert restored_scheduler.get_last_lr() == rates
            optimizer, scheduler = restored_optimizer, restored_scheduler
        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize("mode", ("swap_optimizer", "local_dtensor_step"))
def test_module_policy_preserves_unsupported_optimizer_guard(mesh, mode):
    with pytest.raises(ValueError, match="Module AdamW policies are not supported"):
        AdamWConfig(**{mode: True}).build(PolicyModel())


def test_table_split_preserves_parameter_names():
    module = LongCatNgramEmbedding(LongCatNgramConfig(table_parameter_budget=1000), 17, 24, 2)
    named = list(module.named_parameters())
    optimizer = torch.optim.AdamW([{"params": [p for _, p in named], "param_names": [name for name, _ in named]}])
    configure_ngram_optimizer(module, optimizer)
    expected = {id(parameter): name for name, parameter in named}
    for group in optimizer.param_groups:
        assert group["param_names"] == [expected[id(parameter)] for parameter in group["params"]]
    assert sum(len(group["params"]) for group in optimizer.param_groups) == len(named)


def test_table_split_rejects_misaligned_names_without_mutation():
    module = LongCatNgramEmbedding(LongCatNgramConfig(table_parameter_budget=1000), 17, 24, 2)
    optimizer = torch.optim.AdamW([{"params": list(module.parameters()), "param_names": ["wrong"]}])
    original = list(optimizer.param_groups)
    with pytest.raises(ValueError, match="param_names must align"):
        configure_ngram_optimizer(module, optimizer)
    assert optimizer.param_groups == original


class NgramPolicyModel(nn.Module):
    def __init__(self, multiplier=5.0, clip_mode="separate"):
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=1)
        self.backbone = nn.Linear(24, 24, bias=False)
        self.longcat_ngram = LongCatNgramEmbedding(
            LongCatNgramConfig(
                table_parameter_budget=1000, table_lr_multiplier=multiplier, table_grad_clip_mode=clip_mode
            ),
            17,
            24,
            2,
        )
        self.longcat_ngram.initialize()

    def trainable_parameters(self):
        return list(self.named_parameters())


@pytest.mark.parametrize("kind", ("adamw", "muon"))
def test_native_optimizer_scheduler_resume_preserves_table_policy_and_next_update(mesh, kind):
    def make(multiplier=5.0, clip_mode="separate"):
        model = NgramPolicyModel(multiplier, clip_mode)
        if kind == "muon":
            model.longcat_ngram.table.shard(mesh)
            for module in model.modules():
                if module is model.longcat_ngram.table:
                    continue
                for name, parameter in list(module.named_parameters(recurse=False)):
                    module.register_parameter(
                        name, nn.Parameter(distribute_tensor(parameter.detach(), mesh, [Replicate()]))
                    )
        config_type = MuonConfig if kind == "muon" else AdamWConfig
        optimizer = config_type(lr=0.001, weight_decay=0.1).build(model)
        configure_ngram_optimizer(model, optimizer)
        scheduler = build_lr_scheduler(
            optimizer, LRConfig(lr_type="cosine", lr_min=0.0001, warmup_steps=2, decay_steps=10), 10
        )
        return model, optimizer, scheduler

    def step(model, optimizer, scheduler, iteration):
        for index, parameter in enumerate(model.parameters()):
            parameter.grad = torch.full_like(parameter, 0.01 * (index + iteration + 1))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

    model, optimizer, scheduler = make()
    for iteration in range(4):
        step(model, optimizer, scheduler, iteration)
    saved_model, saved_optimizer, saved_scheduler = (
        deepcopy(model.state_dict()),
        deepcopy(optimizer.state_dict()),
        deepcopy(scheduler.state_dict()),
    )
    restored, restored_optimizer, restored_scheduler = make(7.0, "joint")
    restored.load_state_dict(saved_model)
    # Native Trainer restores optimizer arguments before scheduler state. Saved
    # table policies must replace constructor defaults as one consistent recipe.
    restored_optimizer.load_state_dict(saved_optimizer)
    restored_scheduler.load_state_dict(saved_scheduler)
    table = next(group for group in restored_optimizer.param_groups if group.get("longcat_table"))
    assert table["longcat_clip_mode"] == "separate"
    assert table["lr_multiplier"] == 5.0 and table["weight_decay"] == 0.0
    assert table["clip_grad"] and table["algorithm"] == "adamw"
    assert restored_scheduler.minimums == scheduler.minimums
    assert restored_scheduler.get_last_lr() == scheduler.get_last_lr()
    for iteration in range(4, 13):
        step(model, optimizer, scheduler, iteration)
        step(restored, restored_optimizer, restored_scheduler, iteration)
        for actual, expected in zip(restored.parameters(), model.parameters(), strict=True):
            actual = actual.to_local() if hasattr(actual, "to_local") else actual
            expected = expected.to_local() if hasattr(expected, "to_local") else expected
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert restored_scheduler.get_last_lr() == scheduler.get_last_lr()


def test_scheduler_rejects_changed_table_multiplier_without_optimizer_argument_restore():
    def make(multiplier):
        model = NgramPolicyModel(multiplier)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        configure_ngram_optimizer(model, optimizer)
        scheduler = build_lr_scheduler(
            optimizer, LRConfig(lr_type="cosine", lr_min=0.0001, warmup_steps=2, decay_steps=10), 10
        )
        return scheduler

    with pytest.raises(ValueError, match="changed group LR multipliers"):
        make(7.0).load_state_dict(make(5.0).state_dict())


def test_table_multiplier_uses_backbone_lr_not_adamw_fallback(mesh):
    model = NgramPolicyModel()
    model.longcat_ngram.table.shard(mesh)
    for module in model.modules():
        if module is model.longcat_ngram.table:
            continue
        for name, parameter in list(module.named_parameters(recurse=False)):
            module.register_parameter(name, nn.Parameter(distribute_tensor(parameter.detach(), mesh, [Replicate()])))
    optimizer = MuonConfig(lr=0.001, adamw_params_lr=0.0002).build(model)
    assert groups(optimizer)[id(model.longcat_ngram.table.weight)]["lr"] == 0.0002
    configure_ngram_optimizer(model, optimizer)
    table = next(group for group in optimizer.param_groups if group.get("longcat_table"))
    assert table["lr"] == pytest.approx(0.005)
    assert table["lr_multiplier"] == 5.0
