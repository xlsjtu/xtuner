# Copyright (c) OpenMMLab. All rights reserved.
"""CPU regressions for existing KDA optimizer grouping and AdamW updates."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.module.attention import kda


pytestmark = pytest.mark.skipif(not kda.has_fla_kda, reason="FLA KDA dependencies unavailable")


class GroupingModel(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=2)
        self.self_attn = kda.KDAConfig(num_heads=2, head_dim=4, conv_kernel_size=kernel_size).build(hidden_size=8)
        for conv in (self.self_attn.q_conv1d, self.self_attn.k_conv1d, self.self_attn.v_conv1d):
            with torch.no_grad():
                conv.weight.copy_(torch.linspace(0.1, 0.9, conv.weight.numel()).reshape_as(conv.weight))
        self.conv1d = nn.Linear(4, 8, bias=False)
        self.notq_conv1d = nn.Linear(4, 8, bias=False)
        self.depthwise = nn.Conv1d(8, 8, 4, groups=8, bias=False)
        self.fused_w1w3 = nn.Parameter(torch.ones(16, 4))
        self.embed_tokens = nn.Embedding(10, 4)
        self.lm_head = nn.Linear(4, 10, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.bias = nn.Parameter(torch.zeros(4))
        self.frozen = nn.Parameter(torch.ones(4, 4), requires_grad=False)

    def trainable_parameters(self):
        return [(name, param) for name, param in self.named_parameters() if param.requires_grad]

    def get_muon_metadata(self):
        return {
            "param_options": {self.self_attn.v_conv1d.weight: {"algorithm": "adamw", "weight_decay": 0.23}},
            "split_sizes": {self.self_attn.q_proj.weight: (4, 4)},
        }


@pytest.fixture(scope="module")
def cpu_mesh(tmp_path_factory):
    rendezvous = tmp_path_factory.mktemp("muon_config") / "rendezvous"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0])
    finally:
        dist.destroy_process_group()


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def replace_with_dtensors(model, mesh, placement):
    # Replace Parameter objects, preserving names and ties. This checks grouping
    # after replacement, not execution of GPU FSDP itself.
    replacements = {}
    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            if id(param) not in replacements:
                replacements[id(param)] = nn.Parameter(
                    distribute_tensor(param.detach(), mesh, [placement]), requires_grad=param.requires_grad
                )
            module.register_parameter(name, replacements[id(param)])


@pytest.mark.parametrize("kernel_size", [1, 4])
@pytest.mark.parametrize("adamw_foreach", [False, True])
@pytest.mark.parametrize("concept_muon", [False, True])
@pytest.mark.parametrize("placement", [Replicate(), Shard(0)])
def test_kda_convolution_roles_and_adamw_updates(cpu_mesh, kernel_size, adamw_foreach, concept_muon, placement):
    model = GroupingModel(kernel_size)
    replace_with_dtensors(model, cpu_mesh, placement)
    cfg = MuonConfig(
        concept_muon=concept_muon,
        adamw_foreach=adamw_foreach,
        lr=0.02,
        weight_decay=0.17,
        one_d_weight_decay=0.03,
        embedding_weight_decay=0.04,
        betas=(0.7, 0.85),
        eps=1e-5,
    )
    optimizer = cfg.build(model)
    groups = {id(param): group for group in optimizer.param_groups for param in group["params"]}
    assert len(groups) == sum(len(group["params"]) for group in optimizer.param_groups)
    assert set(groups) == {id(param) for _, param in model.trainable_parameters()}
    assert model.lm_head.weight is model.embed_tokens.weight
    for param in (model.self_attn.q_proj.weight, model.conv1d.weight, model.notq_conv1d.weight):
        assert groups[id(param)]["algorithm"] == "muon"
        assert groups[id(param)]["weight_decay"] == cfg.weight_decay
        assert groups[id(param)]["clip_grad"] == (cfg.clip_grad_mode == "all")
    assert groups[id(model.fused_w1w3)]["num_experts"] == 4
    assert groups[id(model.depthwise.weight)]["algorithm"] == "adamw"
    assert groups[id(model.embed_tokens.weight)]["weight_decay"] == cfg.embedding_weight_decay
    assert groups[id(model.bias)]["weight_decay"] == cfg.one_d_weight_decay
    if concept_muon:
        assert optimizer._muon_split_sizes[model.self_attn.q_proj.weight] == (4, 4)

    optimizer.initialize_state_for_checkpoint()
    conv_params = [getattr(model.self_attn, name).weight for name in ("q_conv1d", "k_conv1d", "v_conv1d")]
    reference_params, reference_groups = [], []
    for index, param in enumerate(conv_params):
        group = groups[id(param)]
        assert param.shape == (8, 1, kernel_size)
        conv = getattr(model.self_attn, ("q_conv1d", "k_conv1d", "v_conv1d")[index])
        weight_view, _ = conv.materialize_weight_bias()
        assert weight_view.shape == (8, kernel_size)
        torch.testing.assert_close(weight_view, local(param).squeeze(1), rtol=0, atol=0)
        assert conv.weight is param  # Materializing the 2D forward view does not replace the Parameter.
        assert group["algorithm"] == "adamw"
        assert group["adamw_foreach"] == adamw_foreach
        expected_decay = cfg.one_d_weight_decay if param.numel() in param.shape else cfg.weight_decay
        if concept_muon and index == 2:
            expected_decay = 0.23
        assert group["weight_decay"] == expected_decay
        assert group["lr"] == cfg.lr
        assert (group["beta1"], group["beta2"]) == cfg.betas
        assert group["epsilon"] == cfg.eps and group["clip_grad"]
        assert set(optimizer.state[param]) == {"momentum", "variance"}
        reference = nn.Parameter(local(param).detach().clone())
        reference_params.append(reference)
        reference_groups.append({"params": [reference], "weight_decay": expected_decay})
    reference_optimizer = torch.optim.AdamW(reference_groups, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, foreach=False)
    for step in range(2):
        for index, (param, reference) in enumerate(zip(conv_params, reference_params)):
            param.grad = torch.full_like(param, 0.2 + step * 0.1 + index * 0.05)
            reference.grad = local(param.grad).clone()
        optimizer.step()
        reference_optimizer.step()
        for param, reference in zip(conv_params, reference_params):
            torch.testing.assert_close(local(param), reference, rtol=2e-6, atol=1e-7)
            for key, ref_key in (("momentum", "exp_avg"), ("variance", "exp_avg_sq")):
                torch.testing.assert_close(
                    local(optimizer.state[param][key]),
                    reference_optimizer.state[reference][ref_key],
                    rtol=2e-6,
                    atol=1e-7,
                )
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
