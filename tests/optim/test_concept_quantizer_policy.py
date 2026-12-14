"""Explicit codebook roles reuse master overrides after Parameter
replacement."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.module.concept_quantizer import ConceptQuantizer


class QuantizerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=1)
        self.concept_quantizer = ConceptQuantizer(8, num_codebooks=2, codebook_size=8)
        self.codebook_projection = nn.Linear(8, 8, bias=False)

    def trainable_parameters(self):
        return [(name, p) for name, p in self.named_parameters() if p.requires_grad]

    def get_muon_metadata(self):
        return {
            "param_options": {p: {"algorithm": "adamw", "weight_decay": 0.23} for p in self.concept_quantizer.codebook}
        }


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    rendezvous = tmp_path_factory.mktemp("quantizer_policy") / "rendezvous"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("concept_muon", [False, True])
@pytest.mark.parametrize("placement", [Replicate(), Shard(0)])
def test_explicit_codebook_policy_survives_parameter_replacement(mesh, concept_muon, placement):
    model = QuantizerModel()
    original_ids = {id(p) for p in model.parameters()}
    for module in model.modules():
        for name, p in list(module.named_parameters(recurse=False)):
            module.register_parameter(name, nn.Parameter(distribute_tensor(p.detach(), mesh, [placement])))
    assert all(id(p) not in original_ids for p in model.parameters())
    config = MuonConfig(
        concept_muon=concept_muon,
        lr=0.02,
        betas=(0.7, 0.85),
        eps=1e-5,
        weight_decay=0.17,
        embedding_weight_decay=0.0,
        param_overrides={r"(?:^|\.)concept_quantizer\.codebook\.\d+$": {"algorithm": "adamw", "weight_decay": 0.07}},
    )
    assert MuonConfig.model_validate_json(config.model_dump_json()) == config
    optimizer = config.build(model)
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    assert sum(len(g["params"]) for g in optimizer.param_groups) == len(groups) == len(list(model.parameters()))
    assert groups[id(model.codebook_projection.weight)]["algorithm"] == "muon"
    params = list(model.concept_quantizer.codebook)
    references = [nn.Parameter(p.to_local().detach().clone()) for p in params]
    reference_optimizer = torch.optim.AdamW(
        references, lr=config.lr, betas=config.betas, eps=config.eps, weight_decay=0.07, foreach=False
    )
    for p in params:
        assert groups[id(p)]["algorithm"] == "adamw"
        assert groups[id(p)]["weight_decay"] == 0.07
    for step in range(2):
        for p, reference in zip(params, references):
            p.grad = torch.full_like(p, 0.2 + step * 0.1)
            reference.grad = p.grad.to_local().clone()
        optimizer.step()
        reference_optimizer.step()
        for p, reference in zip(params, references):
            torch.testing.assert_close(p.to_local(), reference, rtol=2e-6, atol=1e-7)
            torch.testing.assert_close(
                optimizer.state[p]["momentum"].to_local(),
                reference_optimizer.state[reference]["exp_avg"],
                rtol=2e-6,
                atol=1e-7,
            )


def test_legacy_codebook_policy_is_unchanged(mesh):
    model = QuantizerModel()
    for module in model.modules():
        for name, p in list(module.named_parameters(recurse=False)):
            module.register_parameter(name, nn.Parameter(distribute_tensor(p.detach(), mesh, [Replicate()])))
    optimizer = MuonConfig().build(model)
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    assert all(groups[id(p)]["algorithm"] == "muon" for p in model.concept_quantizer.codebook)
