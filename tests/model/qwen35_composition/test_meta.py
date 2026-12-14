"""V6 CPU math, ownership and optimizer tests; no GPU kernel claims."""

import copy
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.loss.expert_load import PartialMetaLoadContext, expert_load_statistics
from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig, MoEBlock, MoEGate
from xtuner.v1.module.decoder_layer.partial_meta_decoder import MetaExpertPool, PartialMetaDecoderLayer
from xtuner.v1.module.router.lifecycle import begin_router_step, finish_router_step
from xtuner.v1.module.router.noaux_router import NoAuxRouter, NoAuxRouterConfig

from ._config import build_config


def router_config():
    return NoAuxRouterConfig(
        scoring_func="sigmoid",
        router_scaling_factor=2.6123214141498385 / 2,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        bias_update_method="quantile",
    )


def gate(experts):
    module = MoEGate(hidden_size=4, n_routed_experts=experts, num_experts_per_tok=2, router_config=router_config()).to(
        "cpu"
    )
    nn.init.normal_(module.weight, std=0.1)
    module.router.e_score_correction_bias.zero_()
    return module


class CPUExperts(nn.Module):
    """Differentiable expert reference substituted only for the GPU kernel."""

    def __init__(self, experts):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(experts, 4, 4) / 4)

    def forward_routed(self, hidden, ids, weights, scores):
        expert_out = torch.einsum("th,tkeh->tke", hidden, self.weight[ids])
        return (expert_out * weights[..., None]).sum(1)


def tiny_layer():
    layer = PartialMetaDecoderLayer.__new__(PartialMetaDecoderLayer)
    nn.Module.__init__(layer)
    layer.gate, layer.experts = gate(6), CPUExperts(6)
    layer.n_routed_experts, layer.n_shared_experts = 6, 1
    layer.with_shared_expert_gate = False
    layer.shared_experts = nn.Linear(4, 4, bias=False)
    layer.hidden_factor, layer.mlp_gr = 1.0, None

    def pre(self, hidden, seq_ctx, positions, state):
        return hidden, hidden, self.gate(hidden, valid_token_mask=seq_ctx.mask), {}, None

    layer._pre_moe_forward = MethodType(pre, layer)
    return layer


class TestV6:
    def test_real_architecture_ownership_checkpoint_keys_and_compute(self, tmp_path, monkeypatch):
        monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **kw: None)
        cfg = build_config(tmp_path, "x1").model_cfg
        with torch.device("meta"):
            model = cfg.build()
            v5 = build_config(tmp_path, "n1").model_cfg.build()
        assert len(model.meta_pools) == 4 and cfg.meta_pool_size == 384
        # Source2f818c3a replaced18predictor MHA layers with KDA; V7.md retained the old count.
        assert sum(parameter.numel() for parameter in model.parameters()) == 42_145_740_416
        assert sum(isinstance(m, NoAuxRouter) for m in model.modules()) == 52
        assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in v5.parameters())
        for i in range(48):
            layer = model.layers[str(i)]
            assert layer.experts.num_routed_experts == (192 if 12 <= i < 36 else 256)
            if 12 <= i < 36:
                assert model.ncp_layer_kwargs(i)["meta_pool"] is model.meta_pools[(i - 12) % 4]
                assert layer.gate.router.router_scaling_factor == cfg.router.router_scaling_factor / 2
            else:
                assert model.ncp_layer_kwargs(i) == {}
        names = list(model.named_parameters(remove_duplicate=False))
        assert len(names) == len({id(p) for _, p in names})
        state = model.state_dict()
        assert set(state) == set(model.load_spec_mapping)
        assert sum(name.endswith("e_score_correction_bias") for name in state) == 52
        assert not any("histogram" in name for name in state)
        assert not any("meta_pool" in name for name in state if name.startswith("layers."))

    @pytest.mark.parametrize(("ratio", "pools", "local", "size"), [(0.75, 8, 192, 192), (0.5, 4, 128, 768)])
    def test_configurable_layout(self, tmp_path, monkeypatch, ratio, pools, local, size):
        monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **kw: None)
        base = build_config(tmp_path, "x1").model_cfg
        cfg = type(base).model_validate(dict(base, meta_local_expert_ratio=ratio, meta_num_pools=pools))
        assert cfg.meta_pool_size == size
        assert (
            type(cfg)
            .model_validate(dict(cfg, meta_local_experts=cfg.model_dump()["meta_local_experts"]))
            .meta_local_experts
            == local
        )
        assert 24 * local + pools * size == 24 * 256
        with torch.device("meta"):
            model = cfg.build()
        assert len(model.meta_pools) == pools
        for i in range(24):
            layer = model.layers[str(12 + i)]
            pool = model.ncp_layer_kwargs(12 + i)["meta_pool"]
            assert pool is model.meta_pools[i % pools]
            assert (layer.experts.num_routed_experts, pool.experts.num_routed_experts) == (local, size)
            assert layer.gate.weight.shape[0] == local and pool.gate.weight.shape[0] == size
            assert layer.gate.router.top_k == pool.gate.router.top_k == 4

    def test_split_normalization_and_shared_expert_added_once(self):
        torch.manual_seed(19)
        layer = tiny_layer().eval()
        pool = MetaExpertPool(gate(10), CPUExperts(10)).eval()
        hidden = torch.randn(1, 7, 4, requires_grad=True)
        ctx = SimpleNamespace(mask=torch.ones(1, 7, dtype=torch.bool), rollout_routed_experts=None)
        result = layer(hidden, seq_ctx=ctx, position_embeddings=(None, None), meta_pool=pool)
        outputs = []
        for bank, router in ((layer.experts, layer.gate), (pool.experts, pool.gate)):
            scores = torch.sigmoid(hidden.flatten(0, 1).float() @ router.weight.T)
            ids = scores.topk(2).indices
            weights = scores.gather(1, ids)
            weights = weights / weights.sum(-1, keepdim=True) * router_config().router_scaling_factor
            outputs.append(bank.forward_routed(hidden.flatten(0, 1), ids, weights, scores))
        expected = hidden + (outputs[0] + outputs[1]).view_as(hidden) + layer.shared_experts(hidden)
        torch.testing.assert_close(result["hidden_states"], expected)
        actual_grads = torch.autograd.grad(
            result["hidden_states"].square().sum(),
            tuple(layer.parameters()) + tuple(pool.parameters()),
            retain_graph=True,
        )
        expected_grads = torch.autograd.grad(
            expected.square().sum(), tuple(layer.parameters()) + tuple(pool.parameters())
        )
        for a, b in zip(actual_grads, expected_grads):
            torch.testing.assert_close(a, b)
        assert torch.all(result["router_topk_ids"][:, :2] < 6)
        assert torch.all(result["router_topk_ids"][:, 2:] >= 6)

    def test_shared_qb_recompute_and_step_boundary(self):
        torch.manual_seed(31)
        root = nn.Module()
        root.meta_pools = nn.ModuleList([MetaExpertPool(gate(10), CPUExperts(10))])
        root.layers = nn.ModuleList([tiny_layer() for _ in range(6)])
        inputs = [torch.randn(1, 5, 4) for _ in range(2)]
        ctx = SimpleNamespace(mask=torch.tensor([[1, 1, 0, 1, 1]], dtype=torch.bool), rollout_routed_experts=None)
        results = []
        for recompute in (False, True):
            model = copy.deepcopy(root)
            if recompute:
                model.layers = nn.ModuleList([apply_activation_checkpointing(layer) for layer in model.layers])
            begin_router_step(model)
            pool = model.meta_pools[0]
            for hidden in inputs:
                hidden = hidden.clone().requires_grad_()
                for layer in model.layers:
                    hidden = layer(hidden, seq_ctx=ctx, position_embeddings=(None, None), meta_pool=pool)[
                        "hidden_states"
                    ]
                hidden.square().mean().backward()
            tracker = pool.gate.router.quantile_tracker
            torch.testing.assert_close(tracker.histogram.sum(1), torch.full((10,), 48, dtype=torch.int64))
            assert torch.count_nonzero(pool.gate.router.e_score_correction_bias) == 0
            histogram = tracker.histogram.clone()
            gradients = [p.grad.clone() for p in model.parameters()]
            finish_router_step(model, None)
            assert not tracker.histogram.any()
            assert pool.gate.router.e_score_correction_bias.isfinite().all()
            results.append((histogram, gradients, pool.gate.router.e_score_correction_bias.clone()))
            restored = copy.deepcopy(root)
            restored.load_state_dict(model.state_dict())
            begin_router_step(restored)
            restored_pool = restored.meta_pools[0]
            torch.testing.assert_close(
                restored_pool.gate.router.e_score_correction_bias, pool.gate.router.e_score_correction_bias
            )
            assert not restored_pool.gate.router.quantile_tracker.histogram.any()
        for a, b in zip(results[0], results[1]):
            torch.testing.assert_close(a, b)

    def test_heterogeneous_observations_do_not_count_padding_as_experts(self):
        tracker = PartialMetaLoadContext((1, 4, 1), 8, 6, 2, 4, 2)
        carrier = torch.randn(1, 4, requires_grad=True)
        for i in range(6):
            ids = torch.tensor([[0, 1, 6, 7], [2, 3, 8, 9]]) if 1 <= i < 5 else torch.tensor([[0, 1, 2, 3]])
            assert tracker.accumulate(selected_experts=ids, hidden_states=carrier) is carrier
        _, _, counts = tracker.finalize(balancing_ctx=None, z_ctx=None, non_pad_token=2)
        assert counts.shape == (8, 8)
        assert counts.sum(-1).tolist() == [4, 4, 4, 4, 4, 4, 8, 8]
        mean, maximum, deviation, labels = expert_load_statistics(counts, tracker.sizes, tracker.labels)
        assert mean[-1] == 2 and maximum[-1] == 2 and deviation[-1] == 0
        assert labels[-1] == "meta_pool1" and tracker._counts == []

    def test_muon_uses_bank_sizes_and_each_parameter_once(self, tmp_path):
        model = nn.Module()
        model.config = SimpleNamespace(n_routed_experts=256)
        model.experts = nn.ModuleList(
            [
                MoEBlock(
                    hidden_size=4,
                    moe_intermediate_size=3,
                    n_routed_experts=e,
                    moe_act_fn_cfg=MoEActFnConfig(),
                    expert_backend="sonicmoe",
                )
                for e in (192, 256, 384)
            ]
        )
        model.trainable_parameters = lambda: list(model.named_parameters())
        torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
        try:
            mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))
            for module in model.modules():
                for name, parameter in list(module.named_parameters(recurse=False)):
                    nn.init.normal_(parameter, std=0.02)
                    setattr(module, name, nn.Parameter(distribute_tensor(parameter.detach(), mesh, [Shard(0)])))
            optimizer = MuonConfig(lr=0.001, weight_decay=0.1).build(model)
            assignments = {id(p): group["num_experts"] for group in optimizer.param_groups for p in group["params"]}
            assert len(assignments) == 6
            for bank in model.experts:
                assert assignments[id(bank.fused_w1w3.weight)] == 2 * bank.num_routed_experts
                assert assignments[id(bank.fused_w2.weight)] == bank.num_routed_experts
        finally:
            torch.distributed.destroy_process_group()

    @pytest.mark.parametrize(
        "change",
        [
            {"meta_local_expert_ratio": 0.7},
            {"meta_local_expert_ratio": 4 / 256},
            {"meta_local_expert_ratio": 252 / 256, "meta_num_pools": 24},
            {"meta_num_pools": 5},
            {"meta_num_pools": 0},
            {"meta_topk": 8},
            {"with_shared_expert_gate": True},
        ],
    )
    def test_invalid_contract_rejected(self, tmp_path, change):
        cfg = build_config(tmp_path, "x1").model_cfg
        with pytest.raises(ValueError):
            type(cfg).model_validate({**dict(cfg), **change})


@pytest.mark.parametrize("sizes", [None, (4, 2)])
def test_empty_expert_banks_have_finite_zero_deviation(sizes):
    mean, maximum, deviation, _ = expert_load_statistics(torch.zeros(2, 4, dtype=torch.long), sizes)
    assert torch.equal(mean, torch.zeros(2))
    assert torch.equal(maximum, torch.zeros(2))
    assert torch.equal(deviation, torch.zeros(2))


def test_meta_layout_uses_relational_constraints(tmp_path):
    base = build_config(tmp_path, "x1").model_cfg
    config = type(base)(
        **{
            **dict(base),
            "num_hidden_layers": 6,
            "concept_encoder_layers": 1,
            "concept_predictor_layers": 4,
            "concept_decoder_layers": 1,
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "meta_topk": 2,
            "meta_num_pools": 2,
        }
    )
    assert config.meta_local_experts == 12
    assert config.meta_pool_size == 8
    assert (
        config.concept_predictor_layers * config.meta_local_experts + config.meta_num_pools * config.meta_pool_size
        == 64
    )
    restored = type(config).model_validate_json(config.model_dump_json())
    assert restored.model_dump() == config.model_dump()


def test_expert_load_maximum_ignores_padded_columns():
    counts = torch.tensor([[2, 4, 999, 999], [1, 1, 1, 1]])
    mean, maximum, _, _ = expert_load_statistics(counts, (2, 4))
    torch.testing.assert_close(mean, torch.tensor([3.0, 1.0]))
    torch.testing.assert_close(maximum, torch.tensor([4.0, 1.0]))


def test_moe_post_forward_empty_bank_maxvio_is_zero(tmp_path, monkeypatch):
    from xtuner.v1.model.base import BaseModel
    from xtuner.v1.model.moe.moe import MoE

    monkeypatch.setattr(BaseModel, "post_micro_batch_forward", lambda self, outputs: {"logs_info": {}})
    model = MoE.__new__(MoE)
    nn.Module.__init__(model)
    model.config = build_config(tmp_path, "n1").model_cfg
    model.eval()
    output = model.post_micro_batch_forward([{"tokens_per_expert_global": torch.zeros(3, 4, dtype=torch.long)}])
    assert output["logs_info"]["maxvio"] == 0.0
