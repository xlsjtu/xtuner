from types import SimpleNamespace
from unittest.mock import Mock

import torch

from xtuner.v1.model.moe.ncp_stage import _router_observations, run_ncp_stage


def _result():
    return {
        "router_weights": torch.randn(5, 3),
        "router_logits": torch.randn(5, 3),
        "router_topk_ids": torch.randint(0, 3, (5, 2)),
    }


def test_full_token_path_avoids_dynamic_selection(monkeypatch):
    result = _result()
    seq_ctx = SimpleNamespace(num_padding=0, mask=torch.ones(5, dtype=torch.bool))

    def fail_nonzero(*args, **kwargs):
        raise AssertionError("Full-token input must not call nonzero")

    monkeypatch.setattr(torch, "nonzero", fail_nonzero)
    weights, logits, experts, count = _router_observations(result, seq_ctx)
    assert weights is result["router_weights"]
    assert logits is result["router_logits"]
    assert experts is result["router_topk_ids"]
    assert count == 5


def test_padding_path_preserves_indexed_router_values():
    result = _result()
    mask = torch.tensor([True, True, False, True, False])
    seq_ctx = SimpleNamespace(num_padding=2, mask=mask)
    weights, logits, experts, count = _router_observations(result, seq_ctx)
    valid = mask.nonzero(as_tuple=True)[0]
    torch.testing.assert_close(weights, result["router_weights"].index_select(0, valid))
    torch.testing.assert_close(logits, result["router_logits"].index_select(0, valid))
    torch.testing.assert_close(experts, result["router_topk_ids"].index_select(0, valid))
    assert count == 3


def test_stage_reuses_valid_token_indices_across_layers(monkeypatch):
    layer = Mock(side_effect=lambda hidden_states, **kwargs: {"hidden_states": hidden_states, **_result()})
    model = SimpleNamespace(
        rotary_emb=lambda hidden, positions: (None, None),
        config=SimpleNamespace(gr_config=SimpleNamespace(num_branches=1), return_hidden_states=False),
        layers={"0": layer, "1": layer},
        ncp_layer_kwargs=lambda index: {},
        aux_loss=SimpleNamespace(accumulate=lambda **kwargs: kwargs["hidden_states"]),
    )
    seq_ctx = SimpleNamespace(
        num_padding=2,
        mask=torch.tensor([True, True, False, True, False]),
        position_ids=None,
    )
    nonzero = Mock(wraps=torch.nonzero)
    monkeypatch.setattr(torch, "nonzero", nonzero)
    run_ncp_stage(
        model,
        torch.randn(1, 5, 4),
        seq_ctx,
        0,
        2,
        lambda branches: branches,
        False,
        {"router_logits": None, "router_weights": None},
    )
    assert nonzero.call_count == 1
    assert layer.call_count == 2


def test_sonic_gate_can_defer_unused_expert_counts():
    from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEGate
    from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

    gate = MoEGate(
        hidden_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        router_config=NoAuxRouterConfig(
            scoring_func="sigmoid",
            router_scaling_factor=2.6123214141498385,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
            bias_update_method="quantile",
        ),
    )
    with torch.no_grad():
        gate.weight.normal_(0, 0.02)
        gate.router.e_score_correction_bias.zero_()
    # Follow the router buffer's construction device so every tensor stays
    # consistent on GPU and CPU-only machines.
    device = gate.router.e_score_correction_bias.device
    gate.to(device)
    gate.train()
    gate.router.begin_router_step()
    hidden = torch.randn(1, 5, 16, device=device)
    mask = torch.ones(5, dtype=torch.bool, device=device)
    deferred = gate(hidden, valid_token_mask=mask, compute_expert_counts=False)
    counted = gate(hidden, valid_token_mask=mask)
    assert deferred["tokens_per_expert"] is None
    for key in ("logits", "router_weights", "topk_weights", "topk_ids"):
        torch.testing.assert_close(deferred[key], counted[key], rtol=0, atol=0)
    expected = torch.histc(counted["topk_ids"].float(), bins=8, min=0, max=8)
    torch.testing.assert_close(counted["tokens_per_expert"], expected, rtol=0, atol=0)
