"""Numerical checks for the sampled D32 MoE diagnostics."""

import math
from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.utils.internal_metrics import InternalMetricsConfig
from xtuner.v1.utils.moe_stability import MoEStabilityMetrics
from xtuner.v1.utils.training_metrics import TrainingMetricsRecorder, active_moe_stability


class TestMoEStability:
    def test_router_and_expert_statistics(self):
        metrics = MoEStabilityMetrics(2, 3, torch.device("cpu"))
        logits = torch.zeros(3, 3)
        kwargs = {
            "logits": logits,
            "router_weights": logits.softmax(-1),
            "topk_ids": torch.tensor([[0, 1], [0, 1], [2, 2]]),
            "topk_weights": torch.tensor([[0.25, 0.75], [0.5, 0.5], [1.0, 1.0]]) * 2.826119,
        }

        def expert(inputs, ids, weights, full, decoding):
            assert torch.equal(weights, torch.ones_like(weights))
            return inputs * (ids + 1)

        metrics.observe_router(1, torch.ones(1, 3, 4), kwargs, SimpleNamespace(forward_routed=expert), 1)
        result = metrics.finish()
        prefix = "stability/layer1/"
        assert result[prefix + "top_weight_mean"] == pytest.approx(0.625)
        expected_entropy = (-0.25 * math.log(0.25) - 0.75 * math.log(0.75) + math.log(2)) / 2
        assert result[prefix + "routing_entropy_mean"] == pytest.approx(expected_entropy)
        assert result[prefix + "router_logsumexp_rms"] == pytest.approx(math.log(3))
        assert result[prefix + "idle_experts"] == 1 and result[prefix + "experts_sampled"] == 2
        assert result[prefix + "expert_output_rms_max_over_median"] == pytest.approx(4 / 3)
        assert result[prefix + "expert_output_rms_min_over_median"] == pytest.approx(2 / 3)

    def test_tiled_attention_matches_dense_packed_gqa(self):
        gen = torch.Generator().manual_seed(134)
        q = torch.randn((1, 4, 182, 8), generator=gen)
        k = torch.randn((1, 2, 182, 8), generator=gen)
        q[:, :, 180:] = k[:, :, 180:] = 1e4
        metrics = MoEStabilityMetrics(2, 3, q.device)
        metrics.observe_attention(1, q, k, torch.tensor([0, 30, 180, 182]), 2, 8**-0.5)
        peaks = []
        for left, right in ((0, 30), (30, 180)):
            scores = q[:, :, left:right] @ k[:, :, left:right].repeat_interleave(2, dim=1).transpose(2, 3)
            mask = torch.ones((right - left, right - left), dtype=torch.bool).tril()
            peaks.append(scores.masked_fill(~mask, -torch.inf).max() / math.sqrt(8))
        assert metrics.finish()["stability/layer1/max_attention_logit"] == pytest.approx(max(peaks).item())

    def test_forward_only_cadence(self):
        class Model(torch.nn.Linear):
            config = SimpleNamespace(num_hidden_layers=2, n_routed_experts=3)

            def forward(self, x):
                return super().forward(x), active_moe_stability()

        model = Model(2, 1)
        cfg = InternalMetricsConfig(
            collection_mode="training", internal_metrics_interval=100, groups=("A", "B"), monitor_moe_stability=True
        )
        recorder = TrainingMetricsRecorder(cfg, model)
        try:
            for step in (1, 2, 100, 102):
                with recorder.step(step, 102):
                    value, observer = model(torch.ones(1, 2))
                    assert (observer is not None) == (step != 2)
                    assert active_moe_stability() is None
                    value.sum().backward()
                    assert bool(recorder.pop_metrics()) == (step != 2)
                assert recorder.stability is None
        finally:
            recorder.close()
