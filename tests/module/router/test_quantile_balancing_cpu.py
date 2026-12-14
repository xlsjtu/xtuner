"""CPU reference tests; load leaf modules without CUDA-only framework imports.

Run with --confcutdir=tests/module/router to avoid the repository GPU conftest. This tests real QB and checkpoint-
wrapper source, not a mock implementation. Full model/FSDP/SonicMoE integration still needs separately authorized GPU
tests.
"""

import importlib.util
import math
import sys
import types
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = "_xtuner_qb_cpu_reference"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "xtuner/v1/module/router")]
sys.modules[PACKAGE] = package


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


qb = _load(f"{PACKAGE}.quantile_balancing", ROOT / "xtuner/v1/module/router/quantile_balancing.py")
ckpt = _load(f"{PACKAGE}.checkpointing", ROOT / "xtuner/v1/model/utils/checkpointing.py")
# Load the actual device helper, avoiding the package's unrelated CUDA/RL imports.
_device_name = "xtuner.v1.utils.device"
_previous_device = sys.modules.get(_device_name)
_load(_device_name, ROOT / "xtuner/v1/utils/device.py")
noaux = _load(f"{PACKAGE}.noaux_router", ROOT / "xtuner/v1/module/router/noaux_router.py")
if _previous_device is None:
    del sys.modules[_device_name]
else:
    sys.modules[_device_name] = _previous_device


def _logits():
    return torch.randn(37, 8, generator=torch.Generator().manual_seed(42))


def _run(logits, bias, tracker, mask=None, training=True):
    return qb.quantile_routing(
        logits,
        bias,
        2,
        2.6123214141498385,
        tracker,
        training,
        torch.ones(logits.shape[0], dtype=torch.bool) if mask is None else mask,
    )


def _distributed_worker(rank, rendezvous, output_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        bias = torch.zeros(8)
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        tracker.begin_step(bias)
        _run(_logits()[rank::2], bias, tracker)
        tracker.finish_step(bias, 2, dist.group.WORLD)
        torch.save(bias, Path(output_dir) / f"bias-{rank}.pt")
    finally:
        dist.destroy_process_group()


class TestQuantileBalancing:
    @staticmethod
    def _config(**overrides):
        return noaux.NoAuxRouterConfig(
            **{
                "scoring_func": "sigmoid",
                "router_scaling_factor": 2.6123214141498385,
                "norm_topk_prob": True,
                "n_group": 1,
                "topk_group": 1,
                **overrides,
            }
        )

    def test_config_roundtrip_and_default_sign(self):
        config = self._config()
        assert config.bias_update_method == "sign"
        router = config.build(8, 2).to("cpu")
        assert router.quantile_tracker is None
        assert list(router.state_dict()) == ["e_score_correction_bias"]
        router.e_score_correction_bias.zero_()
        scores = _logits().sigmoid()
        expected = scores.topk(2, dim=-1)
        result = router(_logits())
        assert torch.equal(result["topk_ids"], expected.indices)
        torch.testing.assert_close(
            result["topk_weights"],
            expected.values / expected.values.sum(-1, keepdim=True) * config.router_scaling_factor,
        )
        config = self._config(bias_update_method="quantile")
        restored = noaux.NoAuxRouterConfig.model_validate_json(config.model_dump_json())
        assert restored == config

    @pytest.mark.parametrize(
        "overrides",
        [
            {"scoring_func": "softmax"},
            {"norm_topk_prob": False},
            {"n_group": 2},
            {"topk_group": 2},
            {"use_grouped_router": True},
            {"quantile_num_bins": 1},
        ],
    )
    def test_invalid_router_config_rejected(self, overrides):
        with pytest.raises(ValueError):
            self._config(bias_update_method="quantile", **overrides)

    def test_router_state_dict_resume_and_eval(self):
        config = self._config(bias_update_method="quantile")
        a, b = config.build(8, 2).to("cpu"), config.build(8, 2).to("cpu")
        a.e_score_correction_bias.copy_(torch.linspace(-0.2, 0.2, 8))
        a.quantile_tracker.begin_step(a.e_score_correction_bias)
        a(_logits(), valid_token_mask=torch.ones(37).bool())
        assert list(a.state_dict()) == ["e_score_correction_bias"]
        b.load_state_dict(a.state_dict())
        b.quantile_tracker.begin_step(b.e_score_correction_bias)
        assert torch.equal(a.quantile_tracker.lower, b.quantile_tracker.lower)
        a.eval()
        before = a.quantile_tracker.histogram.clone()
        a(_logits())
        assert torch.equal(before, a.quantile_tracker.histogram)
        b(_logits(), valid_token_mask=torch.ones(37).bool())
        a.quantile_tracker.finish_step(a.e_score_correction_bias, 2, None)
        b.quantile_tracker.finish_step(b.e_score_correction_bias, 2, None)
        assert torch.equal(a.e_score_correction_bias, b.e_score_correction_bias)

    def test_replay_and_debug_rejected(self, monkeypatch):
        router = self._config(bias_update_method="quantile").build(8, 2)
        router.e_score_correction_bias.zero_()
        with pytest.raises(ValueError, match="replay"):
            router(_logits(), rollout_routed_experts=torch.zeros(37, 2).long())
        monkeypatch.setenv("XTUNER_ROUTER_DEBUG", "true")
        with pytest.raises(ValueError, match="debug"):
            router(_logits())

    def test_routing_weights_and_gradients(self):
        logits = _logits().requires_grad_()
        bias = torch.linspace(-0.1, 0.1, 8)
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        tracker.begin_step(bias)
        result = _run(logits, bias, tracker)
        indices = (logits.sigmoid() + bias).topk(2, dim=-1).indices
        assert torch.equal(indices, result["topk_ids"])
        reference_scores = logits.sigmoid().gather(1, indices)
        reference_weights = reference_scores / reference_scores.sum(-1, keepdim=True) * 2.6123214141498385
        torch.testing.assert_close(result["topk_weights"], reference_weights)
        assert result["topk_weights"].dtype == torch.float32
        assert result["topk_ids"].shape == (37, 2)
        objective = torch.randn(37, 2, generator=torch.Generator().manual_seed(7))
        actual_grad = torch.autograd.grad((result["topk_weights"] * objective).sum(), logits, retain_graph=True)[0]
        expected_grad = torch.autograd.grad((reference_weights * objective).sum(), logits)[0]
        torch.testing.assert_close(actual_grad, expected_grad)
        assert bias.grad is None
        assert not tracker.histogram.requires_grad

    def test_histogram_reference_padding_and_all_experts(self):
        logits = _logits()
        bias = torch.linspace(-0.1, 0.1, 8)
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        tracker.begin_step(bias)
        mask = torch.arange(37) % 3 != 0
        _run(logits, bias, tracker, mask)
        cutoff = (logits.sigmoid() + bias).topk(3, dim=-1).values[:, 2]
        expected = torch.zeros(8, 1000, dtype=torch.int64)
        for i in range(37):
            if mask[i]:
                for j in range(8):
                    index = math.floor(float((cutoff[i] - logits[i, j].sigmoid() - tracker.lower) / tracker.width))
                    expected[j, min(999, max(0, index))] += 1
        assert torch.equal(expected, tracker.histogram)
        assert torch.equal(tracker.histogram.sum(1), mask.sum().expand(8))

    def test_default_scale_integer_counts_match_bincount(self):
        tracker = qb.QuantileBalanceTracker(256, 1000, "cpu")
        tracker.begin_step(torch.zeros(256))
        cutoff = (tracker.width * 1.001).reshape(1)
        scores = cutoff.expand(1, 256).clone()
        scores[0, 134] = 0
        tracker.accumulate(scores, cutoff, torch.ones(1, dtype=torch.bool))

        bins = ((cutoff[:, None] - scores - tracker.lower) / tracker.width).floor().clamp(0, 999).long()
        indices = (bins + tracker.offsets).flatten()
        assert indices[134].item() == 134501
        expected = torch.bincount(indices, minlength=256000).view(256, 1000)
        assert expected[134, 501] == 1
        assert torch.equal(tracker.histogram, expected)

    def test_microbatch_partition_invariant_and_delayed_update(self):
        logits = _logits()
        bias = torch.zeros(8)
        full = qb.QuantileBalanceTracker(8, 1000, "cpu")
        split = qb.QuantileBalanceTracker(8, 1000, "cpu")
        full.begin_step(bias)
        split.begin_step(bias)
        _run(logits, bias, full)
        for part in logits.split(5):
            _run(part, bias, split)
            assert torch.equal(bias, torch.zeros(8))
        assert torch.equal(full.histogram, split.histogram)
        expected = qb.recover_quantile_bias(full.histogram, full.lower, full.width, 2)
        split.finish_step(bias, 2, None)
        torch.testing.assert_close(bias, expected)
        assert not split.active and split.histogram.sum() == 0
        assert abs(bias.mean()) < 1e-7

    def test_fractional_rank_interpolation(self):
        histogram = torch.tensor([[1, 2, 2], [2, 0, 3], [0, 4, 1], [3, 1, 1]], dtype=torch.int64)
        lower, width = torch.tensor(-1.0), torch.tensor(0.5)
        # m=5, k=1, E=4 => q=1.25; independently evaluate appendix D.
        raw = torch.tensor(
            [-1 + (1 + 0.25 / 2) * 0.5, -1 + 1.25 / 2 * 0.5, -1 + (1 + 1.25 / 4) * 0.5, -1 + 1.25 / 3 * 0.5]
        )
        actual = qb.recover_quantile_bias(histogram, lower, width, 1)
        torch.testing.assert_close(actual, raw - raw.mean())

    def test_integer_rank_and_empty_bins(self):
        histogram = torch.tensor([[0, 4, 4], [4, 0, 4]], dtype=torch.int64)
        actual = qb.recover_quantile_bias(histogram, torch.tensor(-1.0), torch.tensor(0.5), 1)
        torch.testing.assert_close(actual, torch.tensor([0.25, -0.25]))

    def test_boundaries_and_large_integer_counts(self):
        tracker = qb.QuantileBalanceTracker(2, 10, "cpu")
        tracker.begin_step(torch.zeros(2))
        tracker.accumulate(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0.0, 1.0]), torch.ones(2).bool())
        assert tracker.histogram[0, 0] == 1 and tracker.histogram[0, 9] == 1
        big = torch.tensor([[2**32, 2**32], [2**32, 2**32]], dtype=torch.int64)
        assert torch.equal(qb.recover_quantile_bias(big, torch.tensor(-1.0), torch.tensor(1.0), 1), torch.zeros(2))

    @pytest.mark.parametrize(
        "histogram",
        [torch.zeros(2, 3, dtype=torch.int64), torch.tensor([[1, 0], [2, 0]]), torch.tensor([[-1, 2], [1, 0]])],
    )
    def test_invalid_histogram_rejected(self, histogram):
        with pytest.raises(RuntimeError):
            qb.recover_quantile_bias(histogram, torch.tensor(-1.0), torch.tensor(1.0), 1)

    @pytest.mark.parametrize("bad", [float("inf"), float("nan")])
    def test_nonfinite_bias_rejected(self, bad):
        with pytest.raises(ValueError):
            qb.QuantileBalanceTracker(8, 1000, "cpu").begin_step(torch.full((8,), bad))

    def test_eval_no_grad_and_inactive_do_not_count(self):
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        bias = torch.zeros(8)
        _run(_logits(), bias, tracker)
        assert tracker.histogram.sum() == 0
        tracker.begin_step(bias)
        _run(_logits(), bias, tracker, training=False)
        with torch.no_grad():
            _run(_logits(), bias, tracker)
        assert tracker.histogram.sum() == 0

    def test_checkpoint_wrapper_counts_once(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("bias", torch.zeros(8))
                self.tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")

            def forward(self, x):
                return _run(x, self.bias, self.tracker)["topk_weights"]

        normal, replayed = Block(), Block()
        normal.tracker.begin_step(normal.bias)
        replayed.tracker.begin_step(replayed.bias)
        wrapped = ckpt.apply_activation_checkpointing(replayed)
        x, y = _logits().requires_grad_(), _logits().requires_grad_()
        a, b = normal(x), wrapped(y)
        assert replayed.tracker.histogram.sum() == 0
        objective = torch.arange(74).reshape(37, 2).float()
        (a * objective).sum().backward()
        (b * objective).sum().backward()
        assert torch.equal(normal.tracker.histogram, replayed.tracker.histogram)
        assert torch.equal(replayed.tracker.histogram.sum(1), torch.full((8,), 37))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(x.grad, y.grad)

    def test_meta_materialization_and_resume_range(self):
        tracker = qb.QuantileBalanceTracker(8, 1000, "meta").to_empty(device="cpu")
        bias = torch.linspace(-0.3, 0.2, 8)
        tracker.begin_step(bias)
        assert tracker.lower == bias.min() - 1
        assert tracker.width == (bias.max() - bias.min() + 2) / 1000
        assert not tracker.state_dict()
        assert torch.equal(tracker.offsets, torch.arange(8) * 1000)
        _run(_logits(), bias, tracker)
        tracker.begin_step(bias)
        assert tracker.histogram.sum() == 0

    def test_dtype_and_mask_rejected(self):
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        bias = torch.zeros(8)
        tracker.begin_step(bias)
        with pytest.raises(ValueError, match="FP32"):
            _run(_logits().bfloat16(), bias, tracker)
        with pytest.raises(ValueError, match="mask"):
            _run(_logits(), bias, tracker, mask=torch.ones(3).bool())

    def test_ties_preserve_top_k_not_exact_load(self):
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        bias = torch.zeros(8)
        tracker.begin_step(bias)
        result = _run(torch.zeros(37, 8), bias, tracker)
        assert result["topk_ids"].shape == (37, 2)
        assert torch.all(result["topk_ids"][:, 0] != result["topk_ids"][:, 1])
        tracker.finish_step(bias, 2, None)
        assert torch.equal(bias, torch.zeros(8))

    def test_histogram_error_bound_after_centering(self):
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        bias = torch.linspace(-0.2, 0.2, 8)
        tracker.begin_step(bias)
        logits = _logits()
        _run(logits, bias, tracker)
        required = (logits.sigmoid() + bias).topk(3, dim=-1).values[:, 2, None] - logits.sigmoid()
        # Empirical inverse CDF, not torch.quantile's default linear interpolation.
        exact = required.sort(dim=0).values[math.ceil(37 * 2 / 8) - 1]
        exact -= exact.mean()
        estimate = qb.recover_quantile_bias(tracker.histogram, tracker.lower, tracker.width, 2)
        # Centering can add one bin width to the individual uncentered error.
        assert (estimate - exact).abs().max() <= 2 * tracker.width + 1e-7

    def test_full_token_statistics_match_masked_path(self, monkeypatch):
        bias = torch.linspace(-0.2, 0.2, 8)
        logits = _logits().requires_grad_()
        full_logits = logits.detach().clone().requires_grad_()
        masked_tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        full_tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        masked_tracker.begin_step(bias)
        full_tracker.begin_step(bias)
        mask = torch.ones(logits.shape[0], dtype=torch.bool)
        masked = _run(logits, bias, masked_tracker, mask)
        monkeypatch.setattr(torch, "nonzero", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("nonzero")))
        full = qb.quantile_routing(
            full_logits, bias, 2, 2.6123214141498385, full_tracker, True, None, all_tokens_valid=True
        )
        assert full.keys() == masked.keys()
        for key in full:
            torch.testing.assert_close(full[key], masked[key], rtol=0, atol=0)
        torch.testing.assert_close(full_tracker.histogram, masked_tracker.histogram, rtol=0, atol=0)
        full_grad = torch.autograd.grad(full["topk_weights"].sum(), full_logits)[0]
        masked_grad = torch.autograd.grad(masked["topk_weights"].sum(), logits)[0]
        torch.testing.assert_close(full_grad, masked_grad, rtol=0, atol=0)

    def test_deferred_expert_count_preserves_routing(self, monkeypatch):
        bias = torch.linspace(-0.2, 0.2, 8)
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        tracker.begin_step(bias)
        logits = _logits()
        expected = _run(logits, bias, tracker, training=False)
        monkeypatch.setattr(
            torch, "bincount", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("bincount"))
        )
        deferred = qb.quantile_routing(
            logits, bias, 2, 2.6123214141498385, tracker, False, None, compute_expert_counts=False
        )
        assert deferred["tokens_per_expert"] is None
        for key in ("logits", "router_weights", "topk_weights", "topk_ids"):
            torch.testing.assert_close(deferred[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(tracker.histogram, torch.zeros_like(tracker.histogram), rtol=0, atol=0)

    def test_cpu_distributed_pooled_histogram(self, tmp_path):
        rendezvous = f"file://{tmp_path / 'gloo-init'}"
        mp.start_processes(_distributed_worker, args=(rendezvous, str(tmp_path)), nprocs=2, start_method="fork")
        bias = torch.zeros(8)
        tracker = qb.QuantileBalanceTracker(8, 1000, "cpu")
        tracker.begin_step(bias)
        _run(_logits(), bias, tracker)
        tracker.finish_step(bias, 2, None)
        for rank in range(2):
            torch.testing.assert_close(
                torch.load(tmp_path / f"bias-{rank}.pt", weights_only=True), bias, rtol=0, atol=0
            )
