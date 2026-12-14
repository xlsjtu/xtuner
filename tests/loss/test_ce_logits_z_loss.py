# Copyright (c) OpenMMLab. All rights reserved.
"""Independent vocabulary-objective references and optional real CUDA backend
parity."""

import math
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from pydantic import ValidationError

from xtuner.v1.loss.ce_loss import CELossConfig, CELossKwargs, LMHeadLossContext
from xtuner.v1.model.utils.misc import ModelForwardExtraLogInfo


def _contexts(labels, mode, alpha, kernel="torch", reduction="token"):
    config = CELossConfig(
        mode=mode, chunk_size=3, logits_z_loss_alpha=alpha, ce_kernel=kernel, loss_reduction=reduction
    )
    contexts = [LMHeadLossContext(config, CELossKwargs(shifted_labels=item)) for item in labels]
    boundaries = [torch.tensor([0, 3, item.shape[1]], device=item.device, dtype=torch.int32) for item in labels]
    return LMHeadLossContext.build_batches(contexts, cu_seq_lens_list=boundaries)


def _reference(hidden, weight, labels, token_weights, alpha, vocabulary):
    logits = F.linear(hidden, weight)[..., :vocabulary].float()
    log_partition = logits.logsumexp(-1)
    safe_labels = labels.clamp_min(0)
    selected = logits.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    masked_weights = token_weights.masked_fill(labels == -100, 0)
    ce = ((log_partition - selected) * masked_weights).sum()
    z = (log_partition.square() * masked_weights).sum() * alpha
    return ce + z, ce, z


@pytest.mark.parametrize("mode", ["eager", "chunk"])
@pytest.mark.parametrize("micro_batch", [1, 2, 8])
@pytest.mark.parametrize("alpha", [0.0, 0.03])
def test_torch_objective_and_all_gradients_match_independent_reference(mode, micro_batch, alpha):
    torch.manual_seed(71)
    values = [torch.randn(1, 7, 4) for _ in range(micro_batch)]
    labels = [torch.randint(0, 5, (1, 7)) for _ in values]
    labels[0][:, :3] = -100
    if micro_batch > 1:
        labels[-1].fill_(-100)
    actual_weight = torch.randn(8, 4, requires_grad=True)
    expected_weight = actual_weight.detach().clone().requires_grad_()
    contexts = _contexts(labels, mode, alpha)
    count = sum((item != -100).sum() for item in labels)
    expected_total = torch.zeros(())
    actual_total = torch.zeros(())
    metrics = ModelForwardExtraLogInfo()
    actual_inputs, expected_inputs = [], []
    for value, target, context in zip(values, labels, contexts, strict=True):
        actual = value.clone().requires_grad_()
        expected = value.clone().requires_grad_()
        actual_inputs.append(actual)
        expected_inputs.append(expected)
        output, (_, extra) = context(actual, actual_weight, valid_vocab_size=5)
        actual_total = actual_total + output
        reference, ce, z = _reference(expected, expected_weight, target, (target != -100) / count, alpha, 5)
        expected_total = expected_total + reference
        if alpha:
            torch.testing.assert_close(extra["reduced_ce_loss"], ce.detach())
            torch.testing.assert_close(extra["reduced_logits_z_loss"], z.detach())
            assert not extra["reduced_ce_loss"].requires_grad
            assert not extra["reduced_logits_z_loss"].requires_grad
            metrics.append(extra)
        else:
            assert set(extra) == {"local_base_loss"}
    torch.testing.assert_close(actual_total, expected_total)
    actual_total.backward(torch.tensor(0.37))
    expected_total.backward(torch.tensor(0.37))
    torch.testing.assert_close(actual_weight.grad, expected_weight.grad)
    assert torch.count_nonzero(actual_weight.grad[5:]) == 0
    for actual, expected in zip(actual_inputs, expected_inputs, strict=True):
        torch.testing.assert_close(actual.grad, expected.grad)
    if alpha:
        report = metrics.get()
        assert report["reduced_ce_loss"] + report["reduced_logits_z_loss"] == pytest.approx(actual_total.item())


@pytest.mark.parametrize("mode", ["eager", "chunk"])
@pytest.mark.parametrize("reduction", ["token", "sample", "square"])
def test_frozen_head_empty_context_and_nonuniform_calibration(mode, reduction):
    torch.manual_seed(73)
    values = [torch.randn(1, 7, 4), torch.randn(1, 7, 4)]
    labels = [torch.tensor([[1, 2, -100, 3, -100, -100, 0]]), torch.full((1, 7), -100)]
    contexts = _contexts(labels, mode, 0.02, reduction=reduction)
    weight = torch.randn(8, 4)
    for value, target, context in zip(values, labels, contexts, strict=True):
        actual = value.clone().requires_grad_()
        expected = value.clone().requires_grad_()
        output, (_, extra) = context(actual, weight, valid_vocab_size=5)
        reference, _, _ = _reference(expected, weight, target, context.loss_kwargs.loss_weight, 0.02, 5)
        torch.testing.assert_close(output, reference)
        output.backward()
        reference.backward()
        torch.testing.assert_close(actual.grad, expected.grad)
        assert math.isfinite(output.item())
        assert all(torch.isfinite(item).all() for item in extra.values())
        with torch.no_grad():
            evaluation, _ = context(value, weight, valid_vocab_size=5)
        torch.testing.assert_close(evaluation, output.detach())
        assert not evaluation.requires_grad


@pytest.mark.parametrize("mode", ["eager", "chunk"])
def test_all_ignored_batch_has_zero_loss_and_gradients(mode):
    target = torch.full((1, 7), -100)
    context = _contexts([target], mode, 0.03)[0]
    hidden = torch.randn(1, 7, 4, requires_grad=True)
    weight = torch.randn(8, 4, requires_grad=True)
    loss, (_, extra) = context(hidden, weight, valid_vocab_size=5)
    assert loss == 0
    loss.backward()
    assert torch.count_nonzero(hidden.grad) == torch.count_nonzero(weight.grad) == 0
    assert extra["reduced_ce_loss"] == extra["reduced_logits_z_loss"] == 0


@pytest.mark.parametrize(
    "values",
    [
        {"logits_z_loss_alpha": -0.1},
        {"logits_z_loss_alpha": float("inf")},
        {"logits_z_loss_alpha": float("nan")},
        {"mode": "eager", "ce_kernel": "flash_attn"},
        {"mode": "liger", "logits_z_loss_alpha": 0.1},
    ],
)
def test_invalid_objective_backend_combinations_rejected(values):
    with pytest.raises((ValidationError, ValueError)):
        CELossConfig(**values)


def test_objective_config_round_trip_and_zero_default():
    config = CELossConfig(mode="chunk", ce_kernel="flash_attn", logits_z_loss_alpha=0.03)
    assert CELossConfig.model_validate_json(config.model_dump_json()) == config
    assert CELossConfig().logits_z_loss_alpha == 0
    assert CELossConfig().ce_kernel == "torch"


def test_loss_import_is_safe_in_fresh_interpreter():
    result = subprocess.run(
        [sys.executable, "-c", "from xtuner.v1.loss import CELossConfig; print(CELossConfig().ce_kernel)"],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "torch"


def _collective_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        torch.manual_seed(79)
        weight = torch.randn(8, 4, requires_grad=True)
        hidden = torch.randn(1, 7, 4, requires_grad=True)
        labels = torch.tensor([[0, 1, -100, 2, 3, -100, 4]])
        if rank:
            labels.fill_(-100)
        context = _contexts([labels], "chunk", 0.03)[0]
        loss, (_, extra) = context(hidden, weight, valid_vocab_size=5)
        reference, ce, z = _reference(
            hidden,
            weight,
            torch.tensor([[0, 1, -100, 2, 3, -100, 4]]),
            torch.tensor([[1, 1, 0, 1, 1, 0, 1]]) / 5,
            0.03,
            5,
        )
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(extra["reduced_ce_loss"], ce.detach())
        torch.testing.assert_close(extra["reduced_logits_z_loss"], z.detach())
        loss.backward()
        expected = torch.autograd.grad(reference, (hidden, weight))
        for parameter, gradient in zip((hidden, weight), expected, strict=True):
            torch.testing.assert_close(parameter.grad, gradient * (2 if rank == 0 else 0))
    finally:
        dist.destroy_process_group()


def test_real_collective_reports_global_ce_and_z_with_empty_rank(tmp_path):
    torch.multiprocessing.spawn(_collective_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)


@pytest.mark.parametrize(
    "mode,alpha,kernel", [("eager", 0.03, "torch"), ("chunk", 0.03, "torch"), ("chunk", 0.0, "flash_attn")]
)
def test_mtp_kl_explicitly_rejects_ce_specific_options(mode, alpha, kernel):
    from xtuner.v1.loss.mtp_loss import MTPLossConfig, MTPLossContext, MTPLossKwargs

    config = MTPLossConfig(mtp_depth=1, mode=mode, chunk_size=3, logits_z_loss_alpha=alpha, ce_kernel=kernel)
    target = torch.tensor([[1, 2, 3, -100]])
    kwargs = MTPLossKwargs(shifted_labels=target, logprobs=torch.zeros(1, 4))
    context = LMHeadLossContext.build_batches([MTPLossContext(config, kwargs)])[0]
    with pytest.raises(ValueError, match="MTP KL"):
        context(torch.randn(1, 4, 4), torch.randn(5, 4))


@pytest.mark.parametrize("mode", ["eager", "chunk"])
def test_mtp_ce_inherits_optional_objective_without_kl(mode):
    from xtuner.v1.loss.mtp_loss import MTPLossConfig, MTPLossContext, MTPLossKwargs

    config = MTPLossConfig(mtp_depth=1, mode=mode, chunk_size=3, logits_z_loss_alpha=0.03)
    target = torch.tensor([[1, 2, 3, -100]])
    context = LMHeadLossContext.build_batches([MTPLossContext(config, MTPLossKwargs(shifted_labels=target))])[0]
    hidden = torch.randn(1, 4, 4, requires_grad=True)
    weight = torch.randn(5, 4, requires_grad=True)
    loss, (_, info) = context(hidden, weight)
    expected, ce, z = _reference(hidden, weight, target, (target != -100) / 3, 0.03, 5)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(info["reduced_ce_loss"], ce.detach())
    torch.testing.assert_close(info["reduced_logits_z_loss"], z.detach())
    actual_grads = torch.autograd.grad(loss, (hidden, weight))
    expected_grads = torch.autograd.grad(expected, (hidden, weight))
    for actual, wanted in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, wanted)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for real FlashAttention CE")
@pytest.mark.parametrize(("alpha", "inplace"), [(0.0, False), (0.0, True), (0.03, False)])
@pytest.mark.parametrize("accumulate", [False, True])
def test_flash_attention_backend_matches_torch_gradients(alpha, inplace, accumulate, monkeypatch):
    pytest.importorskip("flash_attn.ops.triton.cross_entropy")
    monkeypatch.setenv("XTUNER_CHUNK_GRAD_ACCUMULATION", str(accumulate).lower())
    for reduction, frozen, empty in (("token", False, False), ("sample", True, False), ("square", False, True)):
        torch.manual_seed(83)
        values = torch.randn(1, 7, 16, device="cuda", dtype=torch.bfloat16)
        actual_hidden = values.clone().requires_grad_()
        expected_hidden = values.clone().requires_grad_()
        weight = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16) * 0.1
        actual_weight = weight.clone().requires_grad_(not frozen)
        expected_weight = weight.clone().requires_grad_(not frozen)
        labels = torch.tensor([[1, 2, -100, -100, -100, -100, 4]], device="cuda")
        if empty:
            labels.fill_(-100)
        actual = _contexts([labels], "chunk", alpha, "flash_attn", reduction)[0]
        actual.loss_cfg.chunk_inplace_backward = inplace
        expected = _contexts([labels], "chunk", alpha, "torch", reduction)[0]
        actual_loss, (_, actual_info) = actual(actual_hidden, actual_weight, valid_vocab_size=23)
        expected_loss, (_, expected_info) = expected(expected_hidden, expected_weight, valid_vocab_size=23)
        torch.testing.assert_close(actual_loss, expected_loss, atol=0.01, rtol=0.01)
        actual_loss.backward(torch.full_like(actual_loss, 0.37))
        expected_loss.backward(torch.full_like(expected_loss, 0.37))
        torch.testing.assert_close(actual_hidden.grad, expected_hidden.grad, atol=0.01, rtol=0.03)
        if frozen:
            assert actual_weight.grad is expected_weight.grad is None
        else:
            torch.testing.assert_close(actual_weight.grad, expected_weight.grad, atol=0.01, rtol=0.03)
            assert torch.count_nonzero(actual_weight.grad[23:]) == 0
        if alpha:
            for key in ("reduced_ce_loss", "reduced_logits_z_loss"):
                torch.testing.assert_close(actual_info[key], expected_info[key], atol=0.01, rtol=0.01)
        with torch.no_grad():
            evaluated, _ = actual(values, actual_weight, valid_vocab_size=23)
        assert not evaluated.requires_grad
        torch.testing.assert_close(evaluated, actual_loss.detach(), atol=0.01, rtol=0.01)
