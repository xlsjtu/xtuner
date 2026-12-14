"""Whole traces match independent source schedules, including resume
boundaries."""

import math

import pytest
import torch

from xtuner.v1.config import LRConfig
from xtuner.v1.utils.lr_scheduler import build_lr_scheduler


def optimizer():
    return torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=0.003)


@pytest.mark.parametrize("style", ["cosine", "wsd_minus_sqrt"])
def test_source_ladder_trace_and_resume(style):
    total, warmup, tail = 97, 7, 13
    cfg = LRConfig(
        lr_type=style,
        initial_step=1,
        warmup_steps=warmup,
        decay_steps=total,
        wsd_decay_steps=tail if style.startswith("wsd") else None,
        lr_min=0.0003,
    )
    opt = optimizer()
    sched = build_lr_scheduler(opt, cfg, total)
    for update in range(1, total + 4):
        current = min(update, total)
        if current <= warmup:
            factor = current / warmup
        elif style == "cosine":
            factor = 0.1 + 0.9 * (1 + math.cos(math.pi * (current - warmup) / (total - warmup))) / 2
        elif current <= total - tail:
            factor = 1.0
        else:
            factor = 0.1 + 0.9 * (1 - math.sqrt((current - (total - tail)) / tail))
        assert opt.param_groups[0]["lr"] == pytest.approx(0.003 * factor, abs=1e-17)
        if update in (warmup, total - tail, total):
            restored_opt = optimizer()
            restored = build_lr_scheduler(restored_opt, cfg, total)
            restored.load_state_dict(sched.state_dict())
            assert restored_opt.param_groups[0]["lr"] == opt.param_groups[0]["lr"]
        opt.step()
        sched.step()


def test_d32_zero_first_matches_source_sequential_cosine():
    total, warmup = 16465, 1600
    cfg = LRConfig(lr_type="cosine", warmup_steps=warmup, decay_steps=total, lr_min=0.0001)
    opt = optimizer()
    opt.param_groups[0]["lr"] = 0.0005
    source_opt = optimizer()
    source_opt.param_groups[0]["lr"] = 0.0005
    sched = build_lr_scheduler(opt, cfg, total)
    warm = torch.optim.lr_scheduler.LambdaLR(source_opt, lambda step: step / warmup if step < warmup else 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(source_opt, total - warmup, eta_min=0.0001)
    source = torch.optim.lr_scheduler.SequentialLR(source_opt, [warm, cosine], [warmup])
    for _ in range(total):
        assert opt.param_groups[0]["lr"] == pytest.approx(source_opt.param_groups[0]["lr"], abs=1e-15)
        opt.step()
        source_opt.step()
        sched.step()
        source.step()


def test_offset_mismatch_rejected_and_old_default_state_loads():
    zero = build_lr_scheduler(optimizer(), LRConfig(lr_type="cosine", warmup_steps=2), 10)
    old_state = zero.state_dict()
    old_state.pop("initial_step")
    zero.load_state_dict(old_state)
    one = build_lr_scheduler(optimizer(), LRConfig(lr_type="cosine", warmup_steps=2, initial_step=1), 10)
    with pytest.raises(ValueError, match="initial_step"):
        one.load_state_dict(old_state)
    with pytest.raises(ValueError, match="initial_step"):
        zero.load_state_dict(one.state_dict())


def test_one_based_resume_rejects_changed_floor():
    old = build_lr_scheduler(
        optimizer(), LRConfig(lr_type="cosine", warmup_steps=2, initial_step=1, lr_min=0.0003), 10
    )
    changed = build_lr_scheduler(
        optimizer(), LRConfig(lr_type="cosine", warmup_steps=2, initial_step=1, lr_min=0.0006), 10
    )
    with pytest.raises(ValueError, match="minimum"):
        changed.load_state_dict(old.state_dict())
