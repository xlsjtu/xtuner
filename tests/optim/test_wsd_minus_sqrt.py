"""Opt-in WSD shape, first-update convention and interrupted-run references."""

import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("wsd_scheduler", ROOT / "xtuner/v1/utils/lr_scheduler.py")
LIBRARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LIBRARY)


def config(**updates):
    return SimpleNamespace(
        **{
            "lr_type": "wsd_minus_sqrt",
            "warmup_steps": 4,
            "warmup_ratio": 0.03,
            "decay_steps": 40,
            "wsd_decay_steps": 8,
            "wsd_min_lr_ratio": 0.1,
            "lr_min": 1e-6,
        }
        | updates
    )


def optimizer(peaks=(0.02, 0.007)):
    return torch.optim.SGD(
        [{"params": [torch.nn.Parameter(torch.ones(2))], "lr": peak} for peak in peaks],
        lr=peaks[0],
        momentum=0.9,
    )


def reference(step, peak, cfg):
    if step < cfg.warmup_steps:
        return peak * step / cfg.warmup_steps
    start = cfg.decay_steps - cfg.wsd_decay_steps
    if step <= start:
        return peak
    if step >= cfg.decay_steps:
        return peak * cfg.wsd_min_lr_ratio
    progress = (step - start) / cfg.wsd_decay_steps
    return peak * (1 - (1 - cfg.wsd_min_lr_ratio) * math.sqrt(progress))


def advance(opt, scheduler):
    for group in opt.param_groups:
        for param in group["params"]:
            param.grad = torch.full_like(param, 0.25)
    opt.step()
    opt.zero_grad(set_to_none=True)
    scheduler.step()


@pytest.mark.parametrize("warmup,tail", ((0, 8), (4, 8), (4, 36)))
@pytest.mark.parametrize("ratio", (0.0, 0.1, 1.0))
def test_complete_trace_matches_formula(warmup, tail, ratio):
    cfg = config(warmup_steps=warmup, wsd_decay_steps=tail, wsd_min_lr_ratio=ratio)
    opt = optimizer()
    scheduler = LIBRARY.build_lr_scheduler(opt, cfg, total_steps=2)
    for step in range(51):
        expected = [reference(step, peak, cfg) for peak in (0.02, 0.007)]
        assert scheduler.get_last_lr() == pytest.approx(expected, rel=1e-13, abs=1e-18)
        assert [group["lr"] for group in opt.param_groups] == scheduler.get_last_lr()
        advance(opt, scheduler)


@pytest.mark.parametrize("split", (0, 2, 12, 35, 44))
@pytest.mark.parametrize("scheduler_first", (False, True))
def test_interrupted_run_matches_parameters_and_lr_trace(split, scheduler_first):
    cfg = config()
    original = optimizer()
    schedule = LIBRARY.build_lr_scheduler(original, cfg, total_steps=2)
    for _ in range(split):
        advance(original, schedule)
    saved_opt, saved_schedule = copy.deepcopy(original.state_dict()), copy.deepcopy(schedule.state_dict())
    resumed = optimizer()
    restored = LIBRARY.build_lr_scheduler(resumed, cfg, total_steps=2)
    for old_group, new_group in zip(original.param_groups, resumed.param_groups, strict=True):
        new_group["params"][0].data.copy_(old_group["params"][0].detach())
    if scheduler_first:
        restored.load_state_dict(saved_schedule)
        resumed.load_state_dict(saved_opt)
    else:
        resumed.load_state_dict(saved_opt)
        restored.load_state_dict(saved_schedule)
    for _ in range(51 - split):
        assert restored.get_last_lr() == schedule.get_last_lr()
        assert [g["lr"] for g in resumed.param_groups] == [g["lr"] for g in original.param_groups]
        advance(original, schedule)
        advance(resumed, restored)
        for original_group, resumed_group in zip(original.param_groups, resumed.param_groups, strict=True):
            torch.testing.assert_close(original_group["params"][0], resumed_group["params"][0], rtol=0, atol=0)


@pytest.mark.parametrize("style", ("cosine", "linear", "wsd"))
@pytest.mark.parametrize("split", (2, 35))
def test_legacy_absolute_floor_resume_preserves_lr_and_parameter_trace(style, split):
    cfg = config(lr_type=style, lr_min=0.001, wsd_decay_steps=8 if style == "wsd" else None)
    original = optimizer()
    schedule = LIBRARY.build_lr_scheduler(original, cfg, total_steps=2)
    for _ in range(split):
        advance(original, schedule)
    saved_opt = copy.deepcopy(original.state_dict())
    saved_schedule = copy.deepcopy(schedule.state_dict())
    # Legacy checkpoints predate the per-group floor representation.
    saved_schedule.pop("minimums")
    resumed = optimizer()
    changed_config = config(lr_type=style, lr_min=0.002, wsd_decay_steps=8 if style == "wsd" else None)
    restored = LIBRARY.build_lr_scheduler(resumed, changed_config, total_steps=2)
    for old_group, new_group in zip(original.param_groups, resumed.param_groups, strict=True):
        new_group["params"][0].data.copy_(old_group["params"][0].detach())
    resumed.load_state_dict(saved_opt)
    restored.load_state_dict(saved_schedule)
    assert restored.minimum == cfg.lr_min
    assert restored.minimums == [cfg.lr_min] * len(resumed.param_groups)
    assert "minimums" not in saved_schedule
    for _ in range(51 - split):
        assert restored.get_last_lr() == schedule.get_last_lr()
        assert [group["lr"] for group in resumed.param_groups] == [group["lr"] for group in original.param_groups]
        advance(original, schedule)
        advance(resumed, restored)
        for original_group, resumed_group in zip(original.param_groups, resumed.param_groups, strict=True):
            torch.testing.assert_close(original_group["params"][0], resumed_group["params"][0], rtol=0, atol=0)
    assert restored.get_last_lr() == [cfg.lr_min] * len(resumed.param_groups)


@pytest.mark.parametrize(
    "changes",
    (
        {"warmup_steps": 3},
        {"decay_steps": 41},
        {"wsd_decay_steps": 7},
        {"wsd_min_lr_ratio": 0.2},
        {"lr_type": "wsd"},
    ),
)
def test_restore_rejects_changed_recipe(changes):
    original = LIBRARY.build_lr_scheduler(optimizer(), config(), total_steps=2)
    restored = LIBRARY.build_lr_scheduler(optimizer(), config(**changes), total_steps=2)
    with pytest.raises(ValueError, match="Cannot resume scheduler with changed"):
        restored.load_state_dict(original.state_dict())


def test_restore_rejects_changed_peaks_and_other_schedule():
    scheduler = LIBRARY.build_lr_scheduler(optimizer(), config(), total_steps=2)
    changed = LIBRARY.build_lr_scheduler(optimizer((0.01, 0.007)), config(), total_steps=2)
    with pytest.raises(ValueError, match="changed base_lrs"):
        changed.load_state_dict(scheduler.state_dict())
    cosine = LIBRARY.build_lr_scheduler(optimizer(), config(lr_type="wsd"), total_steps=2)
    with pytest.raises(ValueError, match="changed style"):
        scheduler.load_state_dict(cosine.state_dict())


@pytest.mark.parametrize("ratio", (-0.1, 1.1, float("nan"), float("inf")))
def test_invalid_relative_floor_rejected(ratio):
    with pytest.raises(ValueError, match="wsd_min_lr_ratio"):
        LIBRARY.build_lr_scheduler(optimizer(), config(wsd_min_lr_ratio=ratio), total_steps=2)


def test_ratio_floor_is_independent_of_absolute_lr_min():
    cfg = config(warmup_steps=0, lr_min=100.0)
    opt = optimizer()
    scheduler = LIBRARY.build_lr_scheduler(opt, cfg, total_steps=2)
    for _ in range(40):
        advance(opt, scheduler)
    assert scheduler.get_last_lr() == pytest.approx([0.002, 0.0007])


def test_config_json_preserves_explicit_schedule_and_horizon():
    from xtuner.v1.config.optim import LRConfig

    cfg = LRConfig(**vars(config()))
    assert LRConfig.model_validate_json(cfg.model_dump_json()) == cfg
    assert cfg.lr_type == "wsd_minus_sqrt" and cfg.decay_steps == 40
    assert LRConfig().lr_type == "constant"
