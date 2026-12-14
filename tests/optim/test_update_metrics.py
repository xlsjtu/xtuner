"""Real optimizer directions, exact observation invariance and sharded reductions."""

import copy
import json
import math
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.multiprocessing import spawn

from xtuner.v1.config.optim import AdamWConfig
from xtuner.v1.optim.muon import Muon
from xtuner.v1.optim.update_metrics import OptimizerMetricsConfig, OptimizerMetricsRecorder


def rms(value):
    return value.double().square().mean().sqrt().item()


def read(directory):
    return [json.loads(line) for line in (Path(directory) / "updates.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adamw_qurw_zero_lr_missing_grad_and_observation_invariance(tmp_path, dtype):
    model = nn.Linear(4, 3).to(dtype)
    reference = copy.deepcopy(model)
    kwargs = dict(lr=5e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=True)
    optimizer = torch.optim.AdamW(model.parameters(), **kwargs)
    control = torch.optim.AdamW(reference.parameters(), **kwargs)
    recorder = OptimizerMetricsRecorder(model, optimizer, OptimizerMetricsConfig(chunk_elements=3), tmp_path)
    for step, lr in enumerate((0.0, 5e-4, 2e-4), 1):
        optimizer.param_groups[0]["lr"] = control.param_groups[0]["lr"] = lr
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        for (_, p), (_, other) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
            p.grad = torch.linspace(0.1, 0.7, p.numel()).reshape_as(p).to(dtype)
            other.grad = p.grad.clone()
        if step == 3:
            model.bias.grad = reference.bias.grad = None
        rng = torch.random.get_rng_state().clone()
        with recorder.update(step, 3, torch.tensor(1.0)):
            optimizer.step()
            optimizer.zero_grad()
        control.step()
        control.zero_grad()
        torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
        for parameter, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
            for key, value in optimizer.state[parameter].items():
                torch.testing.assert_close(value, control.state[expected][key], rtol=0, atol=0)
        row = read(tmp_path)[-1]["metrics"]
        for name, parameter in model.named_parameters():
            assert row[f"weight_rms/{name}"] == pytest.approx(rms(before[name]), rel=1e-12)
            assert row[f"total_update_rms/{name}"] == pytest.approx(
                rms(parameter.double() - before[name].double()), abs=1e-12
            )
            if step == 3 and name == "bias":
                assert row[f"update_direction_rms/{name}"] == row[f"optimizer_update_rms/{name}"] == 0
                continue
            state = optimizer.state[parameter]
            q = state["exp_avg"] / (state["exp_avg_sq"].sqrt() / math.sqrt(1 - 0.95**step) + 1e-8) / (1 - 0.9**step)
            assert row[f"update_direction_rms/{name}"] == pytest.approx(rms(q), rel=1e-7)
            assert row[f"optimizer_update_rms/{name}"] == pytest.approx(lr * rms(q), abs=1e-12)
    assert read(tmp_path)[0]["metrics"]["update_direction_rms/weight"] > 0
    assert read(tmp_path)[0]["metrics"]["total_update_rms/weight"] == 0
    recorder.close()


def reference_polar(gradient, experts=1):
    value = gradient.float().reshape(experts, -1, gradient.shape[-1])
    transpose = value.shape[-2] > value.shape[-1]
    if transpose:
        value = value.mT
    value = (value / value.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)).half()
    for a, b, c in (
        (8.3016211071882, -23.542601255350114, 17.192445813932064),
        (4.147091189536151, -2.9426330142019665, 0.5376755640931676),
        (4.130021430252459, -2.9382132186728276, 0.5382772060875889),
        (4.061024755325337, -2.9206730787580946, 0.5409061714108644),
        (3.789967491110737, -2.826338524833549, 0.5466544182984341),
    ):
        gram = value @ value.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        value = torch.baddbmm(value, polynomial, value, beta=a)
    return (value.mT if transpose else value).float().reshape_as(gradient)


def _worker(rank, world, rendezvous, directory):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world, timeout=timedelta(seconds=180)
    )
    try:
        mesh = DeviceMesh("cpu", list(range(world)))
        model = nn.Module()
        full = {}
        for i in range(2):
            value = torch.sin(torch.arange(48, dtype=torch.float32).reshape(12, 4) * 0.17 + i)
            model.register_parameter(f"matrix{i}", nn.Parameter(distribute_tensor(value, mesh, [Shard(0)])))
            full[f"matrix{i}"] = value
        model.register_parameter("bias", nn.Parameter(distribute_tensor(torch.ones(4), mesh, [Replicate()])))

        def optimizer(parameters):
            return Muon(
                [dict(params=parameters[:2], num_experts=3), dict(params=parameters[2:], algorithm="adamw")],
                lr=5e-4,
                weight_decay=0.1,
                mu=0.95,
                nesterov=True,
                adjust_lr="rms_norm",
                extra_scale_factor=0.18,
                momentum_type="ema",
                ns_coeff_type="fp16_polar_express_5",
                fp32_update_scaling=True,
            )

        control_model = copy.deepcopy(model)
        opt = optimizer(list(model.parameters()))
        control = optimizer(list(control_model.parameters()))
        recorder = OptimizerMetricsRecorder(model, opt, OptimizerMetricsConfig(chunk_elements=7), directory)
        gradients = {}
        for index, ((name, p), other) in enumerate(
            zip(model.named_parameters(), control_model.parameters(), strict=True)
        ):
            g = torch.cos(torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape) * 0.11 + index)
            gradients[name] = g
            p.grad = distribute_tensor(g, mesh, p.placements)
            other.grad = p.grad.clone()
        with recorder.update(1, 1, torch.tensor(1.0)):
            opt.step()
            opt.zero_grad()
        control.step()
        control.zero_grad()
        for p, other in zip(model.parameters(), control_model.parameters(), strict=True):
            torch.testing.assert_close(p.to_local(), other.to_local(), rtol=0, atol=0)
        recorder.close()
        if rank == 0:
            row = read(directory)[0]["metrics"]
            for name in ("matrix0", "matrix1"):
                g = gradients[name]
                momentum = torch.zeros_like(g).lerp_(g, 0.05)
                direction = reference_polar(g.lerp(momentum, 0.95), experts=3) * 2 * 0.18
                assert row[f"update_direction_rms/{name}"] == pytest.approx(rms(direction), rel=2e-5)
                assert row[f"optimizer_update_rms/{name}"] == pytest.approx(rms(direction * 5e-4), rel=2e-5)
                assert row[f"weight_rms/{name}"] == pytest.approx(rms(full[name]), rel=1e-12)
            assert row["weight_rms/bias"] == 1.0
            assert 0.9 < row["update_direction_rms/bias"] < 1.1
            entries = json.loads((Path(directory) / "parameters.json").read_text())["parameters"]
            assert {e["algorithm"] for e in entries} == {"muon", "adamw"}
    finally:
        dist.destroy_process_group()


def test_muon_actual_directions_shards_replication_and_invariance(tmp_path):
    spawn(_worker, args=(2, str(tmp_path / "rdzv"), str(tmp_path / "metrics")), nprocs=2, join=True)


def test_interval_skips_and_checkpoint_logical_steps(tmp_path):
    model = nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters())
    recorder = OptimizerMetricsRecorder(model, opt, OptimizerMetricsConfig(interval=10), tmp_path)
    for step, norm in ((1, 1.0), (2, 1.0), (10, float("nan")), (11, 1.0), (12, 1.0)):
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        with recorder.update(step, 12, torch.tensor(norm)):
            if math.isfinite(norm):
                opt.step()
            opt.zero_grad()
    recorder.close()
    rows = read(tmp_path)
    assert [v["step"] for v in rows] == [1, 10, 12]
    assert rows[1]["skipped"] and rows[1]["metrics"] == {} and rows[1]["grad_norm"] is None


@pytest.mark.parametrize("tied", [False, True])
def test_adamw_explicit_head_decay(monkeypatch, tied):
    model = nn.Module()
    model.embed_tokens = nn.Embedding(8, 4)
    model.lm_head = nn.Linear(4, 8, bias=False)
    if tied:
        model.lm_head.weight = model.embed_tokens.weight
    model.trainable_parameters = lambda: list(model.named_parameters())
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    opt = AdamWConfig(weight_decay=0.1, embedding_weight_decay=0.03, lm_head_weight_decay=0).build(model)
    groups = {id(p): g for g in opt.param_groups for p in g["params"]}
    assert groups[id(model.lm_head.weight)]["weight_decay"] == 0
    assert groups[id(model.embed_tokens.weight)]["weight_decay"] == (0 if tied else 0.03)


def test_adamw_override_precedence_and_shared_alias_conflicts(monkeypatch):
    model = nn.Module()
    model.norm = nn.LayerNorm(4)
    model.embed_tokens = nn.Embedding(8, 4)
    model.lm_head = nn.Linear(4, 8, bias=False)
    model.lm_head.weight = model.embed_tokens.weight
    model.trainable_parameters = lambda: list(model.named_parameters())
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    cfg = AdamWConfig(
        weight_decay=0.1,
        one_d_weight_decay=0,
        lm_head_weight_decay=0,
        param_overrides={r"^norm.weight$": dict(algorithm="adamw", weight_decay=0.1)},
    )
    optimizer = cfg.build(model)
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    assert groups[id(model.norm.weight)]["weight_decay"] == 0.1
    assert groups[id(model.norm.bias)]["weight_decay"] == 0
    assert groups[id(model.lm_head.weight)]["weight_decay"] == 0
    with pytest.raises(ValueError, match="must use AdamW"):
        AdamWConfig(param_overrides={"norm": {"algorithm": "muon"}})
    with pytest.raises(ValueError, match="Invalid parameter override pattern"):
        AdamWConfig(param_overrides={"[": {"weight_decay": 0}})
    with pytest.raises(ValueError, match="Conflicting parameter overrides"):
        AdamWConfig(param_overrides={"embed_tokens": {"weight_decay": 0}, "lm_head": {"weight_decay": 0.1}}).build(
            model
        )
