# Copyright (c) OpenMMLab. All rights reserved.
"""Independent Muon numerical choices and checkpoint resume contracts."""

from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.multiprocessing import spawn

import xtuner.v1.engine.train_engine as engine_module
from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.optim.concept_qwen35_muon import ConceptMuon
from xtuner.v1.optim.muon import (
    Muon,
    _muon_qkv_newton_schulz,
    _muonsplit_newton_schulz,
    ema_momentum,
    fp16_polar_express_5,
)


COEFFICIENTS = (
    (8.3016211071882, -23.542601255350114, 17.192445813932064),
    (4.147091189536151, -2.9426330142019665, 0.5376755640931676),
    (4.130021430252459, -2.9382132186728276, 0.5382772060875889),
    (4.061024755325337, -2.9206730787580946, 0.5409061714108644),
    (3.789967491110737, -2.826338524833549, 0.5466544182984341),
)


def reference_polar(gradient, experts=1, epsilon=1e-7):
    """Independent Polar Express equations with the source GEMM order."""
    value = gradient.float()
    if experts > 1 or value.ndim == 3:
        value = value.reshape(experts, -1, value.shape[-1])
    transpose = value.shape[-2] > value.shape[-1]
    if transpose:
        value = value.mT
    value = (value / value.norm(dim=(-2, -1), keepdim=True).clamp_min(epsilon)).half()
    with torch.autocast(gradient.device.type, enabled=False):
        for a, b, c in COEFFICIENTS:
            gram = value @ value.mT
            if value.ndim == 2:
                polynomial = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                value = torch.addmm(value, polynomial, value, beta=a)
            else:
                polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                value = torch.baddbmm(value, polynomial, value, beta=a)
    value = value.float().mT if transpose else value.float()
    return value.reshape_as(gradient)


def matrix(shape, offset=0, device="cpu"):
    value = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32, device=device).reshape(shape)
    return torch.sin(value * 0.17 + offset) + 0.1


@pytest.mark.parametrize("shape,experts", [((7, 5), 1), ((3, 9), 1), ((12, 5), 3), ((3, 4, 5), 3)])
@pytest.mark.parametrize("scale", [0.0, 1e-9, 1.0])
def test_polar_express_matches_independent_source_equations(shape, experts, scale):
    value = matrix(shape) * scale
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = fp16_polar_express_5(value, num_experts=experts)
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference_polar(value, experts), rtol=0, atol=0)


@pytest.mark.parametrize("nesterov", [False, True])
def test_ema_momentum_stays_fp32_before_communication(nesterov):
    momentum = [torch.zeros(3, 5)]
    expected = momentum[0].clone()
    for index in range(3):
        gradient = matrix((3, 5), index).bfloat16()
        expected.lerp_(gradient.float(), 0.2)
        actual = ema_momentum([gradient], momentum, 0.8, nesterov)[0]
        direction = gradient.float().lerp(expected, 0.8) if nesterov else expected
        assert actual.dtype == torch.float32
        torch.testing.assert_close(momentum[0], expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, direction, rtol=0, atol=0)


DEFAULT_OPTIONS = {
    "momentum_type": "classical",
    "ns_coeff_type": "bf16_quintic_5",
    "fp32_update_scaling": False,
}
SOURCE_OPTIONS = {
    "momentum_type": "ema",
    "ns_coeff_type": "fp16_polar_express_5",
    "fp32_update_scaling": True,
}
OPTION_CASES = [
    dict(zip(DEFAULT_OPTIONS, values, strict=True))
    for values in product(("classical", "ema"), ("bf16_quintic_5", "fp16_polar_express_5"), (False, True))
]
OPTION_IDS = [
    f"{case['momentum_type']}-{case['ns_coeff_type']}-fp32={case['fp32_update_scaling']}" for case in OPTION_CASES
]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"momentum_type": "unknown"},
        {"ns_coeff_type": "unknown"},
        {"ns_coeff_type": "fp16_polar_express_5", "use_triton": True},
        {"ns_coeff_type": "fp16_polar_express_5", "newton_schulz_func": lambda x: x},
        {"momentum_type": "ema", "pre_orthogonalize_fn": lambda x: x},
        {"momentum_type": "ema", "optim_state_dtype": torch.bfloat16},
        {"momentum_type": "ema", "mu": 1.0},
        {"ns_epsilon": 0.0},
        {"ns_epsilon": float("nan")},
    ],
)
def test_invalid_or_conflicting_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Muon([nn.Parameter(torch.ones(3, 4))], **kwargs)


@pytest.mark.parametrize("options", OPTION_CASES, ids=OPTION_IDS)
def test_config_choices_are_independent_and_roundtrip(options):
    cfg = MuonConfig(**options)
    assert MuonConfig.model_validate_json(cfg.model_dump_json()) == cfg
    assert "numerical_version" not in cfg.model_dump()
    for key, value in options.items():
        assert getattr(cfg, key) == value


def test_config_defaults_preserve_existing_arithmetic():
    cfg = MuonConfig()
    assert {key: getattr(cfg, key) for key in DEFAULT_OPTIONS} == DEFAULT_OPTIONS
    assert cfg.ns_epsilon is None


@pytest.mark.parametrize(
    "options", [{"momentum_type": "ema"}, {"ns_coeff_type": "fp16_polar_express_5"}, {"fp32_update_scaling": True}]
)
def test_concept_muon_keeps_its_fixed_recipe(options):
    with pytest.raises(ValueError):
        MuonConfig(concept_muon=True, **options)
    with pytest.raises(ValueError):
        ConceptMuon([nn.Parameter(torch.ones(3, 4))], **options)


@pytest.mark.parametrize("version,expected", [("legacy", DEFAULT_OPTIONS), ("qwen3_v2", SOURCE_OPTIONS)])
def test_saved_config_uses_deprecated_version_as_input_only(version, expected):
    with pytest.warns(DeprecationWarning):
        cfg = MuonConfig(numerical_version=version)
    assert {key: getattr(cfg, key) for key in DEFAULT_OPTIONS} == expected
    assert "numerical_version" not in cfg.model_dump()


def test_saved_config_rejects_conflicting_old_and_new_options():
    with pytest.raises(ValueError):
        MuonConfig(numerical_version="qwen3_v2", fp32_update_scaling=False)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    rendezvous = tmp_path_factory.mktemp("muon_options") / "rendezvous"
    dist.init_process_group("gloo", init_method=rendezvous.as_uri(), rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0])
    finally:
        dist.destroy_process_group()


def build_engine(mesh, options=None, policy="error", betas=(0.8, 0.7), placement=None, dtype=torch.bfloat16):
    model = nn.Module()
    for index, (name, shape) in enumerate((("projection", (7, 5)), ("second", (5, 3)), ("bias", (5,)))):
        model.register_parameter(
            name,
            nn.Parameter(
                distribute_tensor(
                    matrix(shape, index, mesh.device_type).to(dtype), mesh, placement or [Shard(0)] * mesh.ndim
                )
            ),
        )
    optimizer = Muon(
        [
            {"params": [model.projection], "mu": betas[0]},
            {"params": [model.second], "mu": betas[1], "nesterov": False},
            {"params": [model.bias], "algorithm": "adamw", "adamw_foreach": True},
        ],
        **(SOURCE_OPTIONS if options is None else options),
        legacy_momentum_policy=policy,
        mu=betas[0],
        lr=0.02,
        weight_decay=0.1,
        nesterov=True,
        enable_all2all=False,
        optim_state_dtype=torch.float32,
    )
    engine = object.__new__(TrainEngine)
    engine.model, engine.optimizer = model, optimizer
    engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=False)
    engine.has_freeze_params = False
    engine.optim_cfg = SimpleNamespace(fused_grad_clip=False)
    return engine


def update(engine, step):
    for index, parameter in enumerate(engine.model.parameters()):
        gradient = matrix(tuple(parameter.shape), step + index + 0.5, parameter.device.type).to(parameter.dtype)
        parameter.grad = distribute_tensor(gradient, parameter.device_mesh, parameter.placements)
    engine.optimizer.step()
    engine.optimizer.zero_grad(set_to_none=True)


def assert_same(actual, expected):
    assert actual.optimizer.state_dict()["param_groups"] == expected.optimizer.state_dict()["param_groups"]
    for a, b in zip(actual.model.parameters(), expected.model.parameters(), strict=True):
        torch.testing.assert_close(a.to_local(), b.to_local(), rtol=0, atol=0)
        assert actual.optimizer.state[a].keys() == expected.optimizer.state[b].keys()
        for key, value in actual.optimizer.state[a].items():
            other = expected.optimizer.state[b][key]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value.to_local(), other.to_local(), rtol=0, atol=0)
                assert value.dtype == torch.float32 and value.placements == a.placements
            else:
                assert value == other


@pytest.mark.parametrize("options", OPTION_CASES, ids=OPTION_IDS)
@pytest.mark.parametrize("load_args", [False, True])
def test_same_options_public_dcp_preserves_next_update(mesh, tmp_path, monkeypatch, options, load_args):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = build_engine(mesh, options)
    for step in range(2):
        update(source, step)
    source.save_dcp(tmp_path / "checkpoint")
    restored = build_engine(mesh, options)
    restored.load_dcp(tmp_path / "checkpoint", load_args=load_args)
    assert_same(restored, source)
    update(source, 2)
    update(restored, 2)
    assert_same(restored, source)


@pytest.mark.parametrize("load_args", [False, True])
def test_dcp_migration_uses_each_saved_beta_once(mesh, tmp_path, monkeypatch, load_args):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = build_engine(mesh, {**SOURCE_OPTIONS, "momentum_type": "classical"}, betas=(0.6, 0.8))
    update(source, 0)
    source.save_dcp(tmp_path / "legacy")
    restored = build_engine(mesh, policy="convert", betas=(0.9, 0.95))
    restored.load_dcp(tmp_path / "legacy", load_args=load_args)
    for index, (a, b) in enumerate(zip(restored.model.parameters(), source.model.parameters(), strict=True)):
        saved_momentum = source.optimizer.state[b]["momentum"]
        expected = saved_momentum * (1 - (0.6, 0.8)[index]) if index < 2 else saved_momentum
        torch.testing.assert_close(
            restored.optimizer.state[a]["momentum"].to_local(), expected.to_local(), rtol=0, atol=0
        )
        if index == 2:
            torch.testing.assert_close(
                restored.optimizer.state[a]["variance"].to_local(),
                source.optimizer.state[b]["variance"].to_local(),
                rtol=0,
                atol=0,
            )
    assert [group["mu"] for group in restored.optimizer.param_groups[:2]] == ([0.6, 0.8] if load_args else [0.9, 0.95])
    restored.save_dcp(tmp_path / "converted")
    again = build_engine(mesh, betas=tuple(group["mu"] for group in restored.optimizer.param_groups[:2]))
    again.load_dcp(tmp_path / "converted")
    assert_same(again, restored)
    update(again, 1)
    update(restored, 1)
    assert_same(again, restored)


@pytest.mark.parametrize("source_type,target_type", [("classical", "ema"), ("ema", "classical")])
def test_momentum_mismatch_rejected_by_raw_and_dcp_loads(mesh, tmp_path, monkeypatch, source_type, target_type):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = build_engine(mesh, {**SOURCE_OPTIONS, "momentum_type": source_type})
    update(source, 0)
    state = deepcopy(source.optimizer.state_dict())
    target = build_engine(mesh, {**SOURCE_OPTIONS, "momentum_type": target_type})
    with pytest.raises(ValueError):
        target.optimizer.load_state_dict(state)
    source.save_dcp(tmp_path / "checkpoint")
    with pytest.raises(ValueError):
        target.load_dcp(tmp_path / "checkpoint", load_args=False)


@pytest.mark.parametrize("changed", [{"ns_coeff_type": "bf16_quintic_5"}, {"fp32_update_scaling": False}])
def test_checkpoint_arithmetic_change_requires_explicit_load_args_false(mesh, tmp_path, monkeypatch, changed):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = build_engine(mesh)
    update(source, 0)
    source.save_dcp(tmp_path / "checkpoint")
    selected = {**SOURCE_OPTIONS, **changed}
    target = build_engine(mesh, selected)
    with pytest.raises(ValueError):
        target.optimizer.load_state_dict(deepcopy(source.optimizer.state_dict()))
    with pytest.raises(ValueError):
        target.load_dcp(tmp_path / "checkpoint", load_args=True)
    target.load_dcp(tmp_path / "checkpoint", load_args=False)
    for group in target.optimizer.param_groups:
        for key, value in selected.items():
            assert group.get(key, DEFAULT_OPTIONS[key]) == value
    for a, b in zip(target.model.parameters(), source.model.parameters(), strict=True):
        torch.testing.assert_close(
            target.optimizer.state[a]["momentum"].to_local(),
            source.optimizer.state[b]["momentum"].to_local(),
            rtol=0,
            atol=0,
        )


def test_raw_migration_is_nonmutating_and_idempotent(mesh):
    source = build_engine(mesh, {**SOURCE_OPTIONS, "momentum_type": "classical"}, betas=(0.6, 0.8))
    update(source, 0)
    state = deepcopy(source.optimizer.state_dict())
    target = build_engine(mesh, policy="convert")
    prepared = target.optimizer.prepare_checkpoint_load(state, load_args=False)
    twice = target.optimizer.prepare_checkpoint_load(prepared, load_args=False)
    for group in prepared["param_groups"][:2]:
        assert group["momentum_type"] == "ema"
        assert "numerical_version" not in group
    for index, key in enumerate(prepared["state"]):
        value = prepared["state"][key]["momentum"]
        torch.testing.assert_close(value.to_local(), twice["state"][key]["momentum"].to_local(), rtol=0, atol=0)
        original = state["state"][key]["momentum"]
        if index < 2:
            torch.testing.assert_close(
                value.to_local(), (original * (1 - (0.6, 0.8)[index])).to_local(), rtol=0, atol=0
            )
    target.optimizer.load_state_dict(prepared)
    for parameter in target.model.parameters():
        assert target.optimizer.state[parameter]["momentum"].dtype == torch.float32


@pytest.mark.parametrize("layout", ["split", "qkv"])
def test_logical_layout_scaling_stays_fp32(layout):
    value = matrix((12, 5))
    if layout == "split":
        actual = _muonsplit_newton_schulz(
            value,
            1e-7,
            1,
            newton_schulz_func=fp16_polar_express_5,
            split_sizes=(3, 4, 5),
            adjust_lr="rms_norm",
            extra_scale_factor=0.2,
            fp32_scaling=True,
        )
        expected = torch.cat(
            [reference_polar(part).mul(max(part.shape) ** 0.5).mul(0.2) for part in value.split((3, 4, 5))]
        )
    else:
        actual = _muon_qkv_newton_schulz(
            value,
            1e-7,
            1,
            newton_schulz_func=fp16_polar_express_5,
            qkv_split_shapes=(2, 1, 1),
            adjust_lr="rms_norm",
            extra_scale_factor=0.2,
            fp32_scaling=True,
        )
        parts = value.reshape(3, 4, 5).split((2, 1, 1), dim=1)
        expected = torch.cat(
            [
                reference_polar(part.reshape(-1, 5))
                .mul(max(part.reshape(-1, 5).shape) ** 0.5)
                .mul(0.2)
                .reshape_as(part)
                for part in parts
            ],
            dim=1,
        ).reshape_as(value)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def communication_worker(rank, rendezvous, checkpoint_dir, device):
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        engine_module.profile_time_and_memory = lambda _: nullcontext()
        mesh = DeviceMesh(device, [0, 1])
        reduce_scatter = dist.reduce_scatter_tensor
        # Float32 parameters expose update-scaling roundoff; retain the BF16 recipe case too.
        cases = [(options, torch.float32) for options in OPTION_CASES] + [(SOURCE_OPTIONS, torch.bfloat16)]
        for (options, dtype), dim, allow_all2all, layout in product(
            cases, (0, 1), (False, True), ("ordinary", "split", "qkv", "split_tail")
        ):
            shape = (7, 5) if layout == "ordinary" else (13, 5) if layout == "split_tail" else (12, 5)
            values = [matrix(shape, index, device).to(dtype) for index in range(3)]
            params = [nn.Parameter(distribute_tensor(value, mesh, [Shard(dim)])) for value in values]
            layouts = (
                {"muon_split_sizes": {parameter: (3, 4, 5) for parameter in params}}
                if layout in ("split", "split_tail")
                else {"muon_qkv_split_shapes": {parameter: (2, 1, 1) for parameter in params}}
                if layout == "qkv"
                else {}
            )
            optimizer = Muon(
                params,
                **options,
                **layouts,
                nesterov=True,
                mu=0.8,
                lr=0.023,
                weight_decay=0.13,
                extra_scale_factor=0.17,
                enable_all2all=allow_all2all,
                remainder_strategy="agrs",
                optim_state_dtype=torch.float32,
            )
            expected = [value.clone() for value in values]
            buffers = [torch.zeros_like(value, dtype=torch.float32) for value in values]
            ns_dtype = (
                torch.float32
                if options["ns_coeff_type"] == "fp16_polar_express_5"
                or (layout != "ordinary" and options["fp32_update_scaling"])
                or (layout == "split_tail" and options["momentum_type"] == "ema")
                else torch.bfloat16
            )
            case = f"{options}, dtype={dtype}, shard={dim}, all2all={allow_all2all}, layout={layout}"

            def checked_reduce_scatter(output, input, **kwargs):
                # Validate every rank before launching a payload with potentially inconsistent dtypes.
                # Three params on two ranks exercise both a full batch and an idle remainder rank.
                valid = torch.tensor(
                    int(output.dtype == input.dtype == ns_dtype), dtype=torch.int32, device=input.device
                )
                dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=kwargs["group"])
                assert valid.item(), f"Incorrect AGRS output dtype; expected {ns_dtype}: {case}"
                return reduce_scatter(output, input, **kwargs)

            with pytest.MonkeyPatch.context() as monkeypatch:
                monkeypatch.setattr(dist, "reduce_scatter_tensor", checked_reduce_scatter)
                for step in range(2):
                    for index, parameter in enumerate(params):
                        gradient = matrix(shape, step + index + 0.5, device).to(dtype)
                        parameter.grad = distribute_tensor(gradient, mesh, [Shard(dim)])
                        direction = reference_direction(gradient, buffers[index], 0.8, True, options["momentum_type"])
                        delta = reference_scaled_update(direction, options, layout)
                        expected[index].mul_(1 - torch.tensor(0.023) * torch.tensor(0.13)).sub_(delta)
                    optimizer.step()
                    for index, (parameter, value) in enumerate(zip(params, expected, strict=True)):
                        target = distribute_tensor(value, mesh, [Shard(dim)])
                        torch.testing.assert_close(parameter.to_local(), target.to_local(), rtol=0, atol=0, msg=case)
                        momentum = distribute_tensor(buffers[index], mesh, [Shard(dim)])
                        torch.testing.assert_close(
                            optimizer.state[parameter]["momentum"].to_local(),
                            momentum.to_local(),
                            rtol=0,
                            atol=0,
                            msg=case,
                        )
        # Public DCP with two real ranks and uneven shards.
        source = build_engine(mesh)
        update(source, 0)
        source.save_dcp(Path(checkpoint_dir))
        restored = build_engine(mesh)
        restored.load_dcp(Path(checkpoint_dir))
        assert_same(restored, source)
        update(source, 1)
        update(restored, 1)
        assert_same(restored, source)
    finally:
        dist.destroy_process_group()


def test_muon_options_cpu_communication_and_dcp(tmp_path):
    spawn(communication_worker, args=((tmp_path / "rdv").as_uri(), str(tmp_path / "checkpoint"), "cpu"), nprocs=2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA GPUs are required")
def test_muon_options_cuda_communication_and_dcp(tmp_path):
    spawn(communication_worker, args=((tmp_path / "rdv").as_uri(), str(tmp_path / "checkpoint"), "cuda"), nprocs=2)


@pytest.mark.parametrize(
    "group",
    [
        {"momentum_type": "unknown"},
        {"ns_coeff_type": "unknown"},
        {"momentum_format": "future"},
        {"mu": 1.0},
        {"mu": float("nan")},
        {"ns_epsilon": 0.0},
        {"ns_epsilon": float("inf")},
    ],
)
def test_invalid_group_options_are_rejected(group):
    with pytest.raises(ValueError):
        Muon([{**group, "params": [nn.Parameter(torch.ones(3, 4))]}], **SOURCE_OPTIONS)


@pytest.mark.parametrize(
    "metadata",
    [
        {"momentum_format": "future"},
        {"numerical_version": "legacy", "momentum_format": "ema_v1"},
        {"numerical_version": "qwen3_v2"},
        {"numerical_version": "future"},
        {"momentum_type": "future"},
        {"ns_coeff_type": "future"},
        {"numerical_version": "qwen3_v2", "momentum_format": "ema_v1", "momentum_type": "classical"},
    ],
)
@pytest.mark.parametrize("options", [DEFAULT_OPTIONS, SOURCE_OPTIONS])
def test_checkpoint_rejects_unknown_or_conflicting_metadata(mesh, metadata, options):
    source = build_engine(mesh, DEFAULT_OPTIONS)
    state = source.optimizer.state_dict()
    for group in state["param_groups"]:
        for key in (*DEFAULT_OPTIONS, "momentum_format", "numerical_version", "ns_epsilon"):
            group.pop(key, None)
    state["param_groups"][0].update(metadata)
    restored = build_engine(mesh, options, policy="convert")
    with pytest.raises(ValueError):
        restored.optimizer.prepare_checkpoint_load(state)


def historical_groups(groups, format_name):
    """Recreate the metadata of saved checkpoints from before this API
    change."""
    for group in groups:
        for key in (*DEFAULT_OPTIONS, "momentum_format", "numerical_version"):
            group.pop(key, None)
        if format_name == "untagged":
            group.pop("ns_epsilon", None)
        else:
            group["momentum_format"] = "ema_v1"
            if format_name == "versioned":
                group["numerical_version"] = "qwen3_v2"


@pytest.mark.parametrize("format_name", ["untagged", "versioned", "ema_only"])
@pytest.mark.parametrize("load_args", [False, True])
def test_historical_raw_and_public_dcp_preserve_next_update(mesh, tmp_path, monkeypatch, format_name, load_args):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    options = DEFAULT_OPTIONS if format_name == "untagged" else SOURCE_OPTIONS
    source = build_engine(mesh, options)
    update(source, 0)
    state = deepcopy(source.optimizer.state_dict())
    historical_groups(state["param_groups"], format_name)
    raw = build_engine(mesh, options)
    for a, b in zip(raw.model.parameters(), source.model.parameters(), strict=True):
        with torch.no_grad():
            a.copy_(b)
    raw.optimizer.load_state_dict(state)
    assert_same(raw, source)
    original_groups = [dict(group) for group in source.optimizer.param_groups]
    try:
        historical_groups(source.optimizer.param_groups, format_name)
        source.save_dcp(tmp_path / "checkpoint")
    finally:
        for group, original in zip(source.optimizer.param_groups, original_groups, strict=True):
            group.clear()
            group.update(original)
    restored = build_engine(mesh, options)
    restored.load_dcp(tmp_path / "checkpoint", load_args=load_args)
    assert_same(restored, source)
    for engine in (source, raw, restored):
        update(engine, 1)
    assert_same(raw, source)
    assert_same(restored, source)


@pytest.mark.parametrize("coeff_type", ["bf16_quintic_5", "fp16_polar_express_5"])
def test_ns_norm_floor_is_independent_of_adamw_epsilon(coeff_type):
    parameter = nn.Parameter(torch.ones(3, 4))
    optimizer = Muon([parameter], ns_coeff_type=coeff_type, epsilon=1e-2, ns_epsilon=1e-7)
    assert optimizer.param_groups[0]["epsilon"] == 1e-2
    assert optimizer.param_groups[0]["ns_epsilon"] == 1e-7


def reference_quintic(gradient, epsilon=1e-8, experts=1):
    """Historical BF16 polynomial in independently written tensor equations."""
    coefficients = (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    )
    value = gradient.float().reshape(experts, -1, gradient.shape[-1])
    transpose = value.shape[-2] > value.shape[-1]
    if transpose:
        value = value.mT
    value = (value / value.norm(dim=(-2, -1), keepdim=True).clamp_min(epsilon)).bfloat16()
    for a, b, c in coefficients:
        gram = value @ value.mT
        polynomial = b * gram + c * (gram @ gram)
        value = a * value + polynomial @ value
    if transpose:
        value = value.mT
    return value.reshape_as(gradient)


def reference_direction(gradient, buffer, beta, nesterov, momentum_type):
    if momentum_type == "ema":
        buffer.lerp_(gradient.float(), 1 - beta)
        return gradient.float().lerp(buffer, beta) if nesterov else buffer.clone()
    buffer.mul_(torch.tensor(beta)).add_(gradient.float())
    return (buffer * torch.tensor(beta) + gradient.float() if nesterov else buffer).bfloat16()


def reference_scaled_update(direction, options, layout):
    orthogonalize = reference_polar if options["ns_coeff_type"] == "fp16_polar_express_5" else reference_quintic
    fp32 = options["fp32_update_scaling"]
    lr = torch.tensor(0.023)

    def scale(value, rows, cols):
        if fp32:
            return value.float().mul(max(rows, cols) ** 0.5).mul(0.17)
        return value.mul(0.17 * max(rows, cols) ** 0.5)

    if layout == "ordinary":
        result = orthogonalize(direction)
        if fp32:
            return scale(result, *direction.shape).mul(lr)
        return result.mul(lr * (0.17 * max(direction.shape) ** 0.5))
    if layout in ("split", "split_tail"):
        result = torch.cat([scale(orthogonalize(part), *part.shape) for part in direction[:12].split((3, 4, 5))])
        if layout == "split_tail":
            result = torch.cat([result, torch.zeros_like(direction[12:])])
    else:
        parts = direction.reshape(3, 4, 5).split((2, 1, 1), dim=1)
        result = torch.cat(
            [scale(orthogonalize(part.reshape(-1, 5)), part.numel() // 5, 5).reshape_as(part) for part in parts], dim=1
        ).reshape_as(direction)
    return result.float().mul(lr) if fp32 else result.mul(lr)


@pytest.mark.parametrize("options", [None, *OPTION_CASES], ids=["implicit-defaults", *OPTION_IDS])
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("layout", ["ordinary", "split", "qkv"])
def test_independent_options_match_full_update_equations(mesh, options, nesterov, layout):
    """Exercise actual optimizer dispatch so no selector silently enables
    another."""
    shape = (7, 5) if layout == "ordinary" else (12, 5)
    expected = matrix(shape)
    parameter = nn.Parameter(distribute_tensor(expected.clone(), mesh, [Shard(0)]))
    layouts = (
        {"muon_split_sizes": {parameter: (3, 4, 5)}}
        if layout == "split"
        else {"muon_qkv_split_shapes": {parameter: (2, 1, 1)}}
        if layout == "qkv"
        else {}
    )
    selected = DEFAULT_OPTIONS if options is None else options
    optimizer = Muon(
        [parameter],
        **({} if options is None else options),
        **layouts,
        optim_state_dtype=torch.float32,
        mu=0.8,
        lr=0.023,
        weight_decay=0.13,
        extra_scale_factor=0.17,
        nesterov=nesterov,
    )
    buffer = torch.zeros_like(expected)
    for step in range(3):
        gradient = matrix(shape, step + 0.37)
        parameter.grad = distribute_tensor(gradient, mesh, [Shard(0)])
        direction = reference_direction(gradient, buffer, 0.8, nesterov, selected["momentum_type"])
        delta = reference_scaled_update(direction, selected, layout)
        expected.mul_(1 - torch.tensor(0.023) * torch.tensor(0.13)).sub_(delta)
        optimizer.step()
        torch.testing.assert_close(parameter.to_local(), expected, rtol=0, atol=0)
        torch.testing.assert_close(optimizer.state[parameter]["momentum"].to_local(), buffer, rtol=0, atol=0)


@pytest.mark.parametrize("options", OPTION_CASES, ids=OPTION_IDS)
def test_config_build_forwards_options_to_actual_update(mesh, options):
    class MatrixModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(n_routed_experts=1)
            self.projection = nn.Parameter(distribute_tensor(matrix((7, 5)), mesh, [Shard(0)]))

        def trainable_parameters(self):
            return list(self.named_parameters())

    model = MatrixModel()
    optimizer = MuonConfig(
        **options, momentum=0.8, lr=0.023, weight_decay=0.13, extra_scale_factor=0.17, nesterov=True
    ).build(model)
    gradient = matrix((7, 5), 0.37)
    model.projection.grad = distribute_tensor(gradient, mesh, [Shard(0)])
    expected = model.projection.detach().to_local().clone()
    buffer = torch.zeros_like(expected)
    direction = reference_direction(gradient, buffer, 0.8, True, options["momentum_type"])
    expected.mul_(1 - torch.tensor(0.023) * torch.tensor(0.13)).sub_(
        reference_scaled_update(direction, options, "ordinary")
    )
    optimizer.step()
    torch.testing.assert_close(model.projection.to_local(), expected, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state[model.projection]["momentum"].to_local(), buffer, rtol=0, atol=0)


@pytest.mark.parametrize("coeff_type", ["bf16_quintic_5", "fp16_polar_express_5"])
def test_explicit_ns_floor_reaches_selected_kernel(mesh, coeff_type):
    initial = matrix((3, 5))
    parameter = nn.Parameter(distribute_tensor(initial.clone(), mesh, [Shard(0)]))
    gradient = torch.full_like(initial, 1e-9)
    parameter.grad = distribute_tensor(gradient, mesh, [Shard(0)])
    optimizer = Muon(
        [parameter],
        ns_coeff_type=coeff_type,
        epsilon=1e-2,
        ns_epsilon=1e-7,
        lr=0.1,
        weight_decay=0,
        adjust_lr="none",
        nesterov=False,
    )
    reference = reference_polar if coeff_type == "fp16_polar_express_5" else reference_quintic
    expected = initial - reference(gradient.bfloat16(), epsilon=1e-7).mul(torch.tensor(0.1))
    optimizer.step()
    torch.testing.assert_close(parameter.to_local(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_native_ns_cuda_graph_replays_new_input_without_overwriting_previous_output():
    param = nn.Parameter(torch.ones(16, 8, device="cuda"))
    native = Muon([param])._newton_schulz_func
    replay = Muon([param], ns_cuda_graph=True)._newton_schulz_func
    for experts in (1, 2):
        first = matrix((16, 8), device="cuda")
        second = matrix((16, 8), offset=0.3, device="cuda")
        previous = replay(first, num_experts=experts)
        actual = replay(second, num_experts=experts)
        assert torch.equal(actual, native(second, num_experts=experts))
        assert torch.equal(previous, native(first, num_experts=experts))
    assert len(replay.graphs) == 2
