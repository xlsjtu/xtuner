# Copyright (c) OpenMMLab. All rights reserved.
"""Real DCP regressions for optimizers whose state is initialized lazily."""

from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.multiprocessing import spawn

import xtuner.v1.engine.train_engine as engine_module
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.optim.concept_qwen35_muon import ConceptMuon
from xtuner.v1.optim.muon import Muon


@pytest.fixture
def cpu_mesh(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0])
    finally:
        dist.destroy_process_group()


def make_engine(mesh, kind, state_dtype, placement=Shard(0)):
    model = nn.Module()
    for name, shape, trainable in (
        ("projection", (7, 4), True),
        ("bias", (4,), True),
        ("unused", (4, 4), True),
        ("frozen", (4, 4), False),
    ):
        value = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape) / 64 + 0.1
        param = nn.Parameter(distribute_tensor(value.to(torch.bfloat16), mesh, [placement]), requires_grad=trainable)
        model.register_parameter(name, param)
    groups = [
        {"params": [model.projection, model.unused, model.frozen]},
        {"params": [model.bias], "algorithm": "adamw"},
    ]
    kwargs = {"optim_state_dtype": state_dtype, "adjust_lr": "none"}
    if kind == "concept":
        optimizer = ConceptMuon(
            groups,
            muon_split_sizes={model.projection: (5,)},
            muon_adamw_ranges={model.projection: (5, 7)},
            **kwargs,
        )
    else:
        optimizer = Muon(groups, **kwargs)
    engine = object.__new__(TrainEngine)
    engine.model = model
    engine.optimizer = optimizer
    engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=False)
    engine.has_freeze_params = True
    engine.optim_cfg = SimpleNamespace(fused_grad_clip=False)
    return engine


def update(engine, include_unused=False):
    for name, param in engine.model.named_parameters():
        if param.requires_grad and (name != "unused" or include_unused):
            param.grad = torch.full_like(param, 0.125)
    engine.optimizer.step()
    engine.optimizer.zero_grad(set_to_none=True)


def assert_same_run(actual, expected):
    for actual_param, expected_param in zip(actual.model.parameters(), expected.model.parameters()):
        torch.testing.assert_close(actual_param.to_local(), expected_param.to_local(), rtol=0, atol=0)
        if not actual_param.requires_grad:
            # DCP excludes frozen optimizer entries even when model weights are saved.
            assert "momentum" not in actual.optimizer.state[actual_param]
            continue
        actual_state = actual.optimizer.state[actual_param]
        expected_state = expected.optimizer.state[expected_param]
        assert actual_state.keys() == expected_state.keys()
        for key, value in actual_state.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value.to_local(), expected_state[key].to_local(), rtol=0, atol=0)
                assert value.dtype == expected_state[key].dtype
                assert value.placements == actual_param.placements
            else:
                assert value == expected_state[key]
    assert [g["step"] for g in actual.optimizer.param_groups] == [g["step"] for g in expected.optimizer.param_groups]


@pytest.mark.parametrize("kind,state_dtype", [("muon", None), ("muon", torch.float32), ("concept", torch.float32)])
@pytest.mark.parametrize("placement", [Shard(0), Replicate()])
def test_checkpoint_preparation_is_idempotent(cpu_mesh, kind, state_dtype, placement):
    engine = make_engine(cpu_mesh, kind, state_dtype, placement)
    optimizer = engine.optimizer
    params_before = [param.detach().to_local().clone() for param in engine.model.parameters()]
    optimizer.initialize_state_for_checkpoint()
    for param, before in zip(engine.model.parameters(), params_before):
        torch.testing.assert_close(param.to_local(), before, rtol=0, atol=0)
        assert param.grad is None
        state = optimizer.state[param]
        if not param.requires_grad:
            assert "momentum" not in state
            continue
        expected_keys = {"momentum", "variance"} if param is engine.model.bias else {"momentum"}
        if kind == "concept" and param is engine.model.projection:
            expected_keys.update(("gate_momentum", "gate_variance"))
            assert state["gate_step"] == 0
        for key in expected_keys:
            value = state[key]
            assert value.dtype == (state_dtype or param.dtype)
            assert value.shape == param.shape
            assert value.placements == param.placements
            assert value.device_mesh == param.device_mesh
            assert torch.count_nonzero(value.to_local()) == 0
            # Existing nonzero state must survive another preparation unchanged.
            value.fill_(0.25)
    states_before = {id(param): dict(optimizer.state[param]) for param in engine.model.parameters()}
    optimizer.initialize_state_for_checkpoint()
    for param in engine.model.parameters():
        for key, value in states_before[id(param)].items():
            assert optimizer.state[param][key] is value
            if isinstance(value, torch.Tensor):
                assert torch.all(value.to_local() == 0.25)
    assert all(group["step"] == 0 for group in optimizer.param_groups)


def check_dcp_roundtrip(mesh, kind, state_dtype, saved_steps, checkpoint_dir):
    source = make_engine(mesh, kind, state_dtype)
    for _ in range(saved_steps):
        update(source)
    state = source._get_dcp_state_dict(cpu_offload=False)
    dcp.save(state, checkpoint_id=checkpoint_dir)

    restored = make_engine(mesh, kind, state_dtype)
    model_before = [param.detach().to_local().clone() for param in restored.model.parameters()]
    destinations = restored._get_dcp_state_dict(cpu_offload=False)
    # DCP must see actual buffer destinations before loading, including parameters
    # which have never received a gradient. Empty state entries are insufficient.
    for name in ("projection", "bias", "unused"):
        assert "momentum" in destinations["optimizer"]["state"][name]
    if kind == "concept":
        assert "gate_momentum" in destinations["optimizer"]["state"]["projection"]
    for param, before in zip(restored.model.parameters(), model_before):
        torch.testing.assert_close(param.to_local(), before, rtol=0, atol=0)
    assert all(group["step"] == 0 for group in restored.optimizer.param_groups)

    dcp.load(destinations, checkpoint_id=checkpoint_dir)
    set_model_state_dict(restored.model, destinations["model"])
    set_optimizer_state_dict(restored.model, restored.optimizer, destinations["optimizer"])
    assert_same_run(restored, source)
    update(source, include_unused=True)
    update(restored, include_unused=True)
    assert_same_run(restored, source)


@pytest.mark.parametrize("kind,state_dtype", [("muon", None), ("muon", torch.float32), ("concept", torch.float32)])
@pytest.mark.parametrize("saved_steps", [0, 2])
def test_dcp_resume_preserves_next_update(cpu_mesh, tmp_path, monkeypatch, kind, state_dtype, saved_steps):
    # The profiling helper assumes accelerator memory statistics. Only profiling
    # is replaced; optimizer, engine collection, DCP save/load and updates are real.
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    check_dcp_roundtrip(cpu_mesh, kind, state_dtype, saved_steps, tmp_path / "checkpoint")


@pytest.mark.parametrize("kind", ["muon", "concept"])
def test_packed_optimizer_state_preserves_fp32(cpu_mesh, kind):
    source = make_engine(cpu_mesh, kind, torch.float32)
    update(source)
    source.optimizer.initialize_state_for_checkpoint()
    restored = make_engine(cpu_mesh, kind, torch.float32)
    restored.model.load_state_dict(source.model.state_dict())
    # The regular optimizer API uses integer IDs, unlike DCP's parameter names.
    restored.optimizer.load_state_dict(deepcopy(source.optimizer.state_dict()))
    assert_same_run(restored, source)
    update(source, include_unused=True)
    update(restored, include_unused=True)
    assert_same_run(restored, source)


def test_weights_only_collection_keeps_optimizer_lazy(cpu_mesh, monkeypatch):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    engine = make_engine(cpu_mesh, "concept", torch.float32)
    state = engine._get_dcp_state_dict(cpu_offload=False, save_optimizer=False)
    assert "optimizer" not in state
    assert all("momentum" not in value for value in engine.optimizer.state.values())
    assert all("gate_momentum" not in value for value in engine.optimizer.state.values())


def sharded_checkpoint_worker(rank, rendezvous, checkpoint_dir):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        engine_module.profile_time_and_memory = lambda _: nullcontext()
        mesh = DeviceMesh("cpu", [0, 1])
        # Seven projection rows exercise uneven shards and a rank with no gate rows.
        for kind in ("muon", "concept"):
            check_dcp_roundtrip(mesh, kind, torch.float32, 2, f"{checkpoint_dir}/{kind}")
    finally:
        dist.destroy_process_group()


def test_dcp_resume_with_uneven_shards(tmp_path):
    spawn(sharded_checkpoint_worker, args=(str(tmp_path / "rendezvous"), str(tmp_path / "checkpoint")), nprocs=2)


@pytest.mark.parametrize("kind", ["muon", "concept"])
@pytest.mark.parametrize("load_states,load_args", [(True, False), (True, True), (False, True), (False, False)])
@pytest.mark.parametrize("tied", [False, True])
def test_engine_load_dcp_group_options(cpu_mesh, tmp_path, monkeypatch, kind, load_states, load_args, tied):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, kind, torch.float32)
    restored = make_engine(cpu_mesh, kind, torch.float32)
    if tied:
        source.model.register_parameter("projection_alias", source.model.projection)
        restored.model.register_parameter("projection_alias", restored.model.projection)
    for index, group in enumerate(source.optimizer.param_groups):
        group.update(lr=0.02 * (index + 1), weight_decay=0.1 * (index + 1))
    for _ in range(2):
        update(source, include_unused=True)
    checkpoint_dir = tmp_path / "checkpoint"
    source.save_dcp(checkpoint_dir)
    for index, group in enumerate(restored.optimizer.param_groups):
        group.update(lr=0.003 * (index + 1), weight_decay=0.03 * (index + 1), mu=0.8, beta1=0.7, beta2=0.9)
    current_groups = deepcopy(restored.optimizer.state_dict()["param_groups"])
    saved_groups = source.optimizer.state_dict()["param_groups"]

    restored.load_dcp(checkpoint_dir, load_states=load_states, load_args=load_args)
    expected_groups = saved_groups if load_args else current_groups
    for group, expected in zip(restored.optimizer.param_groups, expected_groups):
        for key in ("lr", "weight_decay", "mu", "beta1", "beta2", "algorithm"):
            assert group[key] == expected[key]
        # Existing load_args=True semantics retain saved group steps even when
        # per-parameter state is explicitly reset. Both False is weights-only.
        assert group["step"] == (2 if load_states or load_args else 0)
    for name, param in restored.model.named_parameters():
        torch.testing.assert_close(param.to_local(), getattr(source.model, name).to_local(), rtol=0, atol=0)
    if tied:
        assert restored.model.projection_alias is restored.model.projection

    if load_states:
        # A reference with the same saved history and selected group arguments
        # must give exactly the same next update, including ConceptMuon gates.
        if not load_args:
            for group, current in zip(source.optimizer.param_groups, current_groups):
                group.update({key: value for key, value in current.items() if key not in ("params", "step")})
        assert_same_run(restored, source)
        update(source, include_unused=True)
        update(restored, include_unused=True)
        assert_same_run(restored, source)
    else:
        reference = make_engine(cpu_mesh, kind, torch.float32)
        if tied:
            reference.model.register_parameter("projection_alias", reference.model.projection)
        reference.model.load_state_dict(source.model.state_dict())
        for group, expected in zip(reference.optimizer.param_groups, expected_groups):
            group.update({key: value for key, value in expected.items() if key != "params"})
        for param, state in restored.optimizer.state.items():
            for key in ("momentum", "variance", "gate_momentum", "gate_variance"):
                if key in state:
                    assert torch.count_nonzero(state[key].to_local()) == 0
            assert state.get("gate_step", 0) == 0
        update(reference, include_unused=True)
        update(restored, include_unused=True)
        assert_same_run(restored, reference)


@pytest.mark.parametrize("mismatch", ["membership", "order", "algorithm", "count"])
def test_engine_load_dcp_rejects_incompatible_groups(cpu_mesh, tmp_path, monkeypatch, mismatch):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, "muon", torch.float32)
    update(source, include_unused=True)
    if mismatch == "algorithm":
        # Keep buffers/destinations compatible, isolating algorithm validation.
        source.optimizer.param_groups[0]["algorithm"] = "adamw"
        for param in source.optimizer.param_groups[0]["params"]:
            if param.requires_grad:
                source.optimizer.state[param]["variance"] = torch.zeros_like(param, dtype=torch.float32)
    if mismatch == "count":
        source.optimizer.add_param_group({"params": []})
    checkpoint_dir = tmp_path / "checkpoint"
    source.save_dcp(checkpoint_dir)
    restored = make_engine(cpu_mesh, "muon", torch.float32)
    if mismatch == "membership":
        # Frozen parameters have no buffers to confuse the DCP shape checks.
        frozen = restored.optimizer.param_groups[0]["params"].pop()
        restored.optimizer.param_groups[1]["params"].append(frozen)
    if mismatch == "order":
        restored.optimizer.param_groups[0]["params"].reverse()
    with pytest.raises(ValueError, match="parameter-group (membership|count|algorithm)"):
        restored.load_dcp(checkpoint_dir, load_args=False)


@pytest.mark.parametrize("saved_steps", [0, 2])
def test_engine_load_dcp_single_group_keeps_saved_step(cpu_mesh, tmp_path, monkeypatch, saved_steps):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, "muon", torch.float32)
    restored = make_engine(cpu_mesh, "muon", torch.float32)
    for engine in (source, restored):
        engine.optimizer = Muon(
            [{"params": list(engine.model.parameters()), "algorithm": "adamw"}], optim_state_dtype=torch.float32
        )
    for _ in range(saved_steps):
        update(source, include_unused=True)
    checkpoint_dir = tmp_path / "checkpoint"
    source.save_dcp(checkpoint_dir)
    restored.optimizer.param_groups[0].update(lr=0.004, weight_decay=0.04, step=9)
    restored.load_dcp(checkpoint_dir, load_args=False)
    group = restored.optimizer.param_groups[0]
    assert group["step"] == saved_steps
    assert group["lr"] == 0.004
    assert group["weight_decay"] == 0.04
    source.optimizer.param_groups[0].update(lr=0.004, weight_decay=0.04)
    update(source, include_unused=True)
    update(restored, include_unused=True)
    assert_same_run(restored, source)


def test_engine_load_dcp_adamw_group_options(cpu_mesh, tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, "muon", torch.float32)
    restored = make_engine(cpu_mesh, "muon", torch.float32)
    for engine in (source, restored):
        engine.optimizer = torch.optim.AdamW(
            [
                {"params": [engine.model.projection, engine.model.unused, engine.model.frozen]},
                {"params": [engine.model.bias]},
            ],
            foreach=False,
        )
    for index, group in enumerate(source.optimizer.param_groups):
        group["lr"] = torch.tensor(0.01 * (index + 1))
    for _ in range(2):
        update(source, include_unused=True)
    checkpoint_dir = tmp_path / "checkpoint"
    source.save_dcp(checkpoint_dir)
    for index, group in enumerate(restored.optimizer.param_groups):
        group.update(lr=torch.tensor(0.003 * (index + 1)), weight_decay=0.03 * (index + 1), betas=(0.7, 0.9))
    restored.load_dcp(checkpoint_dir, load_args=False)
    for index, group in enumerate(restored.optimizer.param_groups):
        assert group["lr"] == 0.003 * (index + 1)
        assert group["weight_decay"] == 0.03 * (index + 1)
        assert group["betas"] == (0.7, 0.9)
        source.optimizer.param_groups[index].update(
            lr=group["lr"], weight_decay=group["weight_decay"], betas=group["betas"]
        )
    for param in restored.model.parameters():
        if param.requires_grad:
            assert restored.optimizer.state[param]["step"] == 2
    update(source, include_unused=True)
    update(restored, include_unused=True)
    for actual, expected in zip(restored.model.parameters(), source.model.parameters()):
        torch.testing.assert_close(actual.to_local(), expected.to_local(), rtol=0, atol=0)
        for key, value in restored.optimizer.state[actual].items():
            expected_value = source.optimizer.state[expected][key]
            torch.testing.assert_close(value, expected_value, rtol=0, atol=0)


HISTORY_FIELDS = {"momentum", "variance", "gate_momentum", "gate_variance", "gate_step"}


def save_legacy_checkpoint(engine, checkpoint, missing_names, remove_key=None):
    state = engine._get_dcp_state_dict(cpu_offload=True)
    for name in missing_names:
        for field in HISTORY_FIELDS.intersection(state["optimizer"]["state"][name]):
            del state["optimizer"]["state"][name][field]
        if not state["optimizer"]["state"][name]:
            del state["optimizer"]["state"][name]
    if remove_key is not None:
        namespace, name, field = remove_key
        if namespace == "state":
            del state["optimizer"]["state"][name][field]
        elif namespace == "group":
            del state["optimizer"]["param_groups"][name][field]
        else:
            del state["model"][name]
    dcp.save(state, checkpoint_id=checkpoint)


@pytest.mark.parametrize("kind,state_dtype", (("muon", None), ("muon", torch.float32), ("concept", torch.float32)))
@pytest.mark.parametrize("updates", (0, 2))
@pytest.mark.parametrize("placement", (Shard(0), Replicate()))
def test_legacy_wholly_missing_history_explicit_restore(
    cpu_mesh, tmp_path, monkeypatch, kind, state_dtype, updates, placement
):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, kind, state_dtype, placement)
    for _ in range(updates):
        update(source)
    missing_names = ("projection", "bias", "unused") if updates == 0 else ("unused",)
    checkpoint = tmp_path / "legacy"
    save_legacy_checkpoint(source, checkpoint, missing_names)
    strict = make_engine(cpu_mesh, kind, state_dtype, placement)
    with pytest.raises(dcp.CheckpointException):
        strict.load_dcp(checkpoint)
    restored = make_engine(cpu_mesh, kind, state_dtype, placement)
    restored.load_dcp(checkpoint, missing_optimizer_state="initialize_missing")
    assert_same_run(restored, source)
    update(source, include_unused=True)
    update(restored, include_unused=True)
    assert_same_run(restored, source)


@pytest.mark.parametrize("kind", ("muon", "concept"))
def test_legacy_restore_zeros_missing_history_on_already_stepped_engine(cpu_mesh, tmp_path, monkeypatch, kind):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, kind, torch.float32)
    for _ in range(2):
        update(source)
    checkpoint = tmp_path / "legacy"
    save_legacy_checkpoint(source, checkpoint, ("unused",))
    restored = make_engine(cpu_mesh, kind, torch.float32)
    for _ in range(3):
        update(restored, include_unused=True)
    assert torch.count_nonzero(restored.optimizer.state[restored.model.unused]["momentum"].to_local()) > 0
    restored.load_dcp(checkpoint, missing_optimizer_state="initialize_missing")
    assert_same_run(restored, source)
    update(source, include_unused=True)
    update(restored, include_unused=True)
    assert_same_run(restored, source)


@pytest.mark.parametrize("kind,field", (("muon", "variance"), ("concept", "gate_momentum"), ("concept", "gate_step")))
def test_legacy_policy_rejects_partial_history(cpu_mesh, tmp_path, monkeypatch, kind, field):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, kind, torch.float32)
    name = "bias" if field == "variance" else "projection"
    checkpoint = tmp_path / "partial"
    save_legacy_checkpoint(source, checkpoint, (), ("state", name, field))
    restored = make_engine(cpu_mesh, kind, torch.float32)
    with pytest.raises(ValueError, match="partial optimizer history"):
        restored.load_dcp(checkpoint, missing_optimizer_state="initialize_missing")


@pytest.mark.parametrize(
    "removed", (("state", "unused", "lr_ratio"), ("group", 0, "step"), ("model", "projection", None))
)
def test_legacy_policy_keeps_nonhistory_keys_strict(cpu_mesh, tmp_path, monkeypatch, removed):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, "muon", torch.float32)
    checkpoint = tmp_path / "corrupted"
    save_legacy_checkpoint(source, checkpoint, ("unused",), removed)
    restored = make_engine(cpu_mesh, "muon", torch.float32)
    with pytest.raises(dcp.CheckpointException):
        restored.load_dcp(checkpoint, missing_optimizer_state="initialize_missing")


@pytest.mark.parametrize("load_args", (False, True))
def test_legacy_policy_rejects_changed_group_identity(cpu_mesh, tmp_path, monkeypatch, load_args):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, "muon", torch.float32)
    checkpoint = tmp_path / "legacy"
    save_legacy_checkpoint(source, checkpoint, ("unused",))
    restored = make_engine(cpu_mesh, "muon", torch.float32)
    restored.optimizer.param_groups[0]["params"].reverse()
    with pytest.raises(ValueError, match="parameter-group membership"):
        restored.load_dcp(checkpoint, load_args=load_args, missing_optimizer_state="initialize_missing")


def test_legacy_policy_rejects_unknown_history(cpu_mesh, tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda _: nullcontext())
    source = make_engine(cpu_mesh, "concept", torch.float32)
    source.optimizer.initialize_state_for_checkpoint()
    for field in HISTORY_FIELDS.intersection(source.optimizer.state[source.model.projection]):
        del source.optimizer.state[source.model.projection][field]
    state = source._get_dcp_state_dict(cpu_offload=True)
    for field in HISTORY_FIELDS.intersection(state["optimizer"]["state"]["projection"]):
        del state["optimizer"]["state"]["projection"][field]
    state["optimizer"]["state"]["projection"]["production_gate_momentum"] = torch.zeros(1)
    checkpoint = tmp_path / "unknown_history"
    dcp.save(state, checkpoint_id=checkpoint)
    restored = make_engine(cpu_mesh, "concept", torch.float32)
    with pytest.raises(ValueError, match="incompatible optimizer history"):
        restored.load_dcp(checkpoint, missing_optimizer_state="initialize_missing")


def test_missing_history_policy_config_is_explicit():
    from xtuner.v1.train.trainer import LoadCheckpointConfig

    assert LoadCheckpointConfig().missing_optimizer_state == "error"
    cfg = LoadCheckpointConfig(missing_optimizer_state="initialize_missing")
    assert LoadCheckpointConfig.model_validate_json(cfg.model_dump_json()) == cfg
    with pytest.raises(ValueError):
        LoadCheckpointConfig(missing_optimizer_state="allow_partial")
