import json
import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError

from xtuner.v1._writer import WandbConfig
from xtuner.v1._writer.jsonl_writer import JsonlWriter
from xtuner.v1._writer.wandb_writer import WandbWriter


class LocalWriter:
    def __init__(self):
        self.rows = []
        self.closed = 0

    def add_scalars(self, **kwargs):
        self.rows.append(kwargs)

    def close(self):
        self.closed += 1


class FakeRun:
    def __init__(self):
        self.metrics = []
        self.rows = []
        self.finished = 0
        self.exit_codes = []

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def log(self, data):
        self.rows.append(data)

    def finish(self, *, exit_code):
        self.finished += 1
        self.exit_codes.append(exit_code)


@pytest.fixture
def sdk(monkeypatch):
    calls = []
    runs = []

    def init(**kwargs):
        calls.append(kwargs)
        run = FakeRun()
        runs.append(run)
        return run

    result = SimpleNamespace(init=init, calls=calls, runs=runs)
    monkeypatch.setitem(sys.modules, "wandb", result)
    return result


def make_writer(tmp_path, *, local=None, cfg=None, config=None):
    return WandbWriter(
        local if local is not None else LocalWriter(),
        wandb_cfg=cfg if cfg is not None else WandbConfig(project="test"),
        exp_dir=tmp_path / "experiment",
        log_dir=tmp_path / "logs",
        config=config if config is not None else {},
    )


def test_wandb_retains_jsonl_and_resumed_training_step(tmp_path, sdk):
    local = JsonlWriter(tmp_path / "local")
    config = {
        "model_cfg": {"hidden_size": 4096, "num_layers": 32},
        "optim_cfg": {"momentum_type": "ema", "param_overrides": {".*gate.*": {"weight_decay": 0.0}}},
        "dataloader_cfg": {"num_tokens": 8192, "tokenizer_path": "tokenizer", "access_token": "private-value"},
    }
    writer = make_writer(tmp_path, local=local, config=config)
    metrics = {"loss": 1.25, "internal/grad/layers.0.attention.wq.weight/norm": 4.0}
    writer.add_scalars(tag_scalar_dict=metrics, global_step=217)
    writer.add_scalar(tag="loss", scalar_value=1.0, global_step=218)
    writer.close()
    writer.close()
    assert [json.loads(line) for line in local.log_file.read_text().splitlines()] == [
        {**metrics, "step": 217},
        {"loss": 1.0, "step": 218},
    ]
    assert sdk.runs[0].rows == [{**metrics, "train/step": 217}, {"loss": 1.0, "train/step": 218}]
    assert sdk.runs[0].metrics == [(("train/step",), {}), (("*",), {"step_metric": "train/step"})]
    assert sdk.runs[0].finished == 1
    assert sdk.runs[0].exit_codes == [0]
    uploaded = sdk.calls[0]["config"]
    assert uploaded["model_cfg"] == config["model_cfg"]
    assert uploaded["optim_cfg"] == config["optim_cfg"]
    assert uploaded["dataloader_cfg"] == {
        "num_tokens": 8192,
        "tokenizer_path": "tokenizer",
        "access_token": "<redacted>",
    }
    assert config["dataloader_cfg"]["access_token"] == "private-value"
    assert sdk.calls[0]["mode"] == "offline" and "resume" not in sdk.calls[0]


def test_run_identity_is_stable_for_resume_and_fresh_for_new_experiment(tmp_path, sdk):
    make_writer(tmp_path).close()
    first = sdk.calls[0]["id"]
    make_writer(tmp_path).close()
    make_writer(tmp_path / "another").close()
    assert sdk.calls[1]["id"] == first
    assert sdk.calls[2]["id"] != first
    identity = json.loads((tmp_path / "experiment/wandb_run.json").read_text())
    assert identity == {"project": "test", "entity": None, "id": first}


@pytest.mark.parametrize("change", [{"project": "different"}, {"entity": "different"}, {"id": "different"}])
def test_resume_does_not_silently_switch_identity(tmp_path, sdk, change):
    cfg = {"project": "test", "entity": "team", "id": "stable"}
    make_writer(tmp_path, cfg=WandbConfig(**cfg)).close()
    local = LocalWriter()
    with pytest.raises(ValueError, match="saved experiment identity"):
        make_writer(tmp_path, local=local, cfg=WandbConfig(**{**cfg, **change}))
    assert len(sdk.calls) == 1
    assert local.closed == 1


def test_configured_identity_and_online_resume(tmp_path, sdk):
    cfg = WandbConfig(project="test", entity="team", id="stable", name="run-name", mode="online", group="ablation")
    make_writer(tmp_path, cfg=cfg).close()
    make_writer(tmp_path, cfg=WandbConfig(project="test", mode="online")).close()
    assert sdk.calls[1]["entity"] == "team"
    assert sdk.calls[0]["id"] == sdk.calls[1]["id"] == "stable"
    assert sdk.calls[0]["name"] == "run-name"
    assert sdk.calls[0]["group"] == "ablation"
    assert sdk.calls[0]["resume"] == "allow"


def test_disabled_backend_never_imports_wandb(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    local = LocalWriter()
    writer = make_writer(tmp_path, local=local, cfg=WandbConfig(project="test", mode="disabled"))
    writer.add_scalar(tag="loss", scalar_value=2.0, global_step=1)
    writer.close()
    assert local.rows == [{"tag_scalar_dict": {"loss": 2.0}, "global_step": 1}]
    assert local.closed == 1
    assert not (tmp_path / "experiment").exists()


def test_missing_optional_dependency_is_actionable_and_closes_local(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    local = LocalWriter()
    with pytest.raises(RuntimeError, match="optional wandb package"):
        make_writer(tmp_path, local=local)
    assert local.closed == 1
    assert not (tmp_path / "experiment").exists()


def test_finish_is_called_even_if_local_close_fails(tmp_path, sdk):
    local = LocalWriter()
    writer = make_writer(tmp_path, local=local)

    def fail_close():
        raise RuntimeError("local close failed")

    local.close = fail_close
    with pytest.raises(RuntimeError, match="local close failed"):
        writer.close()
    writer.close()
    assert sdk.runs[0].finished == 1


def test_sdk_init_failure_closes_local(tmp_path, sdk):
    def fail_init(**kwargs):
        raise RuntimeError("init failed")

    sdk.init = fail_init
    local = LocalWriter()
    with pytest.raises(RuntimeError, match="init failed"):
        make_writer(tmp_path, local=local)
    assert local.closed == 1


def test_wandb_config_cannot_contain_credentials():
    with pytest.raises(ValidationError, match="Extra inputs"):
        WandbConfig(project="test", api_key="private-value")


@pytest.mark.parametrize(
    "rank,cfg", [(1, WandbConfig(project="test")), (0, None), (0, WandbConfig(project="test", mode="disabled"))]
)
def test_trainer_keeps_existing_writer_when_wandb_is_inactive(tmp_path, monkeypatch, rank, cfg):
    import xtuner.v1.train.trainer as trainer_module

    local = LocalWriter()
    monkeypatch.setattr(trainer_module, "get_rank", lambda: rank)
    monkeypatch.setattr(trainer_module, "get_writer", lambda **_: local)
    trainer = object.__new__(trainer_module.Trainer)
    assert trainer._init_tracker("jsonl", tmp_path, wandb_cfg=cfg) is local


@pytest.mark.parametrize("fail", [False, True])
def test_trainer_closes_writer_on_success_and_failure(monkeypatch, fail):
    from xtuner.v1.train.trainer import Trainer

    trainer = object.__new__(Trainer)
    local = LocalWriter()
    trainer._exp_tracker = local
    trainer._metrics_recorder = None

    def fit():
        if fail:
            raise RuntimeError("training failed")

    monkeypatch.setattr(trainer, "_fit", fit)
    if fail:
        with pytest.raises(RuntimeError, match="training failed"):
            trainer.fit()
    else:
        trainer.fit()
    assert local.closed == 1


def test_resolved_config_keeps_subclasses_and_effective_values(tmp_path, monkeypatch):
    import xtuner.v1.train.trainer as trainer_module

    class ModelConfig(BaseModel):
        hidden_size: int = 4

    class CustomModelConfig(ModelConfig):
        custom_attention: str = "kda"

    class InputConfig(BaseModel):
        model_cfg: ModelConfig
        global_batch_size: int | None = None
        tokenizer_path: str = "example-tokenizer"

    trainer = object.__new__(trainer_module.Trainer)
    model_cfg = CustomModelConfig()
    trainer._trainer_cfg = InputConfig(model_cfg=model_cfg)
    trainer._engine = SimpleNamespace(model=SimpleNamespace(config=model_cfg))
    for attr in ["_dataloader_config", "_optim_config", "_fsdp_config", "_lr_cfg", "_load_checkpoint_cfg", "loss_cfg"]:
        setattr(trainer, attr, ModelConfig())
    trainer._global_batch_size, trainer._micro_batch_size = 128, 4
    trainer._total_step, trainer._total_epoch = 256, None
    trainer._sp_size, trainer._seed, trainer._cur_step = 1, 42, 20
    trainer._work_dir, trainer._log_dir = tmp_path, tmp_path / "logs"
    trainer._meta = SimpleNamespace(latest_exp=SimpleNamespace(exp_dir=str(tmp_path / "experiment")))
    monkeypatch.setattr(trainer_module, "get_world_size", lambda: 32)
    result = trainer._resolved_training_config()
    assert result["model_cfg"] == {"hidden_size": 4, "custom_attention": "kda"}
    assert result["global_batch_size"] == 128
    assert result["tokenizer_path"] == "example-tokenizer"
    assert result["runtime"] == {
        "world_size": 32,
        "micro_batch_size": 4,
        "exp_dir": str(tmp_path / "experiment"),
        "start_step": 20,
    }
    trainer._trainer_cfg = None
    direct = trainer._resolved_training_config()
    assert direct["model_cfg"] == result["model_cfg"]
    assert direct["global_batch_size"] == 128


@pytest.mark.parametrize("fail", [False, True])
def test_optional_sdk_initialization_preserves_training_rng(tmp_path, monkeypatch, sdk, fail):
    import random

    import numpy as np
    import torch

    import xtuner.v1.train.trainer as trainer_module
    from xtuner.v1.utils.rng import capture_rng_state, restore_rng_state

    trainer = object.__new__(trainer_module.Trainer)
    trainer._meta = SimpleNamespace(latest_exp=SimpleNamespace(exp_dir=str(tmp_path / "experiment")))
    monkeypatch.setattr(trainer_module, "get_rank", lambda: 0)
    monkeypatch.setattr(trainer_module, "get_writer", lambda **_: LocalWriter())
    monkeypatch.setattr(trainer, "_resolved_training_config", lambda: {})
    state = capture_rng_state()

    def draws():
        return [random.random(), float(np.random.random()), torch.rand(3), torch.rand(3, device=state["device_type"])]

    original_init = sdk.init

    def init(**kwargs):
        draws()  # SDK imports/setup are external to the training RNG contract.
        if fail:
            raise RuntimeError("SDK init failed")
        return original_init(**kwargs)

    sdk.init = init
    expected = draws()
    restore_rng_state(state)
    if fail:
        with pytest.raises(RuntimeError, match="SDK init failed"):
            trainer._init_tracker("jsonl", tmp_path / "logs", wandb_cfg=WandbConfig(project="test"))
    else:
        writer = trainer._init_tracker("jsonl", tmp_path / "logs", wandb_cfg=WandbConfig(project="test"))
        writer.close()
    torch.testing.assert_close(draws(), expected, rtol=0, atol=0)


def test_training_failure_finishes_wandb_with_failure_status(tmp_path, sdk):
    writer = make_writer(tmp_path)
    with pytest.raises(RuntimeError, match="training failed"):
        try:
            raise RuntimeError("training failed")
        finally:
            writer.close()
    writer.close()
    assert sdk.runs[0].finished == 1
    assert sdk.runs[0].exit_codes == [1]
