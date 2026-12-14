"""Check native NCP composition, optimizer roles and tracker configuration."""

import json
import runpy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from examples.v1.scaling_ladder.model_configs import model_config
from examples.v1.vanilla_d32.data import DATA_IDENTITY
from xtuner.v1.module.rms_norm.rms_norm import RMSNorm
from xtuner.v1.ops.gated_deltanet.fused_rms_norm_gated import FusedRMSNormGated
from xtuner.v1.optim.muon import Muon
from xtuner.v1.utils import Config
from xtuner.v1.utils.training_metrics import TrainingMetricsRecorder


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "examples/v1/ncp_d32/config.py"


@pytest.fixture
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ready = {"identity": DATA_IDENTITY, "total_steps": 16465, "splits": {"validation_450M": {"tokens": 450076344}}}
    (tmp_path / "ready.json").write_text(json.dumps(ready))
    for key, value in {
        "DATA_DIR": str(tmp_path),
        "WORK_DIR": str(tmp_path / "work"),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "tokenizer provenance.json"),
        "WORLD_SIZE": "128",
        "WANDB_PROJECT": "recipe-test",
    }.items():
        monkeypatch.setenv(key, value)
    for key in (
        "TOTAL_STEP",
        "INTRA_LAYER_MICRO_BATCH",
        "EVAL_INTERVAL",
        "CHECKPOINT_INTERVAL",
        "RESUME_CHECKPOINT",
        "EXP_TRACKER",
        "WANDB_MODE",
    ):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


class TestNCPD32Recipe:
    def test_native_model_loss_and_parallelism(self, environment: Path) -> None:
        config = Config.fromfile(RECIPE)
        trainer = config["trainer"]
        base = model_config("d32", kda=True)
        for field in ("attention", "linear_attention", "router", "balancing_loss_cfg", "rope_parameters_cfg"):
            assert getattr(trainer.model_cfg, field) == getattr(base, field)
        assert trainer.model_cfg.lm_loss_cfg == trainer.loss_cfg
        assert trainer.model_cfg.layers_type == (["linear_attention"] * 3 + ["full_attention"]) * 8
        assert trainer.model_cfg.compile_cfg is False
        assert trainer.optim_cfg.momentum_type == "ema"
        assert trainer.optim_cfg.ns_coeff_type == "fp16_polar_express_5"
        assert trainer.optim_cfg.fp32_update_scaling and trainer.optim_cfg.nesterov
        assert trainer.optim_cfg.momentum == 0.95 and trainer.optim_cfg.ns_epsilon == 1e-7
        assert trainer.optim_cfg.clip_grad_mode == "all" and trainer.optim_cfg.max_grad_norm == 1.0
        assert trainer.global_batch_size == 2048 and trainer.intra_layer_micro_batch == 1
        assert config["run_contract"]["input_tokens_per_step"] == 16777216
        assert config["run_contract"]["contexts_per_rank"] == 16
        evaluation = trainer.evaluation_cfg
        assert evaluation.interval == 1000 and evaluation.expected_tokens == 450076344
        assert not evaluation.dataloader_cfg.shuffle and not evaluation.dataloader_cfg.round_up
        assert trainer.dataloader_cfg.dataset_config_list[0]["dataset"].sequence_length == 8193
        assert trainer.dataloader_cfg.pack_max_length == 8193
        assert trainer.checkpoint_interval == 7000 and trainer.hf_interval is None

    def test_full_model_optimizer_roles_and_native_recorder(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        trainer = runpy.run_path(str(RECIPE))["trainer"]
        # Meta construction checks the full 15B shape without allocating weights.
        monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)
        with torch.device("meta"):
            model = trainer.model_cfg.build()
        recorder = TrainingMetricsRecorder(trainer.internal_metrics_cfg, model)
        recorder.close()
        monkeypatch.setattr(dist, "get_rank", lambda: 1)
        # Group selection is independent of the later DTensor process groups.
        monkeypatch.setattr(Muon, "_init_moe_subgroups", lambda self: None)
        optimizer = trainer.optim_cfg.build(model)
        groups = {id(param): group for group in optimizer.param_groups for param in group["params"]}
        assert len(groups) == sum(len(group["params"]) for group in optimizer.param_groups)
        assert all(group["clip_grad"] and group["lr"] == 5e-4 for group in optimizer.param_groups)
        assert len(groups) == len(list(model.parameters())) == 774
        assert sum(param.numel() for param in model.parameters()) == 15064680193
        zero_centered_gains = {
            id(module.weight)
            for module in model.modules()
            if isinstance(module, (RMSNorm, FusedRMSNormGated)) and module._type == "zero_centered"
        }
        for name, param in model.named_parameters():
            group = groups[id(param)]
            matrix_adamw = (
                "embed_tokens" in name
                or "lm_head" in name
                or name.startswith("concept_quantizer.codebook.")
                or name.endswith(".gate.weight")
            )
            muon = param.ndim == 2 and param.numel() not in param.shape and not matrix_adamw
            assert group["algorithm"] == ("muon" if muon else "adamw"), name
            no_decay = (
                "embed_tokens" in name
                or "lm_head" in name
                or (param.ndim <= 1 and id(param) not in zero_centered_gains)
            )
            assert group["weight_decay"] == (0.0 if no_decay else 0.1), name

    @pytest.mark.parametrize("tracker", ["jsonl", "tensorboard", "both"])
    def test_native_tracker_configuration(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch, tracker: str
    ) -> None:
        monkeypatch.setenv("EXP_TRACKER", tracker)
        trainer = runpy.run_path(str(RECIPE))["trainer"]
        assert trainer.exp_tracker == tracker
        assert trainer.wandb_cfg.mode == "offline"
        assert trainer.internal_metrics_cfg.collection_mode == "training"
        assert trainer.internal_metrics_cfg.groups == ("A", "B")
        assert trainer.internal_metrics_cfg.internal_metrics_interval == 100

    def test_short_run_keeps_full_lr_horizon_and_explicit_resume(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TOTAL_STEP", "2")
        monkeypatch.setenv("CHECKPOINT_INTERVAL", "2")
        monkeypatch.setenv("EVAL_INTERVAL", "0")
        monkeypatch.setenv("RESUME_CHECKPOINT", str(environment / "current-code checkpoint"))
        trainer = runpy.run_path(str(RECIPE))["trainer"]
        assert trainer.total_step == trainer.checkpoint_interval == 2
        assert trainer.lr_cfg.decay_steps == 16465 and trainer.lr_cfg.warmup_steps == 1600
        assert trainer.lr_cfg.initial_step == 0 and trainer.lr_cfg.lr_min == 1e-4
        assert trainer.evaluation_cfg is None
        assert str(trainer.load_checkpoint_cfg.checkpoint_path) == str(environment / "current-code checkpoint")

    @pytest.mark.parametrize(
        "values",
        [
            {"WORLD_SIZE": "0"},
            {"WORLD_SIZE": "3"},
            {"INTRA_LAYER_MICRO_BATCH": "0"},
            {"WORLD_SIZE": "256", "INTRA_LAYER_MICRO_BATCH": "3"},
            {"TOTAL_STEP": "0"},
            {"TOTAL_STEP": "16466"},
            {"EVAL_INTERVAL": "-1"},
            {"EXP_TRACKER": "unknown"},
        ],
    )
    def test_invalid_training_contract(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch, values: dict[str, str]
    ) -> None:
        for key, value in values.items():
            monkeypatch.setenv(key, value)
        with pytest.raises(ValueError):
            runpy.run_path(str(RECIPE))

    @pytest.mark.parametrize("field,value", [("identity", "different preparation"), ("total_steps", 2)])
    def test_rejects_wrong_preparation(self, environment: Path, field: str, value: str | int) -> None:
        path = environment / "ready.json"
        ready = json.loads(path.read_text())
        ready[field] = value
        path.write_text(json.dumps(ready))
        with pytest.raises(ValueError, match="audited full A276"):
            runpy.run_path(str(RECIPE))

    def test_requires_tokenizer_provenance(self, environment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TOKENIZER_PROVENANCE")
        with pytest.raises(KeyError, match="TOKENIZER_PROVENANCE"):
            runpy.run_path(str(RECIPE))
