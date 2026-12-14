"""Check the d16 recipe against independently archived source and logged
shapes."""

import copy
import json
import runpy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.utils.lr_scheduler import build_lr_scheduler


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = json.loads((ROOT / "tests/examples/fixtures/vanilla_d16_54214975.json").read_text())


@pytest.fixture
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import examples.v1.scaling_ladder.data as data_module

    for key, value in {
        "WORK_DIR": str(tmp_path / "work"),
        "DATA_DIR": str(tmp_path),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "provenance.json"),
        "WANDB_PROJECT": "recipe-test",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("STAGE", "WORLD_SIZE", "BRANCH_STEP", "TOTAL_STEP", "RESUME_CHECKPOINT", "AUTO_RESUME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(data_module, "verify_data_contract", lambda root: {"eval_tokens": 100139008})
    checkpoint = tmp_path / "ckpt-step-28000"
    checkpoint.mkdir()
    (checkpoint / "train_state.json").write_text(
        json.dumps({"cur_step": 28000, "total_consumed_tokens": 117440512000, "rng_state_version": 1})
    )
    return checkpoint


def config() -> dict[str, Any]:
    return runpy.run_path(str(ROOT / "examples/v1/vanilla_d16/config.py"))


def compare(expected: Any, actual: Any) -> None:
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(value, actual[key])
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-14)
    else:
        assert actual == expected


class TestVanillaD16Recipe:
    @pytest.mark.parametrize("stage,source", [("pretrain", "baseline"), ("zloss", "continuation")])
    def test_source_fields_and_stage_accounting(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch, stage: str, source: str
    ) -> None:
        monkeypatch.setenv("STAGE", stage)
        if stage == "zloss":
            monkeypatch.setenv("RESUME_CHECKPOINT", str(environment))
        values = config()
        trainer = values["trainer"]
        actual = trainer.model_dump(mode="json", serialize_as_any=True)
        expected = copy.deepcopy(REFERENCE)
        # Keep the archived fixture intact; current experiment defaults intentionally differ.
        expected["optim_cfg"].update(momentum=0.95, nesterov=True)
        alpha = expected["stages"][source]["logits_z_loss_alpha"]
        expected["loss_cfg"]["logits_z_loss_alpha"] = alpha
        expected["model_cfg"]["lm_loss_cfg"]["logits_z_loss_alpha"] = alpha
        for section in ("model_cfg", "optim_cfg", "fsdp_cfg", "loss_cfg"):
            compare(expected[section], actual[section])
        compare(expected["trainer"], actual)
        point = expected["stages"][source]
        contract = values["run_contract"]
        assert trainer.total_step == point["reproduction_total_step"]
        assert contract["layer_groups_per_rank"] == point["gradient_accumulation_steps"]
        assert contract["contexts_per_rank"] == point["per_rank_batch_size"]
        assert contract["stage_target_tokens"] == point["tokens"]
        assert contract["total_target_tokens"] == 150000893952
        assert trainer.lr_cfg.decay_steps == 35763 and trainer.lr_cfg.warmup_steps == 2000
        assert trainer.lr_cfg.initial_step == 0
        assert trainer.internal_metrics_cfg.groups == ("A", "B")
        assert trainer.auto_resume
        assert trainer.load_checkpoint_cfg.load_rng_state == (stage == "pretrain")
        assert trainer.load_checkpoint_cfg.load_optimizer_states
        assert trainer.load_checkpoint_cfg.load_optimizer_args
        assert trainer.load_checkpoint_cfg.load_dataset and trainer.load_checkpoint_cfg.load_scheduler
        loader = trainer.dataloader_cfg
        assert loader.pack_max_length == 8193 and not loader.pack_to_max_length
        assert not hasattr(loader, "physical_micro_batch")
        assert loader.dataset_config_list[0]["dataset"].sequence_length == 8193
        assert (
            trainer.model_cfg.layers_type
            == ["linear_attention"] * 3 + ["full_attention"] + (["linear_attention"] * 3 + ["full_attention"]) * 3
        )

    def test_parameter_shapes_and_optimizer_roles_match_archive(self, environment: Path) -> None:
        trainer = config()["trainer"]
        with torch.device("meta"), patch("torch.cuda.Stream", return_value=None):
            model = trainer.model_cfg.build()
        for suffix, dtype in (
            ("A_log", torch.float32),
            ("dt_bias", torch.bfloat16),
            ("o_norm.weight", torch.bfloat16),
        ):
            spec = model.load_spec_mapping[f"layers.0.self_attn.{suffix}"]
            assert all(model._get_save_dtype(name, torch.bfloat16) == dtype for name in spec.global_hf_keys)
        shapes = {name: list(parameter.shape) for name, parameter in model.named_parameters()}
        assert shapes == REFERENCE["parameter_shapes"]
        assert sum(p.numel() for p in model.parameters()) == REFERENCE["parameter_counts"]["total"]
        with (
            patch("xtuner.v1.config.optim.dist.get_rank", return_value=1),
            patch("xtuner.v1.optim.muon.Muon._init_moe_subgroups"),
        ):
            optimizer = trainer.optim_cfg.build(model)
        by_parameter = {id(p): group for group in optimizer.param_groups for p in group["params"]}
        counts = {"AdamW param": 0, "Muon moe param": 0, "Muon regular param": 0}
        gamma_params = {module.weight for module in model.modules() if getattr(module, "zero_centered", False)}
        for name, parameter in model.named_parameters():
            group = by_parameter[id(parameter)]
            muon = group["algorithm"] == "muon"
            if muon:
                assert group["mu"] == 0.95 and group["nesterov"]
            key = "Muon moe param" if muon and ".experts." in name else "Muon regular param" if muon else "AdamW param"
            counts[key] += parameter.numel()
            if ".gate.weight" in name:
                assert not muon and group["weight_decay"] == 0.1
            elif ".shared_expert_gate." in name or "_conv1d." in name:
                assert not muon and group["weight_decay"] == 0.1
            elif parameter.ndim == 1 or name in ("embed_tokens.weight", "lm_head.weight"):
                assert not muon
                assert group["weight_decay"] == (0.1 if parameter in gamma_params else 0.0)
        # Router matrices intentionally move from the archived Muon group to AdamW.
        expected = REFERENCE["parameter_counts"]["optimizer_groups"].copy()
        router_parameters = sum(p.numel() for name, p in model.named_parameters() if ".gate.weight" in name)
        expected["Muon regular param"] -= router_parameters
        expected["AdamW param"] += router_parameters
        assert counts == expected

    def test_lr_matches_source_and_continues_without_restarting_warmup(self, environment: Path) -> None:
        trainer = config()["trainer"]
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.001)
        scheduler = build_lr_scheduler(optimizer, trainer.lr_cfg, trainer.total_step)
        assert scheduler.get_last_lr() == [REFERENCE["schedule"]["lr_for_update_1"]]
        optimizer.step()
        scheduler.step()
        assert scheduler.get_last_lr() == [REFERENCE["schedule"]["lr_for_update_2"]]
        for _ in range(1, 28000):
            optimizer.step()
            scheduler.step()
        assert scheduler.get_last_lr()[0] == pytest.approx(
            REFERENCE["schedule"]["lr_after_step_28000_archived"], rel=1e-12
        )
        restored_optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.001)
        restored_scheduler = build_lr_scheduler(restored_optimizer, trainer.lr_cfg, 35763)
        restored_optimizer.load_state_dict(optimizer.state_dict())
        restored_scheduler.load_state_dict(scheduler.state_dict())
        assert restored_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
        for _ in range(3):
            optimizer.step()
            scheduler.step()
            restored_optimizer.step()
            restored_scheduler.step()
            assert restored_scheduler.get_last_lr() == scheduler.get_last_lr()

    @pytest.mark.parametrize(
        "change", [{"cur_step": 27999}, {"total_consumed_tokens": 1}, {"rng_state_version": None}]
    )
    def test_transition_rejects_wrong_progress_or_legacy_checkpoint(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
    ) -> None:
        path = environment / "train_state.json"
        state = json.loads(path.read_text())
        state.update(change)
        if state.get("rng_state_version") is None:
            state.pop("rng_state_version")
        path.write_text(json.dumps(state))
        monkeypatch.setenv("STAGE", "zloss")
        monkeypatch.setenv("RESUME_CHECKPOINT", str(environment))
        with pytest.raises(ValueError):
            config()

    def test_transition_requires_checkpoint(self, environment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("STAGE", "zloss")
        with pytest.raises(ValueError, match="RESUME_CHECKPOINT"):
            config()

    def test_smoke_stops_early_without_changing_schedule(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRANCH_STEP", "2")
        monkeypatch.setenv("WORLD_SIZE", "8")
        trainer = config()["trainer"]
        assert trainer.total_step == 2
        assert trainer.lr_cfg.decay_steps == 35763 and trainer.lr_cfg.warmup_steps == 2000
