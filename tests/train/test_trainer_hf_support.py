"""Exercise Trainer initialization for native-only research architectures."""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from transformers import PretrainedConfig
from xtuner.v1.config import LRConfig, MuonConfig
from xtuner.v1.model.moe.ncp_moe import ConceptLMQwen35MoEGRConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig
from xtuner.v1.train.trainer import Trainer


class EngineReached(Exception):
    """Stop before allocating the model after the real initialization checks."""


@pytest.fixture
def initialization(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Mock, dict]:
    for name in (
        "_init_dist",
        "_try_bind_numa",
        "_set_deterministic",
        "_set_random_seed",
        "_setup_env",
        "_resolve_model_loss_cfg",
        "_resolve_config_conflicts",
    ):
        monkeypatch.setattr(Trainer, name, Mock())
    monkeypatch.setattr(Trainer, "_resolve_work_dir", Mock(return_value=tmp_path))
    monkeypatch.setattr(Trainer, "_init_xtuner_meta", Mock())
    monkeypatch.setattr(Trainer, "_resolve_log_dir", Mock(return_value=tmp_path))
    monkeypatch.setattr(Trainer, "_init_logger", Mock(return_value=(logging.getLogger("trainer_hf_test"), tmp_path)))
    monkeypatch.setattr(Trainer, "_resolve_load_checkpoint_cfg", lambda self, auto_resume, config: config)
    mesh = SimpleNamespace(size=lambda: 1)
    monkeypatch.setattr(Trainer, "_init_data_mesh", Mock(return_value={"dp": mesh, "sp": mesh}))
    monkeypatch.setattr(Trainer, "_build_mfu_calculator", Mock(return_value=None))
    engine = Mock(side_effect=EngineReached)
    monkeypatch.setattr(Trainer, "build_engine", engine)
    config = ConceptLMQwen35MoEGRConfig(
        num_hidden_layers=32, concept_encoder_layers=8, concept_predictor_layers=16, concept_decoder_layers=8
    )
    config.longcat_ngram = LongCatNgramConfig(table_parameter_budget=15_208_574_720, embedding_dim=176)
    kwargs = {
        "model_cfg": config,
        "optim_cfg": MuonConfig(lr=5e-4),
        "lr_cfg": LRConfig(lr_type="cosine", warmup_steps=1600, lr_min=1e-4),
        "dataloader_cfg": SimpleNamespace(dataset_config_list=None, build=Mock()),
        "global_batch_size": 2048,
        "total_step": 16465,
        "checkpoint_interval": 1000,
        "checkpoint_maxkeep": 5,
        "work_dir": tmp_path,
    }
    return engine, kwargs


class TestTrainerHFSupport:
    def test_longcat_d32_reaches_engine_with_native_checkpoints(self, initialization: tuple[Mock, dict]) -> None:
        engine, kwargs = initialization
        with pytest.raises(NotImplementedError, match="stock-HF conversion"):
            _ = kwargs["model_cfg"].hf_config
        trainer = Trainer.__new__(Trainer)
        with pytest.raises(EngineReached):
            trainer.__init__(**kwargs)
        engine.assert_called_once()
        assert not trainer._can_save_hf
        assert trainer._checkpoint_interval == 1000
        assert trainer._checkpoint_maxkeep == 5
        assert trainer._hf_interval is None

    @pytest.mark.parametrize("export", [{"hf_interval": 1000}, {"hf_max_keep": 2}, {"async_hf_export": True}])
    def test_explicit_hf_export_still_fails(self, initialization: tuple[Mock, dict], export: dict) -> None:
        engine, kwargs = initialization
        with pytest.raises(AssertionError, match="should be None"):
            Trainer(**kwargs, **export)
        engine.assert_not_called()

    @pytest.mark.parametrize("hf_config, expected", [(PretrainedConfig(), True), (None, False)])
    def test_existing_capability_detection_is_preserved(
        self, initialization: tuple[Mock, dict], hf_config: PretrainedConfig | None, expected: bool
    ) -> None:
        engine, kwargs = initialization
        kwargs["model_cfg"] = SimpleNamespace(hf_config=hf_config)
        trainer = Trainer.__new__(Trainer)
        with pytest.raises(EngineReached):
            trainer.__init__(**kwargs)
        engine.assert_called_once()
        assert trainer._can_save_hf is expected

    def test_unsupported_hf_load_still_fails(
        self, initialization: tuple[Mock, dict], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine, kwargs = initialization
        monkeypatch.setattr("xtuner.v1.train.trainer.is_hf_model_path", Mock(return_value=True))
        with pytest.raises(NotImplementedError, match="stock-HF conversion"):
            Trainer(**kwargs, load_from="unsupported-hf-model")
        engine.assert_not_called()

    def test_other_config_errors_propagate(self, initialization: tuple[Mock, dict]) -> None:
        engine, kwargs = initialization

        class BrokenConfig:
            @property
            def hf_config(self) -> None:
                raise ValueError("invalid architecture")

        kwargs["model_cfg"] = BrokenConfig()
        with pytest.raises(ValueError, match="invalid architecture"):
            Trainer(**kwargs)
        engine.assert_not_called()
