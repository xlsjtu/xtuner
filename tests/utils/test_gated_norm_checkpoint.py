"""Gated RMSNorm checkpoint formats across public HF and DCP entrypoints."""

import json
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch import nn

from transformers import PretrainedConfig
from xtuner.v1.engine import train_engine
from xtuner.v1.model import base
from xtuner.v1.ops.gated_deltanet import fused_rms_norm_gated as fused
from xtuner.v1.utils import gated_norm_checkpoint as checkpoint


pytestmark = pytest.mark.skipif(not fused.has_fused_rms_norm_gated, reason="requires FLA dependencies")


class _Config(base.XTunerBaseModelConfig):
    @property
    def hf_config(self) -> PretrainedConfig:
        return PretrainedConfig()


class _Model(base.BaseModel):
    def __init__(self, mode: Literal["default", "zero_centered"], prefix: str = "model") -> None:
        super().__init__(_Config(compile_cfg=False))
        self.prefix = prefix
        self.norm = fused.FusedRMSNormGated(4, type=mode).to(torch.bfloat16)
        self._init_load_spec()

    def to_hf_key_list(self, key: str) -> list[str]:
        return [f"{self.prefix}.{key}"]

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")


def _engine(model: _Model) -> train_engine.TrainEngine:
    engine = train_engine.TrainEngine.__new__(train_engine.TrainEngine)
    engine.model, engine.model_cfg = model, model.config
    engine.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    engine.has_freeze_params = False
    engine._async_checkpoint_pg = None
    engine._async_state_dict_cache = None
    return engine


@pytest.fixture
def cpu_checkpoint_io(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(base, "DEVICE", "cpu")
    monkeypatch.setattr(base, "DEVICE_MODULE", SimpleNamespace(empty_cache=lambda: None, synchronize=lambda: None))
    monkeypatch.setattr(base, "profile_time_and_memory", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(train_engine, "profile_time_and_memory", lambda *args, **kwargs: nullcontext())


@pytest.fixture
def single_rank(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


class TestGatedNormCheckpoint:
    @pytest.mark.parametrize("mode", ["default", "zero_centered"])
    def test_public_hf_roundtrip_and_mismatch_before_mutation(self, tmp_path, cpu_checkpoint_io, mode) -> None:
        source = _Model(mode)
        with torch.no_grad():
            source.norm.weight.fill_(0.25)
        source.save_hf(tmp_path)
        metadata = json.loads((tmp_path / "gated_rms_norm.json").read_text())
        assert metadata == {"format": "xtuner-gated-rms-norm-v1", "weights": {"model.norm.weight": mode}}
        restored = _Model(mode)
        restored.from_hf(tmp_path)
        torch.testing.assert_close(restored.norm.weight, source.norm.weight)
        other_mode = "zero_centered" if mode == "default" else "default"
        incompatible = _Model(other_mode)
        before = incompatible.norm.weight.detach().clone()
        with pytest.raises(ValueError, match="Gated RMSNorm checkpoint format differs"):
            incompatible.from_hf(tmp_path)
        torch.testing.assert_close(incompatible.norm.weight, before)
        assert list(restored.state_dict()) == ["norm.weight"]

    def test_legacy_hf_warns_without_implicitly_converting(self, tmp_path, monkeypatch, cpu_checkpoint_io) -> None:
        source = _Model("default")
        source.save_hf(tmp_path)
        (tmp_path / "gated_rms_norm.json").unlink()
        warning = Mock()
        monkeypatch.setattr(checkpoint.log_rank0, "warning", warning)
        _Model("default").from_hf(tmp_path)
        warning.assert_not_called()
        gamma = _Model("zero_centered")
        gamma.from_hf(tmp_path)
        warning.assert_called_once()
        assert "gated_rms_norm_gain_to_gamma" in warning.call_args.args[0]
        torch.testing.assert_close(gamma.norm.weight, source.norm.weight)

    def test_metadata_ignores_ordinary_norms_and_cleans_wrappers(self, tmp_path) -> None:
        holder = nn.Module()
        holder._orig_mod = _Model("zero_centered")
        holder.other = nn.LayerNorm(4)
        holder.other.zero_centered = True
        assert checkpoint.gated_norm_formats(holder) == {"norm.weight": "zero_centered"}
        checkpoint.write_gated_norm_metadata(holder, tmp_path)
        checkpoint.check_gated_norm_metadata(_Model("zero_centered"), tmp_path)
        ordinary = nn.Linear(4, 4)
        checkpoint.write_gated_norm_metadata(ordinary, tmp_path / "ordinary")
        assert not (tmp_path / "ordinary").exists()

    def test_hf_parent_and_child_metadata_use_identical_keys(self, tmp_path) -> None:
        parent = nn.Module()
        parent.first = _Model("default", "first")
        parent.second = _Model("zero_centered", "second")
        checkpoint.write_gated_norm_metadata(parent.first, tmp_path, hf=True)
        checkpoint.write_gated_norm_metadata(parent.second, tmp_path, hf=True)
        expected = checkpoint.gated_norm_formats(parent, hf=True)
        assert json.loads((tmp_path / "gated_rms_norm.json").read_text())["weights"] == expected
        checkpoint.check_gated_norm_metadata(parent.first, tmp_path, hf=True)
        checkpoint.check_gated_norm_metadata(parent.second, tmp_path, hf=True)
        checkpoint.write_gated_norm_metadata(parent, tmp_path / "async", hf=True)
        assert (tmp_path / "gated_rms_norm.json").read_text() == (tmp_path / "async/gated_rms_norm.json").read_text()

    @pytest.mark.parametrize("writer", ["sync", "async-index", "auxiliary-copy"])
    def test_nongated_sibling_never_copies_stale_norm_metadata(self, tmp_path, cpu_checkpoint_io, writer) -> None:
        source = tmp_path / "source"
        destination = tmp_path / "destination"
        _Model("zero_centered").save_hf(source)
        _Model("default").save_hf(destination)
        expected = (destination / "gated_rms_norm.json").read_text()

        class PlainModel(base.BaseModel):
            def __init__(self) -> None:
                super().__init__(base.XTunerBaseModelConfig(compile_cfg=False))
                self.weight = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
                self._init_load_spec()

            def to_hf_key_list(self, key: str) -> list[str]:
                return [f"vision.{key}"]

        plain = PlainModel()
        plain.set_hf(source)
        if writer == "sync":
            plain.save_hf(destination)
        elif writer == "async-index":
            plain._write_hf_index_and_config(destination, {})
        else:
            clean = tmp_path / "clean"
            clean.mkdir()
            plain._copy_missing_hf_auxiliary_files(clean)
            assert not (clean / "gated_rms_norm.json").exists()
        assert (destination / "gated_rms_norm.json").read_text() == expected

    @pytest.mark.parametrize(
        "metadata", [{"format": "v2"}, {"format": "xtuner-gated-rms-norm-v1", "weights": {"x": "guess"}}]
    )
    def test_invalid_metadata_is_rejected(self, tmp_path, metadata) -> None:
        (tmp_path / "gated_rms_norm.json").write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="gated RMSNorm checkpoint metadata"):
            checkpoint.check_gated_norm_metadata(_Model("zero_centered"), tmp_path)

    @pytest.mark.parametrize("mode", ["default", "zero_centered"])
    def test_public_dcp_roundtrip_and_mismatch_before_mutation(
        self, tmp_path, cpu_checkpoint_io, single_rank, mode
    ) -> None:
        source = _Model(mode)
        with torch.no_grad():
            source.norm.weight.fill_(0.25)
        directory = tmp_path / "dcp"
        _engine(source).save_dcp(directory, save_optimizer=False)
        restored = _Model(mode)
        _engine(restored).load_dcp(directory, load_states=False, load_args=False)
        torch.testing.assert_close(restored.norm.weight, source.norm.weight)
        incompatible = _Model("zero_centered" if mode == "default" else "default")
        before = incompatible.norm.weight.detach().clone()
        with pytest.raises(ValueError, match="Gated RMSNorm checkpoint format differs"):
            _engine(incompatible).load_dcp(directory, load_states=False, load_args=False)
        torch.testing.assert_close(incompatible.norm.weight, before)

    def test_legacy_dcp_warns_and_preserves_stored_gamma(
        self, tmp_path, monkeypatch, cpu_checkpoint_io, single_rank
    ) -> None:
        source = _Model("zero_centered")
        with torch.no_grad():
            source.norm.weight.fill_(0.25)
        directory = tmp_path / "dcp"
        _engine(source).save_dcp(directory, save_optimizer=False)
        (directory / "gated_rms_norm.json").unlink()
        warning = Mock()
        monkeypatch.setattr(checkpoint.log_rank0, "warning", warning)
        restored = _Model("zero_centered")
        _engine(restored).load_dcp(directory, load_states=False, load_args=False)
        warning.assert_called_once()
        torch.testing.assert_close(restored.norm.weight, source.norm.weight)

    def test_async_dcp_publishes_metadata_with_payload(
        self, tmp_path, monkeypatch, cpu_checkpoint_io, single_rank
    ) -> None:
        engine = _engine(_Model("zero_centered"))
        pending = Future()
        directory = tmp_path / "dcp"
        staging = tmp_path / "dcp.incomplete"
        monkeypatch.setattr(engine, "_get_async_checkpoint_pg", lambda: dist.group.WORLD)
        monkeypatch.setattr(
            engine, "_build_async_storage_writer", lambda *args, **kwargs: SimpleNamespace(state_dict_cache={})
        )

        def save(*args, **kwargs):
            assert kwargs["checkpoint_id"] == staging
            assert (staging / "gated_rms_norm.json").exists()
            return pending

        monkeypatch.setattr(train_engine.dcp, "async_save", save)
        published = engine.async_save_dcp(directory, save_optimizer=False)
        assert not directory.exists()
        pending.set_result(None)
        published.result(timeout=10)
        assert (directory / "gated_rms_norm.json").exists()
        assert not staging.exists()

    def test_async_hf_publishes_metadata_with_payload(
        self, tmp_path, monkeypatch, cpu_checkpoint_io, single_rank
    ) -> None:
        model = _Model("zero_centered")
        directory = tmp_path / "hf"
        monkeypatch.setattr(model, "_prepare_async_hf_snapshot", lambda **kwargs: ([], {}))

        class Writer:
            exitcode = 0

            def __init__(self, *, args, **kwargs):
                self.directory = args[0]

            def start(self):
                assert (self.directory / "gated_rms_norm.json").exists()

            def join(self, **kwargs):
                return None

            def is_alive(self):
                return False

        monkeypatch.setattr(base.py_mp, "get_context", lambda *args: SimpleNamespace(Process=Writer))
        try:
            assert model.async_save_hf(directory).result(timeout=10) == directory
            checkpoint.check_gated_norm_metadata(model, directory, hf=True)
            assert (directory / "gated_rms_norm.json").exists()
        finally:
            model.destroy_async_hf_resources()
