"""Native checkpoint restart preserves data, stochastic updates and epoch
transitions."""

import json
import random
import threading
from concurrent.futures import Future
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import Dataset

import xtuner.v1.engine.train_engine as engine_module
import xtuner.v1.train.trainer as trainer_module
from xtuner.v1.config import FSDPConfig
from xtuner.v1.datasets.dataloader import Dataloader
from xtuner.v1.datasets.preset_sampler import PresetSampler
from xtuner.v1.datasets.sampler import LengthGroupedSampler, ParallelSampler
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.train.trainer import ExpInfo, HooksConfig, LoadCheckpointConfig, Trainer, XTunerMeta
from xtuner.v1.utils.rng import (
    capture_rng_state,
    load_rank_rng_state,
    publish_rng_metadata,
    restore_rng_state,
    save_rank_rng_state,
)


class Samples(Dataset):
    longest = [4] * 8

    def __init__(self, stochastic=False):
        self.stochastic = stochastic

    def __len__(self):
        return 8

    def __getitem__(self, index):
        noise = random.random() + np.random.random() + torch.rand(()).item() if self.stochastic else 0
        return torch.tensor([index, index / 8 + noise], dtype=torch.float32)

    def get_state_dict(self):
        return {}

    def load_state_dict(self, state):
        assert state == {}


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


@pytest.fixture
def process_group(tmp_path, monkeypatch):
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    monkeypatch.setattr(engine_module, "profile_time_and_memory", lambda *_: nullcontext())
    monkeypatch.setattr(trainer_module, "DEVICE_MODULE", SimpleNamespace(empty_cache=lambda: None))
    yield
    dist.destroy_process_group()


def make_trainer(path, workers=0, sampler_kind="parallel"):
    trainer = object.__new__(Trainer)
    trainer._work_dir = path
    path.mkdir(parents=True, exist_ok=True)
    trainer._meta = XTunerMeta(
        exps=[
            ExpInfo(
                exp_dir=str(path / "experiment"),
                history=[
                    {"begin": 0, "timestamp": "test", "git_info": {"commit": None, "staged": "", "unstaged": ""}}
                ],
            )
        ]
    )
    trainer._engine = object.__new__(TrainEngine)
    trainer._engine.model = nn.Sequential(nn.Linear(1, 8), nn.Dropout(0.4), nn.Linear(8, 1))
    trainer._engine.optimizer = torch.optim.AdamW(trainer._engine.model.parameters(), lr=0.01)
    trainer._engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=False)
    trainer._engine.has_freeze_params = False
    trainer._engine.optim_cfg = SimpleNamespace(fused_grad_clip=False)
    trainer._lr_scheduler = torch.optim.lr_scheduler.StepLR(trainer._engine.optimizer, step_size=2, gamma=0.9)
    trainer._fsdp_config = FSDPConfig()
    trainer._sp_size = 1
    dataset = Samples(stochastic=workers == 0)
    if sampler_kind == "parallel":
        sampler = ParallelSampler(dataset, global_batch_size=2, seed=17)
    elif sampler_kind == "grouped":
        sampler = LengthGroupedSampler(dataset, global_batch_size=2, seed=17)
    else:
        order_path = path / "order.npy"
        np.save(order_path, np.arange(8, dtype=np.int64))
        sampler = PresetSampler(dataset, global_batch_size=2, sampler_config_path=str(order_path))
    trainer._dataloader = Dataloader(
        dataset, sampler=sampler, batch_size=2, num_workers=workers, persistent_workers=workers > 0
    )
    trainer._cur_epoch = 1
    trainer._cur_step = 0
    trainer._total_step = 30
    trainer._total_epoch = None
    trainer._checkpoint_interval = 1
    trainer._snapshot_interval = None
    trainer._checkpoint_maxkeep = None
    trainer._async_checkpoint = False
    trainer._pending_checkpoint = None
    trainer._pending_rng_state = None
    trainer._save_finalize_lock = threading.RLock()
    trainer._local_total_consumed_tokens = 0
    trainer._init_total_tokens = 0
    trainer._train_time = 0
    trainer._train_time_offset = 0
    trainer._trainer_cfg = None
    trainer.hooks_config = HooksConfig()
    return trainer


def update(trainer, iterator):
    batch = next(iterator)
    draws = (random.random(), float(np.random.random()), torch.rand(3))
    output = trainer._engine.model(batch[:, 1:])
    loss = (output - draws[0] - draws[1] - draws[2].sum()).square().mean()
    loss.backward()
    trainer._engine.optimizer.step()
    trainer._engine.optimizer.zero_grad(set_to_none=True)
    trainer._lr_scheduler.step()
    trainer._cur_step += 1
    return {
        "batch": batch.clone(),
        "draws": draws,
        "loss": loss.detach(),
        "epoch": trainer.cur_epoch,
        "model": deepcopy(trainer._engine.model.state_dict()),
        "optimizer": deepcopy(trainer._engine.optimizer.state_dict()),
        "scheduler": deepcopy(trainer._lr_scheduler.state_dict()),
    }


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("save_step", [3, 4, 8])
@pytest.mark.parametrize("sampler_kind", ["parallel", "grouped", "preset"])
def test_native_dcp_resume_next_updates(process_group, tmp_path, workers, save_step, sampler_kind):
    seed(42)
    source = make_trainer(tmp_path / "source", workers, sampler_kind)
    iterator = source._data_iter()
    for _ in range(save_step):
        update(source, iterator)
    assert source._maybe_save()
    checkpoint = source.meta.latest_exp.latest_checkpoint
    expected = [update(source, iterator) for _ in range(3)]

    # Model/dataloader construction and other setup consume unrelated random draws.
    seed(93)
    restored = make_trainer(tmp_path / "restored", workers, sampler_kind)
    restored._load_checkpoint_cfg = LoadCheckpointConfig(checkpoint_path=checkpoint)
    restored._load_checkpoint()
    random.random()
    np.random.random()
    torch.rand(7)
    restored_iterator = restored._data_iter()
    for wanted in expected:
        torch.testing.assert_close(update(restored, restored_iterator), wanted, rtol=0, atol=0)

    # A second checkpoint/resume must retain the correct global data offset too.
    assert restored._maybe_save()
    wanted = update(restored, restored_iterator)
    again = make_trainer(tmp_path / "again", workers, sampler_kind)
    again._load_checkpoint_cfg = LoadCheckpointConfig(checkpoint_path=restored.meta.latest_exp.latest_checkpoint)
    again._load_checkpoint()
    torch.testing.assert_close(update(again, again._data_iter()), wanted, rtol=0, atol=0)


def test_rng_legacy_and_incomplete_metadata(tmp_path):
    topology = {"world_size": 2}
    directory = tmp_path / "rng"
    with pytest.warns(RuntimeWarning, match="legacy checkpoint"):
        assert load_rank_rng_state(directory, 0, topology, 4) is None
    with pytest.raises(FileNotFoundError, match="Incomplete RNG"):
        load_rank_rng_state(directory, 0, topology, 4, required=True)
    save_rank_rng_state(directory, 0)
    with pytest.raises(FileNotFoundError, match="Missing RNG state for rank 1"):
        publish_rng_metadata(directory, topology, 4)
    assert not (directory / "metadata.json").exists()
    with pytest.raises(FileNotFoundError, match="Incomplete RNG"):
        load_rank_rng_state(directory, 0, topology, 4)
    save_rank_rng_state(directory, 1)
    publish_rng_metadata(directory, topology, 4)
    with pytest.raises(ValueError, match="topology mismatch"):
        load_rank_rng_state(directory, 0, {"world_size": 1}, 4)
    with pytest.raises(ValueError, match="step"):
        load_rank_rng_state(directory, 0, topology, 5)
    (directory / "rank_1.pt").unlink()
    with pytest.raises(FileNotFoundError, match="missing rank 1"):
        load_rank_rng_state(directory, 0, topology, 4)


def test_rng_snapshot_replays_all_streams():
    seed(37)
    state = capture_rng_state()

    def draws():
        result = [random.random(), np.random.standard_normal(4).tolist(), torch.rand(4)]
        if state["device_type"] != "cpu":
            result.append(torch.rand(4, device=state["device_type"]))
        return result

    expected = draws()
    draws()
    restore_rng_state(state)
    torch.testing.assert_close(draws(), expected, rtol=0, atol=0)


def _rank_rng_worker(rank, rendezvous, directory):
    from pathlib import Path

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(rank % torch.cuda.device_count())
        seed(10 + rank)
        path = Path(directory)
        topology = {"world_size": 2}
        save_rank_rng_state(path, rank)
        expected = (random.random(), float(np.random.random()), torch.rand(4))
        dist.barrier()
        if rank == 0:
            publish_rng_metadata(path, topology, 2)
        dist.barrier()
        seed(999)
        restore_rng_state(load_rank_rng_state(path, rank, topology, 2))
        actual = (random.random(), float(np.random.random()), torch.rand(4))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_per_rank_rng_states(tmp_path):
    torch.multiprocessing.spawn(
        _rank_rng_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "rng")), nprocs=2, join=True
    )
    metadata = json.loads((tmp_path / "rng/metadata.json").read_text())
    assert metadata["topology"]["world_size"] == 2


def test_async_checkpoint_freezes_rng_before_completion(process_group, tmp_path):
    seed(23)
    source = make_trainer(tmp_path / "source")
    iterator = source._data_iter()
    update(source, iterator)
    source._init_async_save_resources(async_hf_export=False, async_checkpoint=True)
    future = Future()

    def stage_weights(*, weights_dir):
        source._engine.save_dcp(weights_dir)
        return future

    source._engine.async_save_dcp = stage_weights
    assert source._maybe_save()
    checkpoint = source.checkpoint_dir / "ckpt-step-1"
    assert (checkpoint / "rng/rank_0.pt").is_file()
    assert not (checkpoint / "rng/metadata.json").exists()
    assert source.meta.latest_exp.latest_checkpoint is None
    expected = update(source, iterator)
    update(source, iterator)
    future.set_result(None)
    source._wait_for_pending_checkpoint()
    assert json.loads((checkpoint / "rng/metadata.json").read_text())["step"] == 1
    restored = make_trainer(tmp_path / "restored")
    restored._load_checkpoint_cfg = LoadCheckpointConfig(checkpoint_path=checkpoint)
    restored._load_checkpoint()
    torch.testing.assert_close(update(restored, restored._data_iter()), expected, rtol=0, atol=0)


def test_async_checkpoint_freezes_ngram_usage_before_completion(process_group, tmp_path):
    from xtuner.v1.utils.ngram_metrics import NgramMetrics
    from xtuner.v1.utils.ngram_usage import NgramUsage
    from xtuner.v1.utils.training_metrics import TrainingMetricsRecorder

    source = make_trainer(tmp_path / "source")
    iterator = source._data_iter()
    update(source, iterator)
    source._init_async_save_resources(async_hf_export=False, async_checkpoint=True)
    future = Future()

    def stage_weights(*, weights_dir):
        source._engine.save_dcp(weights_dir)
        return future

    source._engine.async_save_dcp = stage_weights
    recorder = object.__new__(TrainingMetricsRecorder)
    recorder.ngram = object.__new__(NgramMetrics)
    recorder.ngram.usage = NgramUsage({"max_order": 2, "num_subtables": 1}, (7,))
    recorder.ngram.usage.update(np.array([[1, 0, 1]]), 1)
    source._metrics_recorder = recorder
    assert source._maybe_save()
    checkpoint = source.checkpoint_dir / "ckpt-step-1"
    recorder.ngram.usage.update(np.array([[2, 1, 2]]), 2)
    future.set_result(None)
    source._wait_for_pending_checkpoint()
    restored = NgramUsage({"max_order": 2, "num_subtables": 1}, (7,))
    restored.restore(checkpoint / NgramMetrics.checkpoint_name)
    assert restored.last_step == 1 and restored.sampled_positions == 1
    assert restored.covered.tolist() == [1]


def test_legacy_sampler_epoch_boundary(process_group, tmp_path):
    seed(19)
    source = make_trainer(tmp_path / "source")
    iterator = source._data_iter()
    for _ in range(4):
        update(source, iterator)
    source._maybe_save()
    checkpoint = source.checkpoint_dir / "ckpt-step-4"
    dataloader_state = torch.load(checkpoint / "dataloader", weights_only=True)
    dataloader_state["sampler"]["step"] = 0  # Historical modulo-only boundary encoding.
    torch.save(dataloader_state, checkpoint / "dataloader")
    expected = update(source, iterator)
    restored = make_trainer(tmp_path / "restored")
    restored._load_checkpoint_cfg = LoadCheckpointConfig(checkpoint_path=checkpoint)
    restored._load_checkpoint()
    torch.testing.assert_close(update(restored, restored._data_iter()), expected, rtol=0, atol=0)
