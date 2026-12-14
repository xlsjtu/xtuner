"""Production consumed-cursor checkpoint IO, including fail-closed file
validation."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from provider_checkpoint_helpers import (
    build_loader,
    exercise_resume,
    load_tokenizer,
    make_plan,
    require_provider_assets,
)

from xtuner.v1.datasets.interntrain import checkpoint
from xtuner.v1.datasets.interntrain.prefetch import ConsumedPrefetchDataloader
from xtuner.v1.datasets.interntrain.vendor.streaming_iterator import InternLMStreamingIterator


@pytest.fixture
def gloo(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo'}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def io_loader():
    """An unconsumed production iterator isolates checkpoint IO from private
    assets."""
    result = ConsumedPrefetchDataloader.__new__(ConsumedPrefetchDataloader)
    result.consumer = InternLMStreamingIterator(SimpleNamespace(num_workers=0, dataset=None), "io-fixture", 0)
    result.steps = 0
    result.packs_per_batch = 1
    return result


@pytest.mark.parametrize("workers", [0, 2])
def test_provider_consumed_checkpoint_repeated_resume(tmp_path, gloo, workers):
    require_provider_assets()
    tokenizer = load_tokenizer()
    plan = make_plan(tmp_path / "data", tokenizer)
    mesh = SimpleNamespace(size=lambda: 1, get_local_rank=lambda: 0)
    exercise_resume(tmp_path, lambda: build_loader(plan, tokenizer, mesh, workers=workers))


def test_provider_rejects_checkpoint_before_all_workers_supply_data(tmp_path, gloo):
    require_provider_assets()
    tokenizer = load_tokenizer()
    plan = make_plan(tmp_path / "data", tokenizer)
    mesh = SimpleNamespace(size=lambda: 1, get_local_rank=lambda: 0)
    loader = build_loader(plan, tokenizer, mesh, workers=2)
    try:
        next(iter(loader))
        with pytest.raises(RuntimeError, match="checkpoint failed") as error:
            loader.save_checkpoint(tmp_path / "early")
        assert "before every InternLM worker" in str(error.value.__cause__)
        assert not (tmp_path / "early/index.json").exists()
    finally:
        loader.close()


def test_only_local_payload_read_and_duplicate_save_rejected(tmp_path, gloo, monkeypatch):
    live = io_loader()
    path = tmp_path / "checkpoint"
    live.save_checkpoint(path)
    before = (path / "rank-000000.pt").read_bytes()
    reads = []
    original = torch.load

    def tracked(path, **kwargs):
        reads.append(Path(path).name)
        return original(path, **kwargs)

    monkeypatch.setattr(torch, "load", tracked)
    restored = io_loader()
    restored.load_checkpoint(path)
    assert restored.get_state_dict() == live.get_state_dict()
    assert reads == ["rank-000000.pt"]
    with pytest.raises(RuntimeError, match="checkpoint failed"):
        live.save_checkpoint(path)
    assert (path / "rank-000000.pt").read_bytes() == before


def test_incomplete_write_does_not_publish_index(tmp_path, gloo, monkeypatch):
    path = tmp_path / "checkpoint"

    def failed_write(*_args, **_kwargs):
        raise OSError("injected storage failure")

    monkeypatch.setattr(checkpoint, "_atomic", failed_write)
    with pytest.raises(RuntimeError, match="checkpoint failed"):
        io_loader().save_checkpoint(path)
    assert not (path / "index.json").exists()
    with pytest.raises(ValueError, match="completion index"):
        io_loader().load_checkpoint(path)


@pytest.mark.parametrize(
    "damage",
    [
        "corrupt",
        "missing",
        "world",
        "identity",
        "rank",
        "member_symlink",
        "root_symlink",
        "index_symlink",
        "unsafe_name",
    ],
)
def test_checkpoint_rejects_damage_before_restore(tmp_path, gloo, damage):
    path = tmp_path / "checkpoint"
    io_loader().save_checkpoint(path)
    member = path / "rank-000000.pt"
    index = json.loads((path / "index.json").read_text())
    if damage == "corrupt":
        member.write_bytes(member.read_bytes() + b"corruption")
    elif damage == "missing":
        member.unlink()
    elif damage in ("world", "identity"):
        index[damage] = 2 if damage == "world" else "other-data"
    elif damage == "rank":
        index["shards"][0]["rank"] = 1
    elif damage == "unsafe_name":
        index["shards"][0]["file"] = "../rank-000000.pt"
    elif damage == "member_symlink":
        member.rename(tmp_path / "payload.pt")
        member.symlink_to(tmp_path / "payload.pt")
    (path / "index.json").write_text(json.dumps(index))
    if damage == "root_symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(path, target_is_directory=True)
        path = alias
    elif damage == "index_symlink":
        (path / "index.json").rename(tmp_path / "index.json")
        (path / "index.json").symlink_to(tmp_path / "index.json")
    restored = io_loader()
    with pytest.raises(ValueError):
        restored.load_checkpoint(path)
    assert restored.consumer.samples == 0
