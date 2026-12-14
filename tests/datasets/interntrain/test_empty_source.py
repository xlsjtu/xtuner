"""Checkpoint native empty-source state through the actual provider/consumer
path."""

from types import SimpleNamespace

import pytest
import torch.distributed as dist
from provider_checkpoint_helpers import (
    build_loader,
    exercise_resume,
    load_tokenizer,
    make_plan,
    require_provider_assets,
)


@pytest.mark.parametrize("workers", [0, 2])
def test_provider_empty_source_sampling_survives_repeated_checkpoint(tmp_path, workers):
    require_provider_assets()
    tokenizer = load_tokenizer()
    plan = make_plan(tmp_path / "data", tokenizer, empty=True)
    mesh = SimpleNamespace(size=lambda: 1, get_local_rank=lambda: 0)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo'}", rank=0, world_size=1)
    try:
        before, expected = exercise_resume(tmp_path, lambda: build_loader(plan, tokenizer, mesh, workers=workers))
        consumer = before["consumer"]
        cursors = list(consumer["worker_cursors"].values()) if workers else [consumer["cursor"]]
        for cursor in cursors:
            assert cursor["empty_pass_times"]["empty"] == 8
            assert cursor["used_epochs"]["empty"] == 8
            assert cursor["consumed_samples"].get("empty", 0) == 0
            assert cursor["dataset_weights"] == [1.0, 1.0, 0]
        assert all("empty" not in batch["sources"] for batch in expected)
    finally:
        dist.destroy_process_group()
