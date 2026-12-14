"""Production provider checkpoint round trips on a real DP2/SP2 CPU mesh."""

import json
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
from provider_checkpoint_helpers import (
    build_loader,
    exercise_resume,
    load_tokenizer,
    make_plan,
    require_provider_assets,
)
from torch.distributed.device_mesh import init_device_mesh


def provider_worker(rank, root, workers, packing="native"):
    root = Path(root)
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo'}", rank=rank, world_size=4, timeout=timedelta(seconds=180)
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "sp"))
        tokenizer = load_tokenizer()
        if rank == 0:
            make_plan(root / "data", tokenizer)
        dist.barrier()
        dp = mesh["dp"]
        state, batches = exercise_resume(
            root,
            lambda: build_loader(root / "data/plan.json", tokenizer, dp, workers=workers, sp_size=2, packing=packing),
        )
        assert state["consumer"]["dp_rank"] == rank // 2
        payload = dict(state=state, batches=batches)
        gathered = [None] * 4
        dist.all_gather_object(gathered, payload)
        assert gathered[0] == gathered[1]
        assert gathered[2] == gathered[3]
        # DP shards consume distinct raw rows; SP replicas consume identical batches.
        assert gathered[0]["batches"][0]["batch"] != gathered[2]["batches"][0]["batch"]
        if rank == 0:
            for folder in ("first", "second"):
                index = json.loads((root / folder / "index.json").read_text())
                assert index["world"] == 4
                assert [item["rank"] for item in index["shards"]] == [0, 1, 2, 3]
        # Failure on one rank must fail collectively and never publish a partial checkpoint.
        from xtuner.v1.datasets.interntrain import checkpoint

        original = checkpoint._atomic
        candidate = build_loader(root / "data/plan.json", tokenizer, dp, workers=workers, sp_size=2, packing=packing)
        try:
            candidate_iterator = iter(candidate)
            for _ in range(3):
                next(candidate_iterator)
            if rank == 1:

                def failed_write(*_args, **_kwargs):
                    raise OSError("rank-one storage failure")

                checkpoint._atomic = failed_write
            with pytest.raises(RuntimeError, match="checkpoint failed"):
                candidate.save_checkpoint(root / "failed")
            dist.barrier()
            assert not (root / "failed/index.json").exists()
        finally:
            checkpoint._atomic = original
            candidate.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("workers", [0, 2])
def test_provider_dp2_sp2_checkpoint(tmp_path, workers):
    require_provider_assets()
    # Match production torchrun: fresh rank interpreters retain Linux's default
    # fork DataLoader workers. mp.spawn would force spawn inside every rank and
    # require pickling native provider wrapper classes, which is not supported.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=4",
            str(Path(__file__).resolve()),
            str(tmp_path),
            str(workers),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    assert mp.get_start_method() == "fork", "This gate targets the production Linux fork worker context"
    provider_worker(
        int(os.environ["RANK"]), sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "native"
    )
