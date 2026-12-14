"""A corrupt expanded-DP shard must not strand peers in restore collectives."""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from examples.v1.ncp_d48_gr_ngram.expanded import ExpandedDataloader
from xtuner.v1.datasets.interntrain import checkpoint


class Cursor:
    def __init__(self):
        self.consumer = SimpleNamespace(identity="expanded-fault-injection-v1")
        self.runtime_receipt = {}
        self.packs_per_batch = 2
        self.steps = 0
        self.last_batch_sources = []

    def __iter__(self):
        while True:
            self.steps += 1
            self.last_batch_sources = ["fixture"] * 2
            yield [self.steps, self.steps]

    def get_state_dict(self):
        return dict(steps=self.steps)

    def load_state_dict(self, state):
        self.steps = state["steps"]

    def close(self):
        pass


def worker(rank, root):
    root = Path(root)
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo'}", rank=rank, world_size=4, timeout=timedelta(seconds=40)
    )
    try:

        def factory():
            return ExpandedDataloader(lambda _mesh: Cursor(), sp=1, logical_dp=2, lanes=2, gas=1)

        loader = factory()
        assert next(iter(loader)) == [1]
        partial = root / "partial-save"
        if dist.get_rank() == 1:
            partial.mkdir()
            (partial / "rank-000001.pt").write_bytes(b"existing")
        dist.barrier()
        with pytest.raises(RuntimeError, match="checkpoint failed on a rank"):
            loader.save_checkpoint(partial)
        assert not (partial / "index.json").exists()
        if dist.get_rank() == 1:
            assert (partial / "rank-000001.pt").read_bytes() == b"existing"

        folder = root / "checkpoint"
        loader.save_checkpoint(folder)
        index_path = folder / "index.json"
        member = folder / "rank-000001.pt"
        original = member.read_bytes()
        index = index_path.read_text()
        for failure in ("missing", "checksum", "deserialize"):
            if dist.get_rank() == 1:
                if failure == "missing":
                    member.unlink()
                else:
                    member.write_bytes(b"not a torch checkpoint")
                    if failure == "deserialize":
                        modified = json.loads(index)
                        modified["shards"][1].update(checkpoint._metadata(member))
                        index_path.write_text(json.dumps(modified))
            dist.barrier()
            candidate = factory()
            with pytest.raises(ValueError, match="checkpoint read failed"):
                candidate.load_checkpoint(folder)
            assert candidate.steps == 0
            dist.barrier()
            if dist.get_rank() == 1:
                member.write_bytes(original)
                index_path.write_text(index)
            dist.barrier()
            candidate.load_checkpoint(folder)
            assert candidate.steps == 1
            assert next(iter(candidate)) == [2]
            candidate.close()
        loader.close()
    finally:
        dist.destroy_process_group()


def test_expanded_follower_read_failure_and_repair(tmp_path):
    mp.start_processes(worker, args=(str(tmp_path),), nprocs=4, join=True, start_method="fork")
