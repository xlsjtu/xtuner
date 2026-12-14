"""Reader-local balance preserves payloads and consumed/pending cursor recovery."""

import copy
import pickle
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from examples.v1.ncp_d48_gr_ngram.s2 import S2Dataloader, pack_cost


def sample(lengths, padding=0, value=0):
    edges = [0]
    for length in lengths:
        edges.append(edges[-1] + length)
    return dict(
        seq_ctx=SimpleNamespace(
            input_ids=torch.full((1, edges[-1]), value, dtype=torch.int64),
            cu_seq_lens_q=torch.tensor(edges, dtype=torch.int32),
            max_length_q=max(lengths),
            num_padding=padding,
        ),
        shifted_labels=torch.full((1, edges[-1]), value + 1, dtype=torch.int64),
    )


def test_cost_is_document_square_not_tokens_or_longest():
    assert pack_cost(sample([4, 4]), "document_squared") == 32
    assert pack_cost(sample([7, 1]), "document_squared") == 50
    assert pack_cost(sample([6, 6]), "document_squared") > pack_cost(sample([7, 1]), "document_squared")
    assert pack_cost(sample([6, 6]), "longest") < pack_cost(sample([7, 1]), "longest")


def test_cost_excludes_padding_and_avoids_int32_overflow():
    assert pack_cost(sample([3, 2, 9], padding=9), "document_squared") == 13
    assert pack_cost(sample([9], padding=9), "document_squared") == 0
    assert pack_cost(sample([262144]), "document_squared") == 68719476736
    with pytest.raises(ValueError, match="own document boundary"):
        pack_cost(sample([10], padding=3), "document_squared")


@pytest.mark.parametrize("window,total", [(1, None), (8, 1)])
def test_first_window_must_cover_worker_cursors(window, total):
    base = SimpleNamespace(packs_per_batch=1, runtime_receipt={"workers": 2})
    with pytest.raises(ValueError, match="every DataLoader worker"):
        S2Dataloader(base, None, window_batches=window, seed=42, total_step=total)


def test_snapshot_failure_is_returned_as_upstream_error():
    class Base:
        last_batch_sources = ["source"]

        def __iter__(self):
            yield [{"seq_ctx": SimpleNamespace(max_length_q=4)}]

        def get_state_dict(self):
            raise RuntimeError("cannot snapshot upstream cursor")

    loader = object.__new__(S2Dataloader)
    loader.base, loader._iterator, loader.packs_per_batch = Base(), None, 1
    loader.cost_metric = "longest"
    local, lengths, error, state = loader._read_window(1)
    assert len(local) == 1 and lengths == [] and state is None
    assert isinstance(error, RuntimeError) and "snapshot upstream" in str(error)


class Reader:
    packs_per_batch = 8
    runtime_receipt = {"workers": 0}
    consumer = SimpleNamespace(identity="paired-test-stream", iterator=True)
    train_state = None
    loader = []

    def __init__(self, rank):
        self.rank, self.steps = rank, 0
        self.last_batch_sources = []

    def __iter__(self):
        while self.steps < 5:
            step = self.steps
            self.steps += 1
            self.last_batch_sources = [f"{self.rank}/{step}/{i}" for i in range(8)]
            yield [sample([1 + (step * 8 + i + self.rank) % 9, 2], value=step * 8 + i) for i in range(8)]

    def get_state_dict(self):
        return dict(steps=self.steps)

    def load_state_dict(self, state):
        self.steps = state["steps"]

    def close(self):
        pass


def snapshots(loader):
    values = []
    for batch in loader:
        values.append(
            [
                (s, p["seq_ctx"].input_ids.tolist(), p["shifted_labels"].tolist())
                for s, p in zip(loader.last_batch_sources, batch, strict=True)
            ]
        )
    return values


def distributed_worker(rank, rendezvous, output):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    mesh = SimpleNamespace(get_local_rank=lambda: rank, size=lambda: 4, get_group=lambda: dist.group.WORLD)

    def build(**kw):
        return S2Dataloader(
            Reader(rank), mesh, window_batches=3, seed=42, total_step=5, mode="reader_local", reader_dp_width=4, **kw
        )

    import random

    from xtuner.v1.datasets.sampler import get_length_grouped_indices

    plain = snapshots(Reader(rank))
    global_loader = S2Dataloader(Reader(rank), mesh, window_batches=3, seed=42, total_step=5)
    global_output = snapshots(global_loader)
    global_loader.close()
    gathered = [None] * 4
    dist.all_gather_object(gathered, dict(plain=plain, output=global_output))
    for window_index, (start, count) in enumerate([(0, 3), (3, 2)]):
        before = [
            gathered[r]["plain"][step][i] for step in range(start, start + count) for i in range(8) for r in range(4)
        ]
        after = [
            gathered[r]["output"][step][i] for step in range(start, start + count) for i in range(8) for r in range(4)
        ]
        costs = []
        for source, _, _ in before:
            r, step, i = map(int, source.split("/"))
            costs.append((1 + (step * 8 + i + r) % 9) ** 2 + 4)
        order = get_length_grouped_indices(
            costs, 32, 4, torch.Generator().manual_seed(42 + window_index), random.Random(42 + window_index)
        )
        assert after == [before[i] for i in order]

    original = dist.all_to_all_single
    dist.all_to_all_single = lambda *a, **k: (_ for _ in ()).throw(AssertionError("reader-local payload exchange"))
    try:
        baseline = build()
        with patch.object(dist, "all_gather_object", side_effect=AssertionError("reader-local cost exchange")):
            expected = snapshots(baseline)
        baseline.close()
        loader = build()
        iterator = iter(loader)
        next(iterator)
        state = loader.get_state_dict()
        pending = copy.deepcopy(state["pending"])
        iterator.close()
        loader.close()
        disk_state = f"{output}/pending-{rank}.pt"
        torch.save(state, disk_state)
        for restored_state in [state, pickle.loads(pickle.dumps(state)), torch.load(disk_state, weights_only=False)]:
            resumed = build()
            resumed.load_state_dict(restored_state)
            assert snapshots(resumed) == expected[1:]
            resumed.close()
        assert len(pending) == 2
        resumed = build()
        resumed.load_state_dict(state)
        for batch in resumed:
            costs = [pack_cost(p, "document_squared") for p in batch]
            assert costs[0::2] + costs[1::2] == sorted(costs, reverse=True)
        resumed.close()
        wrong = build(cost_metric="longest")
        with pytest.raises(ValueError, match="identity/geometry"):
            wrong.load_state_dict(state)
        wrong.close()
        wrong = build()
        corrupted = copy.deepcopy(state)
        corrupted["geometry"]["reader_dp_width"] = 1
        with pytest.raises(ValueError, match="identity/geometry"):
            wrong.load_state_dict(corrupted)
        wrong.close()
        received = [x[0] for batch in expected for x in batch]
        assert Counter(received) == Counter(f"{rank}/{step}/{i}" for step in range(5) for i in range(8))
        torch.save(dict(passed=True, steps=5, pending=2), f"{output}/rank-{rank}.pt")
    finally:
        dist.all_to_all_single = original
        dist.destroy_process_group()


def test_four_reader_replay_and_no_payload_exchange(tmp_path):
    mp.spawn(distributed_worker, args=(f"file://{tmp_path}/rendezvous", str(tmp_path)), nprocs=4, join=True)
    assert len(list(tmp_path.glob("rank-*.pt"))) == 4
