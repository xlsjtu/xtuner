"""Packed physical batches keep sampler offsets in source dataset rows."""

import pytest
import torch

from xtuner.v1.datasets.dataloader import Dataloader
from xtuner.v1.datasets.sampler import ParallelSampler


def grouped_collator(rows):
    # Deliberately uneven groups ensure accounting does not assume a fixed ratio.
    return [
        {"source_ids": rows[start : start + 3], "source_sample_count": len(rows[start : start + 3])}
        for start in range(0, len(rows), 3)
    ]


def make_loader(workers, *, collate_fn=grouped_collator):
    dataset = list(range(32))
    sampler = ParallelSampler(dataset, global_batch_size=8, seed=17)
    return Dataloader(dataset, sampler=sampler, batch_size=8, num_workers=workers, collate_fn=collate_fn)


def next_batch(loader, iterator, epoch):
    try:
        batch = next(iterator)
    except StopIteration:
        epoch += 1
        loader.set_epoch(epoch)
        iterator = iter(loader)
        batch = next(iterator)
    return batch, iterator, epoch


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("save_step", [1, 3, 4])
def test_grouped_context_checkpoint_resumes_source_rows(workers, save_step):
    source = make_loader(workers)
    source.set_epoch(1)
    iterator, epoch = iter(source), 1
    for _ in range(save_step):
        _, iterator, epoch = next_batch(source, iterator, epoch)
    state = source.get_state_dict()
    assert state["total_consumed_samples"] == save_step * 8
    expected = []
    for _ in range(3):
        batch, iterator, epoch = next_batch(source, iterator, epoch)
        expected.append(batch)

    restored = make_loader(workers)
    restored.load_state_dict(state)
    restored_iterator, restored_epoch = iter(restored), 1
    for batch in expected:
        actual, restored_iterator, restored_epoch = next_batch(restored, restored_iterator, restored_epoch)
        assert actual == batch
    assert restored.get_state_dict()["total_consumed_samples"] == (save_step + 3) * 8


def test_unannotated_tensor_batch_counts_one_per_source_row():
    loader = make_loader(0, collate_fn=torch.tensor)
    batch = next(iter(loader))
    assert batch.numel() == 8
    assert loader.get_state_dict()["total_consumed_samples"] == 8


def test_unannotated_dictionary_batch_counts_one_per_source_row():
    loader = make_loader(0, collate_fn=lambda rows: [{"source_id": row} for row in rows])
    assert len(next(iter(loader))) == 8
    assert loader.get_state_dict()["total_consumed_samples"] == 8
