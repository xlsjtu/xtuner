"""Indexed native samples with the reference consumer-owned worker cursors.

The producer's speculative position is never used as a checkpoint cursor.
"""

from __future__ import annotations

import copy
import gc
import json
from pathlib import Path

import torch
import torch.distributed as dist

from xtuner.v1.datasets.dataloader import BaseDataloader

from . import checkpoint
from .vendor.streaming_iterator import InternLMStreamingIterator


SCHEMA = "interntrain-consumed-workers-v1"


def initialize_worker(_worker_id):
    gc.enable()


def collate_sample(sample):
    """Reference MBZ=1 collator; keep native labels and boundary arrays."""
    data, state = sample["data"], sample["state_dict"]
    name = state["dataset_name"]
    cursor = {
        key: state[key]
        for key in (
            "rng_state",
            "consumed_samples",
            "used_epochs",
            "epochs_to_use",
            "worker_info",
            "cursor_mode",
            "worker_offset",
            "dataset_weights",
            "empty_pass_times",
        )
    }
    cursor.update(
        multiple_packed_states=dict(state["multiple_packed_states"]),
        dataset_consumed_tokens={name: len(data["input_ids"])},
        batch_composition=[name],
    )
    inputs = dict(
        input_ids=torch.tensor(data["input_ids"], dtype=torch.long).unsqueeze(0),
        indexes=torch.tensor(data["indexes"], dtype=torch.long).unsqueeze(0),
        cu_seqlens=[torch.tensor(data["cu_seqlens"], dtype=torch.int32)],
    )
    if "type_ids" in data:
        inputs["padding_mask"] = torch.tensor(data["type_ids"], dtype=torch.long).eq(-1).unsqueeze(0)
    return dict(
        inputs=inputs,
        labels=torch.tensor(data["labels"], dtype=torch.long).unsqueeze(0),
        state_dict=cursor,
    )


class ConsumedPrefetchDataloader(BaseDataloader):
    def __init__(self, native, *, workers, prefetch_factor, identity, seed, pin_memory=False):
        from .vendor.weighted_dataset import StreamingWeightedDataset

        original = native._dataloader.dataset
        # Preserve the frozen source ordering, weights, epoch policy and DP seed.
        dataset = StreamingWeightedDataset(
            datasets=original.datasets,
            dataset_weights=list(original.dataset_weights),
            epochs_to_use=original.origin_epochs_to_use,
            seed=seed,
            dp_rank=native._dp_rank,
            cursor_deltas=True,
            iterator_cache_size=0,
        )
        generator = torch.Generator().manual_seed(seed + native._dp_rank)
        kwargs = dict(
            dataset=dataset,
            batch_size=None,
            num_workers=workers,
            collate_fn=collate_sample,
            pin_memory=pin_memory,
            generator=generator,
            worker_init_fn=initialize_worker if workers else None,
        )
        if workers:
            kwargs.update(prefetch_factor=prefetch_factor, persistent_workers=True)
        self.loader = torch.utils.data.DataLoader(**kwargs)
        self.consumer = InternLMStreamingIterator(self.loader, identity, native._dp_rank)
        self.native = native
        self.runtime_receipt = dict(
            identity=identity,
            workers=workers,
            prefetch_factor=prefetch_factor,
            schema=SCHEMA,
            source_weights=list(original.dataset_weights),
            source_names=[part.name for part in original.datasets],
        )
        self.packs_per_batch = native.bs_per_iter * native.iters_per_step
        self.steps = 0

    @property
    def train_state(self):
        return self.native.train_state

    def __iter__(self):
        while True:
            packs = []
            self.last_batch_sources = []
            for _ in range(self.packs_per_batch):
                packs.append(next(self.consumer))
                self.last_batch_sources.extend(self.consumer.cursor["batch_composition"])
            inputs = dict(
                input_ids=torch.cat([p["inputs"]["input_ids"] for p in packs]),
                indexes=torch.cat([p["inputs"]["indexes"] for p in packs]),
                cu_seqlens=[p["inputs"]["cu_seqlens"][0] for p in packs],
            )
            if all("padding_mask" in p["inputs"] for p in packs):
                inputs["padding_mask"] = torch.cat([p["inputs"]["padding_mask"] for p in packs])
            labels = torch.cat([p["labels"] for p in packs])
            self.steps += 1
            yield self.native._convert((inputs, labels))

    def set_epoch(self, epoch):
        raise RuntimeError("Streaming data uses persistent source epochs, not Trainer epoch resets")

    def get_state_dict(self):
        return dict(
            schema=SCHEMA, steps=self.steps, packs_per_batch=self.packs_per_batch, consumer=self.consumer.save_state()
        )

    def load_state_dict(self, state):
        if state.get("schema") != SCHEMA or state.get("packs_per_batch") != self.packs_per_batch:
            raise ValueError("Consumed cursor schema/batch geometry differs")
        steps = state.get("steps")
        if type(steps) is not int or steps < 0:
            raise ValueError("Invalid consumed optimizer-step count")
        self.consumer.load_state_dict(copy.deepcopy(state["consumer"]), expected_samples=steps * self.packs_per_batch)
        self.steps = steps

    def save_checkpoint(self, path):
        root = Path(path)
        rank, world = dist.get_rank(), dist.get_world_size()
        identity = self.consumer.identity
        device = checkpoint._device(dist.group.WORLD)

        def checked(action):
            error = None
            result = None
            try:
                result = action()
            except Exception as exc:
                error = exc
            status = torch.tensor([int(error is not None)], dtype=torch.int64, device=device)
            dist.all_reduce(status, op=dist.ReduceOp.MAX)
            if status.item():
                raise RuntimeError("Consumed-cursor checkpoint failed on a rank") from error

            return result

        # SP snapshots are collective. All ranks must finish this phase before any local file operation can fail.
        state = checked(self.get_state_dict)

        def write_local():
            root.mkdir(parents=True, exist_ok=True)
            if root.is_symlink():
                raise ValueError("Aliased checkpoint root")
            member = root / f"rank-{rank:06d}.pt"
            checkpoint._atomic(member, lambda f: torch.save(state, f))
            checkpoint._write_json(
                root / f"rank-{rank:06d}.receipt.json",
                dict(rank=rank, world=world, identity=identity, **checkpoint._metadata(member)),
            )

        checked(write_local)

        def publish():
            if rank != 0:
                return
            receipts = [json.loads((root / f"rank-{r:06d}.receipt.json").read_text()) for r in range(world)]
            if any(v["rank"] != r or v["world"] != world or v["identity"] != identity for r, v in enumerate(receipts)):
                raise ValueError("Incomplete or mismatched consumed-cursor shards")
            for receipt in receipts:
                member = root / receipt["file"]
                if not member.is_file() or member.stat().st_size != receipt["bytes"]:
                    raise ValueError("Incomplete consumed-cursor member")
            checkpoint._write_json(
                root / "index.json", dict(schema=SCHEMA, world=world, identity=identity, shards=receipts)
            )

        checked(publish)

    def load_checkpoint(self, path):
        state = None
        error = None
        try:
            root = Path(path)
            index_path = root / "index.json"
            if not root.is_dir() or root.is_symlink() or not index_path.is_file() or index_path.is_symlink():
                raise ValueError("Consumed checkpoint has no safe completion index")
            index = json.loads(index_path.read_text())
            rank, world = dist.get_rank(), dist.get_world_size()
            if (
                index.get("schema") != SCHEMA
                or index.get("world") != world
                or index.get("identity") != self.consumer.identity
                or len(index["shards"]) != world
            ):
                raise ValueError(
                    "Consumed cursor identity/topology differs; resume with the exact original training commit "
                    "or start a fresh run"
                )
            receipt = index["shards"][rank]
            if receipt["rank"] != rank or receipt["world"] != world or receipt["identity"] != self.consumer.identity:
                raise ValueError("Consumed cursor shard identity differs")
            state = torch.load(checkpoint._checked_file(root, receipt), map_location="cpu", weights_only=False)
        except Exception as exc:
            error = exc
        # Every rank must finish local I/O before any SP restore collective.
        # A missing/corrupt follower shard otherwise strands its healthy peers.
        status = torch.tensor([int(error is not None)], dtype=torch.int64, device=checkpoint._device(dist.group.WORLD))
        dist.all_reduce(status, op=dist.ReduceOp.MAX)
        if status.item():
            raise ValueError(f"Consumed checkpoint read failed on a rank: {error}") from error
        self.load_state_dict(state)

    def close(self):
        iterator = self.consumer.iterator
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
        self.consumer.iterator = None
        self.loader._iterator = None
