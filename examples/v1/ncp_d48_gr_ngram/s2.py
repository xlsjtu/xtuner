"""Bounded online S2: group encoded packs globally or within each reader.

Only metadata is gathered. Token payloads move directly to their destination.
Unconsumed reordered packs are part of the checkpoint, alongside the upstream
consumer cursor. No finite catalog or duplicate/refill samples are required.
"""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from xtuner.v1.datasets.dataloader import BaseDataloader
from xtuner.v1.datasets.interntrain.prefetch import ConsumedPrefetchDataloader
from xtuner.v1.datasets.sampler import get_length_grouped_indices
from xtuner.v1.utils.profile_ranges import profile_range


_GROUPS = {}


def pack_cost(item, metric):
    """Return a grouping proxy, excluding suffix padding from document-square
    cost."""
    ctx = item["seq_ctx"]
    if metric == "longest":
        return int(ctx.max_length_q)
    if metric != "document_squared":
        raise ValueError("Unknown S2 cost metric")
    boundaries = ctx.cu_seq_lens_q
    if boundaries.ndim != 1:
        raise ValueError("S2 requires one-dimensional document boundaries")
    edges = boundaries.tolist()
    if len(edges) < 2 or edges[0] != 0 or any(b < a for a, b in zip(edges, edges[1:])):
        raise ValueError("Invalid S2 document boundaries")
    padding = int(ctx.num_padding)
    if not 0 <= padding <= edges[-1]:
        raise ValueError("Invalid S2 suffix padding")
    valid = edges[-1] - padding
    if padding and valid not in edges:
        raise ValueError("S2 suffix padding must have its own document boundary")
    lengths = [min(b, valid) - min(a, valid) for a, b in zip(edges, edges[1:])]
    # Python integers avoid int32 overflow at long context lengths. All-pad
    # recovery packs have zero work and must remain in the sample stream.
    return sum(length * length for length in lengths)


class S2Dataloader(BaseDataloader):
    def __init__(
        self,
        base,
        dp_mesh,
        *,
        window_batches,
        seed,
        total_step=None,
        mode="global",
        cost_metric="document_squared",
        reader_dp_width=1,
    ):
        if window_batches < 1 or (total_step is not None and total_step < 1):
            raise ValueError("S2 window and training budget must be positive")
        first_window = window_batches if total_step is None else min(window_batches, total_step)
        if first_window * base.packs_per_batch < base.runtime_receipt["workers"]:
            raise ValueError("S2 first window must consume at least one pack from every DataLoader worker")
        if mode not in ("global", "reader_local") or cost_metric not in ("longest", "document_squared"):
            raise ValueError("Unknown S2 mode or cost metric")
        if reader_dp_width < 1 or base.packs_per_batch % reader_dp_width:
            raise ValueError("S2 reader DP width must exactly divide the reader batch")
        if mode == "global" and reader_dp_width != 1:
            raise ValueError("Global S2 does not implement expanded physical-DP grouping")
        self.base = base
        self.rank, self.world = dp_mesh.get_local_rank(), dp_mesh.size()
        ranks = tuple(dist.get_process_group_ranks(dp_mesh.get_group()))
        key = (id(dist.group.WORLD), ranks)
        if key not in _GROUPS:
            _GROUPS[key] = dist.new_group(ranks=list(ranks), backend="gloo", use_local_synchronization=True)
        self.group = _GROUPS[key]
        self.window_batches, self.seed, self.total_step = window_batches, seed, total_step
        self.packs_per_batch = base.packs_per_batch
        self.mode, self.cost_metric, self.reader_dp_width = mode, cost_metric, reader_dp_width
        self.steps = self.window_index = 0
        self.pending = []
        self._iterator = None
        self._executor = None
        self._future = None
        self._committed_base = None
        self.geometry = dict(
            window_batches=window_batches,
            seed=seed,
            total_step=total_step,
            packs_per_batch=self.packs_per_batch,
            world=self.world,
            mode=mode,
            cost_metric=cost_metric,
            reader_dp_width=reader_dp_width,
        )
        identity = hashlib.sha256(
            json.dumps(
                dict(
                    base=base.consumer.identity,
                    geometry=self.geometry,
                    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        identities = [None] * self.world
        dist.all_gather_object(identities, identity, group=self.group)
        if len(set(identities)) != 1:
            raise ValueError("S2 data ranks have different stream/geometry identities")
        self.consumer = SimpleNamespace(identity=identity)
        self.runtime_receipt = dict(base.runtime_receipt, identity=identity, s2=self.geometry)

    @property
    def train_state(self):
        return self.base.train_state

    def _read_window(self, count):
        if self._iterator is None:
            self._iterator = iter(self.base)
        local, error = [], None
        try:
            for _ in range(count):
                batch = next(self._iterator)
                if len(batch) != self.packs_per_batch:
                    raise ValueError("S2 local batch geometry changed")
                local.extend(zip(batch, self.base.last_batch_sources, strict=True))
            lengths = [pack_cost(item, self.cost_metric) for item, _ in local]
            if any(length < 0 for length in lengths):
                raise ValueError("S2 requires nonnegative pack costs")
            state = copy.deepcopy(self.base.get_state_dict())
        except Exception as exc:
            error = exc
            state = None
        return local, lengths if error is None else [], error, state

    def _refill(self, produced_steps, window_index, prepared=None):
        count = self.window_batches
        if self.total_step is not None:
            count = min(count, self.total_step - produced_steps)
        if count <= 0:
            return
        local, lengths, error, state = self._read_window(count) if prepared is None else prepared
        with profile_range(3, "s2.reader_barrier"):
            status = torch.tensor([int(error is not None)], dtype=torch.int64)
            dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.group)
        if status.item():
            raise RuntimeError("S2 upstream window failed on a data rank") from error
        if self.mode == "reader_local":
            return self._local_refill(local, lengths), state
        gathered = [None] * self.world
        dist.all_gather_object(gathered, lengths, group=self.group)
        if any(len(row) != len(local) for row in gathered):
            raise ValueError("S2 data ranks have different window sizes")
        global_lengths = [gathered[r][i] for i in range(len(local)) for r in range(self.world)]
        multiplier = min(count // 4, 50) or 1
        permutation = get_length_grouped_indices(
            global_lengths,
            multiplier * self.packs_per_batch * self.world,
            self.world,
            torch.Generator().manual_seed(self.seed + window_index),
            random.Random(self.seed + window_index),
        )
        outbound = [[] for _ in range(self.world)]
        for slot, index in enumerate(permutation):
            source_rank, source_index = index % self.world, index // self.world
            if source_rank == self.rank:
                outbound[slot % self.world].append((slot // self.world, local[source_index]))
        buffers = [pickle.dumps(payload, protocol=5) for payload in outbound]
        sizes = torch.tensor([len(buf) for buf in buffers], dtype=torch.int64)
        recv_sizes = torch.empty_like(sizes)
        dist.all_to_all_single(recv_sizes, sizes, group=self.group)
        send = torch.frombuffer(bytearray(b"".join(buffers)), dtype=torch.uint8)
        recv = torch.empty(int(recv_sizes.sum()), dtype=torch.uint8)
        dist.all_to_all_single(recv, send, recv_sizes.tolist(), sizes.tolist(), group=self.group)
        received, offset = [], 0
        for size in recv_sizes.tolist():
            received.extend(pickle.loads(recv[offset : offset + size].numpy().tobytes()))
            offset += size
        received.sort(key=lambda pair: pair[0])
        if [slot for slot, _ in received] != list(range(len(local))):
            raise RuntimeError("S2 payload permutation is incomplete")
        ordered = [payload for _, payload in received]
        pending = [ordered[i : i + self.packs_per_batch] for i in range(0, len(ordered), self.packs_per_batch)]
        return pending, state

    def _local_refill(self, local, costs):
        """Pair packs locally in descending cost order, then emit lane-major batches."""
        width = self.reader_dp_width
        gas = self.packs_per_batch // width
        order = sorted(range(len(local)), key=lambda i: (-costs[i], i))
        rounds = [order[i : i + width] for i in range(0, len(order), width)]
        # The downstream expansion contract is lane-major, then microbatch:
        # each of `width` physical DPs receives `gas` consecutive local packs.
        return [
            [local[rounds[start + micro][lane]] for lane in range(width) for micro in range(gas)]
            for start in range(0, len(rounds), gas)
        ]

    def __iter__(self):
        while self.total_step is None or self.steps < self.total_step:
            if not self.pending:
                if self._future is None:
                    # First refill also starts DataLoader workers on the main thread.
                    result = self._refill(self.steps, self.window_index)
                else:
                    with profile_range(3, "s2.prefetch_wait"):
                        prepared = self._future.result()
                    result = self._refill(self.steps, self.window_index, prepared)
                    self._future = None
                self.pending, self._committed_base = result
                self.window_index += 1
                self._start_lookahead()
            elif self._executor is None:
                # Restored pending window: regenerate speculative work from the
                # committed upstream cursor, never checkpoint speculative state.
                self._start_lookahead()
            payload = self.pending.pop(0)
            self.last_batch_sources = [source for _, source in payload]
            self.steps += 1
            yield [item for item, _ in payload]

    def _start_lookahead(self):
        produced = self.steps + len(self.pending)
        if self.total_step is not None and produced >= self.total_step:
            return
        if self._executor is None:
            # A restored loader has not spawned workers yet. Spawn here rather
            # than forking a process from the producer thread.
            if self.base.consumer.iterator is None:
                self.base.consumer.iterator = iter(self.base.loader)
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="interntrain-s2")
        count = (
            self.window_batches if self.total_step is None else min(self.window_batches, self.total_step - produced)
        )
        self._future = self._executor.submit(self._read_window, count)

    def get_state_dict(self):
        return copy.deepcopy(
            dict(
                schema="interntrain-online-s2-v1",
                geometry=self.geometry,
                identity=self.consumer.identity,
                steps=self.steps,
                window_index=self.window_index,
                pending=self.pending,
                base=self._committed_base if self._committed_base is not None else self.base.get_state_dict(),
            )
        )

    def load_state_dict(self, state):
        if self.steps or self._iterator is not None:
            raise ValueError("Restore S2 into a fresh loader")
        if (
            state.get("schema") != "interntrain-online-s2-v1"
            or state.get("geometry") != self.geometry
            or state.get("identity") != self.consumer.identity
        ):
            raise ValueError("S2 checkpoint identity/geometry differs")
        steps, window = state["steps"], state["window_index"]
        pending = state["pending"]
        if (
            type(steps) is not int
            or steps < 0
            or type(window) is not int
            or window < 0
            or not isinstance(pending, list)
            or len(pending) >= self.window_batches
            or any(len(batch) != self.packs_per_batch for batch in pending)
            or state["base"]["steps"] != steps + len(pending)
            or window != (state["base"]["steps"] + self.window_batches - 1) // self.window_batches
            or (self.total_step is not None and steps + len(pending) > self.total_step)
        ):
            raise ValueError("Invalid S2 consumed/pending cursor")
        self.base.load_state_dict(state["base"])
        self.steps, self.window_index, self.pending = steps, window, copy.deepcopy(pending)
        self._committed_base = copy.deepcopy(state["base"])

    set_epoch = ConsumedPrefetchDataloader.set_epoch
    save_checkpoint = ConsumedPrefetchDataloader.save_checkpoint
    load_checkpoint = ConsumedPrefetchDataloader.load_checkpoint

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        self.base.close()
