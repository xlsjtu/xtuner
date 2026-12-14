"""Distribute packs from each logical reader across physical DP lanes."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch.distributed as dist

from xtuner.v1.datasets.interntrain.prefetch import ConsumedPrefetchDataloader
from xtuner.v1.utils.profile_ranges import profile_range


SCHEMA = "interntrain-virtual-dp-expansion-gbs128-v2"
_GROUPS = {}


def group(ranks):
    # As in the native SP/S2 wrappers, reuse groups across fresh-loader restores.
    # Re-creating overlapping local-sync groups gives rank-local creation counters
    # different histories and can deadlock on a subsequent loader constructor.
    ranks = tuple(ranks)
    key = (id(dist.group.WORLD), ranks)
    if key not in _GROUPS:
        _GROUPS[key] = dist.new_group(list(ranks), backend="gloo", use_local_synchronization=True)
    return _GROUPS[key]


class ExpandedDataloader:
    def __init__(self, factory, *, sp=16, logical_dp=32, lanes=2, gas=2):
        self.sp, self.logical_dp, self.lanes, self.gas = sp, logical_dp, lanes, gas
        self.rank, world = dist.get_rank(), dist.get_world_size()
        if world != sp * logical_dp * lanes:
            raise ValueError("Expanded model world differs from explicit geometry")
        width = sp * lanes
        self.virtual = self.rank // width
        self.leader = self.virtual * width
        self.lane = (self.rank - self.leader) // sp
        self.is_owner = self.rank == self.leader
        self.is_dp_leader = self.rank % sp == 0
        self.local_group = group(range(self.leader, self.leader + width))
        self.sp_leader = self.leader + self.lane * sp
        self.sp_group = group(range(self.sp_leader, self.sp_leader + sp))
        self.scatter_group = None
        if self.is_dp_leader:
            self.scatter_group = group(self.leader + i * sp for i in range(lanes))
        self.base = None
        status = [None]
        if self.is_owner:
            try:
                pg = group(i * width for i in range(logical_dp))
                mesh = SimpleNamespace(
                    size=lambda: logical_dp, get_local_rank=lambda: self.virtual, get_group=lambda: pg
                )
                self.base = factory(mesh)
                if self.base.packs_per_batch != lanes * gas:
                    raise ValueError("Logical batch does not equal expansion factor")
                status[0] = {"identity": self.base.consumer.identity, "receipt": self.base.runtime_receipt}
            except Exception as exc:
                status[0] = {"error": repr(exc)}
        dist.broadcast_object_list(status, src=self.leader, group=self.local_group)
        if "error" in status[0]:
            raise RuntimeError(status[0]["error"])
        self.base_identity = status[0]["identity"]
        self.runtime_receipt = dict(
            status[0]["receipt"], physical_world=world, logical_world=logical_dp * sp, expansion=lanes
        )
        self.geometry = dict(sp=sp, logical_dp=logical_dp, lanes=lanes, gas=gas)
        self.identity = hashlib.sha256(
            json.dumps(
                dict(
                    base=self.base_identity,
                    geometry=self.geometry,
                    implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self.consumer = SimpleNamespace(identity=self.identity)
        self.packs_per_batch, self.steps = gas, 0
        self.last_batch_sources = []
        self._started = False

    @property
    def train_state(self):
        return self.base.train_state if self.is_owner else None

    def __iter__(self):
        self._started = True
        iterator = iter(self.base) if self.is_owner else None
        while True:
            status, payloads = [None], None
            if self.is_owner:
                try:
                    with profile_range(2, "reader.next"):
                        batch = next(iterator)
                    sources = self.base.last_batch_sources
                    if len(batch) != self.lanes * self.gas or len(sources) != self.lanes * self.gas:
                        raise ValueError("Logical payload/source batch geometry changed")
                    payloads = [
                        (batch[i * self.gas : (i + 1) * self.gas], sources[i * self.gas : (i + 1) * self.gas])
                        for i in range(self.lanes)
                    ]
                    status[0] = "ok"
                except StopIteration:
                    status[0] = "end"
                except Exception as exc:
                    status[0] = repr(exc)
            with profile_range(2, "reader.status"):
                dist.broadcast_object_list(status, src=self.leader, group=self.local_group)
            if status[0] == "end":
                return
            if status[0] != "ok":
                raise RuntimeError("Logical reader: " + status[0])
            received = [None]
            if self.is_dp_leader:
                with profile_range(2, "reader.dp_scatter"):
                    dist.scatter_object_list(received, payloads, src=self.leader, group=self.scatter_group)
            with profile_range(2, "reader.sp_broadcast"):
                dist.broadcast_object_list(received, src=self.sp_leader, group=self.sp_group)
            batch, self.last_batch_sources = received[0]
            self.steps += 1
            yield batch

    def get_state_dict(self):
        # Only logical reader owners store large S2 pending payloads.
        return dict(
            schema=SCHEMA,
            identity=self.identity,
            geometry=self.geometry,
            steps=self.steps,
            owner=self.leader,
            base=self.base.get_state_dict() if self.is_owner else None,
        )

    def load_state_dict(self, state):
        if self._started or self.steps:
            raise ValueError("Restore requires a fresh expanded loader")
        if (
            state.get("schema") != SCHEMA
            or state.get("identity") != self.identity
            or state.get("geometry") != self.geometry
            or state.get("owner") != self.leader
        ):
            raise ValueError("Expanded cursor identity/geometry/owner differs")
        error = [None]
        if self.is_owner:
            try:
                if state["base"]["steps"] != state["steps"]:
                    raise ValueError("Expanded/S2 step mismatch")
                self.base.load_state_dict(state["base"])
            except Exception as exc:
                error[0] = repr(exc)
        elif state["base"] is not None:
            raise ValueError("Follower unexpectedly contains producer state")
        dist.broadcast_object_list(error, src=self.leader, group=self.local_group)
        if error[0]:
            raise RuntimeError(error[0])
        self.steps = state["steps"]

    def load_checkpoint(self, path):
        # Cursor identity includes the data geometry; same-contract resumes are exact.
        return ConsumedPrefetchDataloader.load_checkpoint(self, path)

    save_checkpoint = ConsumedPrefetchDataloader.save_checkpoint
    set_epoch = ConsumedPrefetchDataloader.set_epoch

    def close(self):
        if self.base is not None:
            self.base.close()
