"""Original MMIDIDX token reader with loss/boundary sidecars for paired
controls.

This is an offline reader control, not the default offline collator: the latter cannot represent the online messages'
masks and packed boundaries by itself.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from pydantic import ConfigDict

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.datasets.config import BaseDataloaderConfig
from xtuner.v1.datasets.dataloader import BaseDataloader
from xtuner.v1.datasets.megatron_indexed import MegatronIndexedDataset


FIELDS = ("input_ids", "shifted_labels", "cu_seq_lens_q", "cu_seq_lens_k", "position_ids")


def fingerprint(item):
    ctx = item["seq_ctx"]
    h = hashlib.sha256()
    for name in FIELDS:
        value = item["shifted_labels"] if name == "shifted_labels" else getattr(ctx, name)
        value = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    h.update(json.dumps([int(ctx.max_length_q), int(ctx.max_length_k), int(ctx.num_padding)]).encode())
    return h.hexdigest()


def write_packs(root, batches, *, identity):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    sizes = []
    pointers = []
    metadata = []
    pointer = 0
    groups = []
    with (
        (root / "tokens.bin").open("xb") as tokens,
        (root / "labels.bin").open("xb") as labels,
        (root / "positions.bin").open("xb") as positions,
    ):
        for batch in batches:
            groups.append(len(batch))
            for item in batch:
                ctx = item["seq_ctx"]
                ids = ctx.input_ids.detach().cpu().numpy().reshape(-1)
                target = item["shifted_labels"].detach().cpu().numpy().reshape(-1)
                if ids.shape != target.shape:
                    raise ValueError("Input and target shape differ")
                sizes.append(len(ids))
                pointers.append(pointer)
                pointer += len(ids) * 4
                tokens.write(ids.astype("<i4").tobytes())
                labels.write(target.astype("<i4").tobytes())
                position = ctx.position_ids.detach().cpu().numpy().reshape(-1)
                if position.shape != ids.shape:
                    raise ValueError("Position and input shape differ")
                positions.write(position.astype("<i4").tobytes())
                metadata.append(
                    dict(
                        cu_q=ctx.cu_seq_lens_q.cpu().tolist(),
                        cu_k=ctx.cu_seq_lens_k.cpu().tolist(),
                        max_q=int(ctx.max_length_q),
                        max_k=int(ctx.max_length_k),
                        padding=int(ctx.num_padding),
                        fingerprint=fingerprint(item),
                        source=item.get("source"),
                        padding_tokens=item.get("padding_tokens"),
                    )
                )
    with (root / "tokens.idx").open("xb") as index:
        index.write(b"MMIDIDX\0\0")
        index.write(struct.pack("<Q", 1))
        index.write(bytes([4]))
        index.write(struct.pack("<Q", len(sizes)))
        index.write(struct.pack("<Q", len(sizes) + 1))
        index.write(np.asarray(sizes, dtype="<i4").tobytes())
        index.write(np.asarray(pointers, dtype="<i8").tobytes())
        index.write(np.arange(len(sizes) + 1, dtype="<i8").tobytes())
    members = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    (root / "manifest.json").write_text(
        json.dumps(
            dict(schema="paired-native-indexed-v2", identity=identity, groups=groups, records=metadata, files=members),
            indent=2,
        )
        + "\n"
    )


class OfflineControlDataloader(BaseDataloader):
    def __init__(self, root, *, identity=None):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["schema"] != "paired-native-indexed-v2":
            raise ValueError(
                "Offline control requires paired-native-indexed-v2 with exact position IDs; v1 is unsupported"
            )
        if identity is not None and self.manifest["identity"] != identity:
            raise ValueError("Offline control identity differs")
        if "positions.bin" not in self.manifest["files"]:
            raise ValueError("Offline v2 requires exact position IDs")
        for name, sha in self.manifest["files"].items():
            if Path(name).name != name or hashlib.sha256((self.root / name).read_bytes()).hexdigest() != sha:
                raise ValueError("Offline member mismatch")
        self.dataset = MegatronIndexedDataset(self.root / "tokens")
        self.targets = np.memmap(self.root / "labels.bin", mode="r", dtype="<i4")
        self.positions = np.memmap(self.root / "positions.bin", mode="r", dtype="<i4")
        self.offsets = np.cumsum([0] + [len(self.dataset[i]["input_ids"]) for i in range(len(self.dataset))])
        self.batch = 0
        if self.positions.shape != self.targets.shape:
            raise ValueError("Offline position/target sidecar size mismatch")

    @property
    def steps(self) -> int:
        return self.batch

    def __iter__(self):
        groups = self.manifest["groups"]
        first = sum(groups[: self.batch])
        for index in range(self.batch, len(groups)):
            result = []
            for row in range(first, first + groups[index]):
                ids = self.dataset[row]["input_ids"]
                meta = self.manifest["records"][row]
                ctx = SequenceContext(
                    input_ids=torch.tensor([ids], dtype=torch.long),
                    cu_seq_lens_q=torch.tensor(meta["cu_q"], dtype=torch.int32),
                    cu_seq_lens_k=torch.tensor(meta["cu_k"], dtype=torch.int32),
                    max_length_q=meta["max_q"],
                    max_length_k=meta["max_k"],
                    num_padding=meta["padding"],
                    position_ids=(
                        torch.tensor(
                            np.asarray(self.positions[self.offsets[row] : self.offsets[row + 1]]), dtype=torch.long
                        ).unsqueeze(0)
                    ),
                )
                item = dict(
                    seq_ctx=ctx,
                    shifted_labels=torch.tensor(
                        np.asarray(self.targets[self.offsets[row] : self.offsets[row + 1]]), dtype=torch.long
                    ).unsqueeze(0),
                )
                if meta.get("padding_tokens") is not None:
                    item["padding_tokens"] = meta["padding_tokens"]
                if fingerprint(item) != meta["fingerprint"]:
                    raise ValueError("Offline context differs from preprocessing fingerprint")
                result.append(item)
            first += groups[index]
            self.batch = index + 1
            self.last_batch_sources = [
                self.manifest["records"][row].get("source") for row in range(first - groups[index], first)
            ]
            yield result

    def get_state_dict(self):
        return dict(identity=self.manifest["identity"], batch=self.batch)

    def load_state_dict(self, state):
        if (
            state["identity"] != self.manifest["identity"]
            or type(state["batch"]) is not int
            or not 0 <= state["batch"] <= len(self.manifest["groups"])
        ):
            raise ValueError("Invalid offline cursor")
        self.batch = state["batch"]

    def set_epoch(self, epoch):
        raise RuntimeError("A paired control must not recycle its frozen input")

    def save_checkpoint(self, path: str | Path) -> None:
        import torch.distributed as dist

        from . import checkpoint as shards

        root = Path(path)
        root.mkdir(parents=True, exist_ok=True)
        rank, world = dist.get_rank(), dist.get_world_size()

        def checked(action):
            error = None
            try:
                action()
            except Exception as exc:
                error = exc
            flag = torch.tensor(int(error is not None), device=shards._device(dist.group.WORLD))
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if flag.item():
                raise RuntimeError("offline cursor checkpoint failed on a rank") from error

        def local():
            if root.is_symlink():
                raise ValueError("aliased offline checkpoint root")
            member = root / f"rank-{rank:06d}.pt"
            shards._atomic(member, lambda f: torch.save(self.get_state_dict(), f))
            shards._write_json(
                root / f"rank-{rank:06d}.receipt.json",
                dict(rank=rank, world=world, identity=self.manifest["identity"], **shards._metadata(member)),
            )

        checked(local)

        def publish():
            if rank:
                return
            receipts = [json.loads((root / f"rank-{r:06d}.receipt.json").read_text()) for r in range(world)]
            if any(v["rank"] != r or v["world"] != world for r, v in enumerate(receipts)):
                raise ValueError("offline checkpoint rank layout differs")
            for receipt in receipts:
                shards._checked_file(root, receipt)
            shards._write_json(
                root / "index.json", dict(schema="independent-offline-cursors-v1", world=world, shards=receipts)
            )

        checked(publish)

    def load_checkpoint(self, path: str | Path) -> None:
        import torch.distributed as dist

        from . import checkpoint as shards

        root = Path(path)
        index = json.loads((root / "index.json").read_text())
        rank, world = dist.get_rank(), dist.get_world_size()
        if (
            index.get("schema") != "independent-offline-cursors-v1"
            or index.get("world") != world
            or len(index["shards"]) != world
        ):
            raise ValueError("offline checkpoint schema/topology differs")
        receipt = index["shards"][rank]
        if receipt["rank"] != rank or receipt["world"] != world or receipt["identity"] != self.manifest["identity"]:
            raise ValueError("offline checkpoint identity differs")
        self.load_state_dict(torch.load(shards._checked_file(root, receipt), map_location="cpu", weights_only=False))


class OfflineControlConfig(BaseDataloaderConfig):
    model_config = ConfigDict(extra="forbid")
    root: str
    pad_token_id: int = 248319
    pack_to_max_length: bool = True

    def build(self, tokenizer, dp_mesh, global_batch_size, micro_batch_size, seed, shuffle=True, total_step=None):
        loader = OfflineControlDataloader(Path(self.root) / f"rank-{dp_mesh.get_local_rank():06d}")
        if total_step is not None and total_step > len(loader.manifest["groups"]):
            raise ValueError("Offline capture shorter than requested control")
        return loader
