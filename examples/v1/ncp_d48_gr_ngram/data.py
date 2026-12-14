"""J20 raw text -> InternTrain readers/weighted sampling -> OBFD -> NCP contexts."""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from pydantic import ConfigDict, Field

from examples.v1.ncp_d48_gr_ngram.dependencies import PACKAGE, activate, sha256
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.datasets.config import BaseDataloaderConfig
from xtuner.v1.datasets.interntrain.prefetch import ConsumedPrefetchDataloader


SCHEMA = "ncp-d48-j20-pretrain-obfd-v2"
WRAPPERS = {
    "pretrain": ("pretrain_wrapper", "StreamingPretrainTokenizationWrapper"),
    "multimodal_text_only": ("multimodal_text_only_wrapper", "MultiModalTextOnlyWrapper"),
    "multimodal_text_dialogs": ("sft_wrapper", "StreamingMultimodalTextDialogsTokenizationWrapper"),
    "base_format": ("slots_format_wrapper", "StreamingBaseFormatTokenizationWrapper"),
}


@lru_cache(maxsize=1)
def pretrain_tokenizer(tokenizer):
    """Use the formal pretraining tokenizer with one EOS and no BOS."""
    activate()
    from internlm.data.tokenizers.tokenizer_auto import AutoHFTokenizer

    native = AutoHFTokenizer(tokenizer.name_or_path, use_logger=False, use_bos=False, use_eos=True)
    if native.eos_id != tokenizer.eos_token_id or native.pad_id != tokenizer.pad_token_id:
        raise ValueError("Native pretraining tokenizer special tokens differ from the model")
    return native


def wrapper_spec(row):
    """J20 retains the exported pretraining format on each mixed-source record."""
    spec = row.get("format_wrapper", {})
    if not isinstance(spec, dict):
        raise ValueError("J20 format_wrapper must be a mapping")
    target = spec.get("target")
    if target is None:
        if isinstance(row.get("content"), str):
            target = "pretrain"
        elif "prompt" in row and "slots" in row:
            target = "base_format"
        elif isinstance(row.get("messages"), list) and row["messages"]:
            target = (
                "multimodal_text_only"
                if all(message.get("role") == "pretrain" for message in row["messages"])
                else "multimodal_text_dialogs"
            )
    if target not in WRAPPERS:
        raise ValueError(f"Unsupported J20 pretraining wrapper: {target!r}")
    attributes = dict(spec.get("attributes", {}))
    if {"dataset", "tokenizer", "type"} & attributes.keys():
        raise ValueError("J20 wrapper attributes cannot replace implementation dependencies")
    return target, {"min_length": spec.get("min_length", 1), **attributes}


class _RecordDataset:
    def __init__(self, row, target):
        self.row = row
        self.name = "j20-" + target

    def __iter__(self):
        yield {"data": copy.deepcopy(self.row)}


def encode_record(row, tokenizer, context_length):
    """Native pretraining wrappers own rendering, EOS, shifting and long-text splitting."""
    activate()
    target, attributes = wrapper_spec(row)
    module, name = WRAPPERS[target]
    wrapper = getattr(importlib.import_module(f"internlm.data.streaming.tokenizer_wrappers.{module}"), name)

    converter = wrapper(
        dataset=_RecordDataset(row, target),
        tokenizer=pretrain_tokenizer(tokenizer),
        **{
            "tokenizer_chunk_num": 8,
            **attributes,
            "max_length_per_sample": context_length + (target == "base_format"),
            "pad_to_chunk_size": True,
            "chunk_size": 4,
            "pad_token_id": tokenizer.pad_token_id,
        },
    )
    for item in converter:
        encoded = item["data"]
        if target == "base_format":
            # The native slots wrapper emits unshifted labels. Keep one-token
            # lookahead through its truncation, then satisfy XTuner's shifted-label contract.
            encoded = {
                "input_ids": encoded["input_ids"][:context_length],
                "labels": (encoded["labels"][1:] + [-100])[:context_length],
            }
        yield encoded


def encode_document(content, tokenizer, context_length, alignment=4):
    if not isinstance(content, str) or alignment != 4:
        raise ValueError("Pretraining requires raw text and 4-token alignment")
    yield from encode_record({"content": content}, tokenizer, context_length)


def convert_batch(batch):
    inputs, labels = batch
    output = []
    for ids, target, boundaries, indexes, padding in zip(
        inputs["input_ids"], labels, inputs["cu_seqlens"], inputs["indexes"], inputs["padding_mask"], strict=True
    ):
        lengths = boundaries[1:] - boundaries[:-1]
        if (lengths <= 0).any() or (lengths % 4).any() or boundaries[-1] != ids.numel():
            raise ValueError("OBFD must preserve nonempty, 4-token-aligned document boundaries")
        num_padding = int(padding.sum())
        valid_length = ids.numel() - num_padding
        if padding[:valid_length].any() or not padding[valid_length:].all():
            raise ValueError("OBFD pack padding must be a suffix")
        if num_padding and ((target[valid_length:] != -100).any() or not (boundaries == valid_length).any()):
            raise ValueError("OBFD padding must be an ignored attention segment")
        output.append(
            dict(
                seq_ctx=SequenceContext(
                    input_ids=ids.unsqueeze(0),
                    cu_seq_lens_q=boundaries,
                    cu_seq_lens_k=boundaries.clone(),
                    max_length_q=int(lengths.max()),
                    max_length_k=int(lengths.max()),
                    position_ids=indexes.unsqueeze(0),
                    num_padding=num_padding,
                    device="cpu",
                ),
                shifted_labels=target.unsqueeze(0),
            )
        )
    return output


def build_loader(
    manifest,
    tokenizer,
    *,
    rank,
    world,
    packs_per_batch,
    index_root,
    context_length,
    buffer_tokens,
    buffer_documents,
    seed,
    workers=0,
    require_prebuilt=True,
):
    dependency = activate()
    from internlm.data.streaming.aggregation_dataset import StreamingAggregationDataset
    from internlm.data.streaming.tokenizer_wrappers.base_wrapper import StreamingTokenizationWrapper

    from examples.v1.ncp_d48_gr_ngram.formal_obfd import StreamingPackedDatasetWithOBFD

    indexed = importlib.import_module(f"{PACKAGE}.indexed_jsonl")
    packer = StreamingPackedDatasetWithOBFD
    weighted = importlib.import_module(f"{PACKAGE}.vendor.weighted_dataset").StreamingWeightedDataset

    class Reader(indexed.IndexedStreamingJsonlDataset):
        def load_state_dict(self, state):
            super().load_state_dict(state)
            self.state_dict["total_lines"] = state.get("total_lines", 0)

        def __iter__(self):
            yield from super().__iter__()
            # DP assignment must not depend on how many earlier
            # epochs a reader object happened to survive before a restart.
            self.state_dict.update(bytes_offset=0, line_shift=0, total_lines=0)

    class TextWrapper(StreamingTokenizationWrapper):
        def __init__(self, dataset):
            super().__init__(
                dataset,
                SimpleNamespace(use_bos=False, use_eos=False),
                max_length_per_sample=context_length,
                min_length=0,
            )

        def __iter__(self):
            for row in self.dataset:
                state = {"aggregation_states": copy.deepcopy(row["aggregation_states"])}
                for chunk in encode_record(row["data"], tokenizer, context_length):
                    yield dict(data=chunk, tokenization_states=state)

        def load_state_dict(self, state):
            self.dataset.load_state_dict(state["aggregation_states"])

    if require_prebuilt:
        file_rows = json.loads((Path(index_root) / "ready.json").read_text())["file_rows"]
    else:
        file_rows = {
            entry["path"]: len(indexed.get_record_offsets(entry["path"], index_root)) - 1
            for source in manifest["sources"]
            for entry in source["files"]
        }
    leaves = []
    for source in manifest["sources"]:
        readers = []
        row_offset = 0
        source_rows = sum(file_rows[entry["path"]] for entry in source["files"])
        if source_rows < 1:
            raise ValueError(f"Source {source['name']} has no documents")
        # Tiny weighted sources still need a nonempty stream on every rank.
        # Reuse source shards deterministically, without dropping or reweighting it.
        source_world = min(world, source_rows)
        source_rank = rank % source_world
        for ordinal, entry in enumerate(source["files"]):
            stat = Path(entry["path"]).stat()
            if stat.st_size != entry["size"] or stat.st_mtime_ns != entry["mtime_ns"]:
                raise ValueError(f"Manifest source changed: {entry['path']}")
            reader = Reader(
                path=entry["path"],
                data_rank=(source_rank - row_offset) % source_world,
                data_world_size=source_world,
                index_root=index_root,
                require_prebuilt=require_prebuilt,
            )
            reader.name = f"{source['name']}/{ordinal:06d}"
            readers.append(reader)
            row_offset += file_rows[entry["path"]]
        aggregate = StreamingAggregationDataset(readers, name=source["name"])
        leaves.append(
            packer(
                name=source["name"],
                dataset=TextWrapper(aggregate),
                packed_length=context_length,
                padding_idx=tokenizer.pad_token_id,
                dataset_type_id=0,
                drop_last=False,
                buffer_tokens=buffer_tokens,
                buffer_documents=buffer_documents,
            )
        )
    original = weighted(leaves, dataset_weights=[s["weight"] for s in manifest["sources"]], seed=seed, dp_rank=rank)
    identity = hashlib.sha256(
        json.dumps(
            dict(
                schema=SCHEMA,
                manifest=manifest,
                file_rows=file_rows,
                dependency=dependency,
                adapter=sha256(__file__),
                prefetch=sha256(inspect.getfile(ConsumedPrefetchDataloader)),
                backend=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                world=world,
                packs_per_batch=packs_per_batch,
                seed=seed,
                workers=workers,
                context_length=context_length,
                buffer_tokens=buffer_tokens,
                buffer_documents=buffer_documents,
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    native = SimpleNamespace(
        _dataloader=SimpleNamespace(dataset=original),
        _dp_rank=rank,
        bs_per_iter=1,
        iters_per_step=packs_per_batch,
        _convert=convert_batch,
        train_state=None,
    )
    return ConsumedPrefetchDataloader(native, workers=workers, prefetch_factor=2, identity=identity, seed=seed)


def verify_pretrain_tokenizer(tokenizer, manifest, pad_token_id):
    if tokenizer.eos_token_id != 248044 or tokenizer.pad_token_id != pad_token_id:
        raise ValueError("Require the audited Qwen3.5 tokenizer with EOS/pad 248044")
    backend = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    if backend != manifest["tokenizer_provenance"]["backend_sha256"]:
        raise ValueError("Tokenizer backend differs from the audited Qwen3.5 tokenizer")


class InternTrainOBFDConfig(BaseDataloaderConfig):
    model_config = ConfigDict(extra="forbid")
    manifest_path: str
    index_root: str
    context_length: int = Field(default=8192, ge=4)
    obfd_buffer_tokens: int = Field(default=65536, ge=4)
    obfd_buffer_documents: int = Field(default=256, ge=1)
    # Keep the reference's synchronous consumer; speculative cursors are never checkpointed.
    workers: int = 0
    pad_token_id: int = 248044
    pack_to_max_length: bool = True

    def build(
        self,
        tokenizer: Any,
        dp_mesh: Any,
        global_batch_size: int,
        micro_batch_size: int,
        seed: int,
        shuffle: bool = True,
        total_step: int | None = None,
    ):
        from examples.v1.ncp_d48_gr_ngram.prepare_data import verify_manifest

        if self.context_length % 4 or self.obfd_buffer_tokens < self.context_length or self.workers != 0:
            raise ValueError("Require aligned context, at least one OBFD context, and workers=0")
        world, rank = dp_mesh.size(), dp_mesh.get_local_rank()
        if torch.distributed.get_world_size() != world or global_batch_size % world:
            raise ValueError("This recipe requires SP=TP=EP=1 and exact DP batch division")
        if micro_batch_size != global_batch_size // world:
            raise ValueError("Trainer local batch geometry differs")
        manifest = verify_manifest(self.manifest_path, tokenizer.name_or_path, self.index_root, require_ready=True)
        verify_pretrain_tokenizer(tokenizer, manifest, self.pad_token_id)
        return build_loader(
            manifest,
            tokenizer,
            rank=rank,
            world=world,
            packs_per_batch=micro_batch_size,
            index_root=self.index_root,
            context_length=self.context_length,
            buffer_tokens=self.obfd_buffer_tokens,
            buffer_documents=self.obfd_buffer_documents,
            seed=seed,
            workers=self.workers,
        )
