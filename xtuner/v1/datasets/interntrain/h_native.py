"""H-owned native InternTrain reader without the unavailable D bridge/NPU
stack."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Literal, cast

import torch
import torch.distributed as dist
from pydantic import ConfigDict, Field

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.datasets.config import BaseDataloaderConfig

from .provider_semantics import LEGACY, PROVIDER, build_provider_wrapper, validate_context, verify_native_semantics


def activate(root: str | Path) -> str:
    root = Path(root).resolve(strict=True)
    receipt = json.loads((root / "SOURCE.json").read_text())
    for name, expected in receipt["files"].items():
        if hashlib.sha256((root / "internlm" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"H native dependency changed: {name}")
    if {str(p.relative_to(root / "internlm")) for p in (root / "internlm").rglob("*.py")} != set(receipt["files"]):
        raise ValueError("unexpected Python files in H native dependency snapshot")
    loaded = sys.modules.get("internlm")
    if loaded is not None and not Path(loaded.__file__ or "").resolve().is_relative_to(root):
        raise ValueError("a different InternLM package is already loaded")
    sys.path.insert(0, str(root))
    return hashlib.sha256((root / "SOURCE.json").read_bytes()).hexdigest()


def convert_batch(batch: tuple[dict[str, Any], torch.Tensor]) -> list[dict[str, Any]]:
    inputs, labels = batch
    result = []
    for ids, target, boundaries, indexes, padding in zip(
        inputs["input_ids"], labels, inputs["cu_seqlens"], inputs["indexes"], inputs["padding_mask"], strict=True
    ):
        if padding.dtype != torch.bool or padding.ndim != 1 or padding.shape != ids.shape:
            raise ValueError("native padding mask must be boolean and match the token sequence")
        num_padding = int(padding.sum())
        valid_length = ids.numel() - num_padding
        if padding[:valid_length].any() or not padding[valid_length:].all():
            raise ValueError("native padding must form a contiguous suffix")
        if num_padding and (target[valid_length:] != -100).any():
            raise ValueError("native padding labels must be ignored")
        boundaries = boundaries.to(dtype=torch.int32)
        if num_padding and not (boundaries == valid_length).any():
            raise ValueError("native padding must have its own attention segment")
        lengths = boundaries[1:] - boundaries[:-1]
        # The native pad packer can append an empty padding segment.
        boundaries = torch.cat((boundaries[:1], boundaries[1:][lengths > 0]))
        lengths = boundaries[1:] - boundaries[:-1]
        positions = indexes.unsqueeze(0)
        ctx = SequenceContext(
            input_ids=ids.unsqueeze(0),
            cu_seq_lens_q=cast(torch.IntTensor, boundaries),
            cu_seq_lens_k=cast(torch.IntTensor, boundaries.clone()),
            max_length_q=int(lengths.max()),
            max_length_k=int(lengths.max()),
            position_ids=positions,
            num_padding=num_padding,
            device="cpu",
        )
        result.append(dict(seq_ctx=ctx, shifted_labels=target.unsqueeze(0), padding_tokens=num_padding))
    return result


def build_leaves(
    plan: dict[str, Any],
    tokenizer: Any,
    rank: int,
    world: int,
    *,
    fastpath: bool = True,
    trace_raw_dir: str | None = None,
    offline_dir: str | None = None,
    semantics: str = PROVIDER,
    context_length: int = 8192,
    packing: str = "native",
    obfd_buffer_tokens: int | None = None,
    obfd_buffer_documents: int = 256,
    text_replay_encoding: str = "full",
    lazy_text_chunk_chars: int = 32768,
) -> list[Any]:
    from internlm.data.streaming.aggregation_dataset import StreamingAggregationDataset
    from internlm.data.streaming.packed_dataset import StreamingPackedDatasetWithCut, StreamingPackedDatasetWithPad
    from internlm.data.streaming.tokenizer_wrappers.base_wrapper import StreamingTokenizationWrapper

    from .indexed_jsonl import IndexedStreamingJsonlDataset
    from .longctx_raw import encode_record, legacy_identity, record_key, validate_legacy_cache
    from .v4.v4_windowing import CURSOR_KEY, stream_windows
    from .vendor.source_views import RowCountIndex

    if semantics not in (PROVIDER, LEGACY):
        raise ValueError("unknown InternTrain semantics profile")
    if packing not in ("native", "native_pad", "obfd") or (packing != "native" and semantics != PROVIDER):
        raise ValueError("online OBFD requires the provider semantics profile")
    if text_replay_encoding not in ("full", "lazy") or (semantics != PROVIDER and text_replay_encoding != "full"):
        raise ValueError("lazy text replay requires provider semantics")
    validate_context(context_length)
    if semantics == LEGACY and context_length != 8192:
        raise ValueError("historical no-EOS evidence is limited to 8K")
    if semantics == PROVIDER and (trace_raw_dir or offline_dir):
        raise ValueError(
            "provider profile requires independent raw preprocessing; legacy numeric caches are incompatible"
        )

    cache_identity = legacy_identity(plan, tokenizer) if semantics == LEGACY else None
    cache_files = validate_legacy_cache(offline_dir, cache_identity) if offline_dir and cache_identity else {}

    count = RowCountIndex(
        Path(plan["count_index"]), index_sha256=plan["count_index_sha256"], manifest_sha256=plan["views_sha256"]
    )

    class Reader(IndexedStreamingJsonlDataset):
        def __init__(self, entry: dict[str, Any], view: str, ordinal: int) -> None:
            super().__init__(
                path=entry["path"],
                data_rank=rank,
                data_world_size=world,
                index_root=plan["index_root"],
                require_prebuilt=True,
            )
            self.view, self.file_id = view, entry["file_id"]
            self.name = f"{view}/{ordinal:06d}/{self.file_id}"

        def __iter__(self) -> Iterator[dict[str, Any]]:
            if fastpath:
                state = self.state_dict
                eof = count.exhausted_cursor(
                    self.view,
                    self.file_id,
                    line_shift=state["line_shift"],
                    byte_offset=state["bytes_offset"],
                    rank=self.data_rank,
                    world_size=self.data_world_size,
                )
                if eof is not None:
                    state["line_shift"], state["total_lines"] = eof
                    self.close()
                    return
            yield from super().__iter__()

    class Wrapper(StreamingTokenizationWrapper):
        def __init__(self, dataset: Any, replay: bool) -> None:
            super().__init__(
                dataset, SimpleNamespace(use_bos=False, use_eos=False), max_length_per_sample=8192, min_length=0
            )
            self.replay, self.pending = replay, None

        def __iter__(self) -> Iterator[dict[str, Any]]:
            pending, self.pending = self.pending, None

            def convert(row: dict[str, Any]) -> dict[str, Any]:
                assert cache_identity is not None
                key = record_key(row, self.replay, identity=cache_identity)
                if trace_raw_dir:
                    import os

                    folder = Path(trace_raw_dir) / key[:2]
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / (key + ".json")
                    if not path.exists():
                        tmp = path.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_text(
                            json.dumps(dict(row=row, replay=self.replay, identity=cache_identity), ensure_ascii=False)
                            + "\n"
                        )
                        tmp.replace(path)
                if offline_dir:
                    import numpy as np

                    path = Path(offline_dir) / key[:2] / (key + ".npy")
                    if key not in cache_files or hashlib.sha256(path.read_bytes()).hexdigest() != cache_files[key]:
                        raise ValueError("legacy cache record missing or changed")
                    array = np.load(path, allow_pickle=False, mmap_mode="r")
                    if array.dtype != np.dtype("int32") or array.ndim != 2 or array.shape[0] != 2:
                        raise ValueError("offline raw preprocessing array contract mismatch")
                    return dict(input_ids=array[0].tolist(), labels=array[1].tolist())
                return dict(
                    encode_record(row, tokenizer, replay=self.replay, tokenizer_sha256=plan["tokenizer_sha256"])
                )

            yield from stream_windows(self.dataset, convert, 8192, resume=pending)

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.pending = state[CURSOR_KEY]
            super().load_state_dict(state)

    leaves = []
    for source in sorted(plan["sources"], key=lambda s: s["name"]):
        aggregate = StreamingAggregationDataset(
            [Reader(entry, source["name"], i) for i, entry in enumerate(source["files"])], name=source["name"]
        )
        wrapped = (
            Wrapper(aggregate, source["replay"])
            if semantics == LEGACY
            else build_provider_wrapper(
                aggregate,
                tokenizer,
                replay=source["replay"],
                tokenizer_sha256=plan["tokenizer_sha256"],
                context_length=context_length,
                text_replay_encoding=text_replay_encoding,
                lazy_text_chunk_chars=lazy_text_chunk_chars,
            )
        )
        packer: Any = (
            StreamingPackedDatasetWithPad
            if semantics == LEGACY or packing == "native_pad"
            else StreamingPackedDatasetWithCut
        )
        extra: dict[str, Any] = {}
        if packing == "obfd":
            from .obfd_packer import StreamingPackedDatasetWithOBFD

            packer = StreamingPackedDatasetWithOBFD
            extra = dict(
                buffer_tokens=obfd_buffer_tokens or context_length * 8, buffer_documents=obfd_buffer_documents
            )
        leaves.append(
            packer(
                name=source["name"],
                dataset=wrapped,
                packed_length=context_length,
                padding_idx=248044 if semantics == LEGACY else 0,
                dataset_type_id=0,
                drop_last=semantics == PROVIDER and packing == "native",
                **extra,
            )
        )
    return leaves


class HNativeDataloaderConfig(BaseDataloaderConfig):
    preserve_pad_token_id: ClassVar[bool] = True
    model_config = ConfigDict(extra="forbid")
    source_root: str
    config_path: str
    semantics: Literal["provider_pr2_v4_replay_v1", "legacy_h8k_no_eos_v1"] = "provider_pr2_v4_replay_v1"
    # Explicit opt-in pin for historical experiments; never inferred from a cache.
    legacy_experiment_sha256: str | None = None
    context_length: int = Field(default=8192, ge=50)
    packing: Literal["native", "native_pad", "obfd"] = "native"
    obfd_buffer_tokens: int | None = Field(default=None, ge=1)
    obfd_buffer_documents: int = Field(default=256, ge=1)
    text_replay_encoding: Literal["full", "lazy"] = "full"
    lazy_text_chunk_chars: int = Field(default=32768, ge=1)
    sequence_parallel_size: int = Field(default=1, ge=1)
    workers: int = Field(default=0, ge=0)
    prefetch_factor: int = 8
    fastpath: bool = True
    trace_raw_dir: str | None = None
    offline_dir: str | None = None
    pad_token_id: int = 0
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
    ) -> Any:
        dependency = activate(self.source_root)
        from .prefetch import ConsumedPrefetchDataloader
        from .vendor.weighted_dataset import StreamingWeightedDataset

        if dist.get_world_size() != dp_mesh.size() * self.sequence_parallel_size or global_batch_size % dp_mesh.size():
            raise ValueError("InternTrain DP/SP topology or exact batch division differs")
        if micro_batch_size != global_batch_size // dp_mesh.size():
            raise ValueError("Trainer local microbatch count differs from native packs per update")
        if self.semantics == LEGACY and self.sequence_parallel_size != 1:
            raise ValueError("historical no-EOS evidence is DP-only")
        raw = Path(self.config_path).read_bytes()
        plan = json.loads(raw)
        sources = plan["sources"]
        names = [source["name"] for source in sources]
        if (
            not sources
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("sources must have nonempty unique names")
        if any(not math.isfinite(source["weight"]) or source["weight"] <= 0 for source in sources):
            raise ValueError("source weights must be finite and positive")
        provider_receipt = None
        tokenizer_identity = None
        if self.semantics == PROVIDER:
            provider_receipt = verify_native_semantics(self.source_root)
            token_path = Path(tokenizer.name_or_path) / "tokenizer.json"
            if hashlib.sha256(token_path.read_bytes()).hexdigest() != plan["tokenizer_sha256"]:
                raise ValueError("model tokenizer differs from frozen replay supervision")
            tokenizer_identity = dict(
                file_sha256=plan["tokenizer_sha256"],
                backend_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
            )
            if (
                plan.get("semantics") != PROVIDER
                or plan.get("eos_policy") != "provider_document_eos"
                or plan.get("context_length") != self.context_length
                or self.pad_token_id != 0
            ):
                raise ValueError("provider plan semantics/context/EOS/padding identity differs; regenerate data")
        else:
            from .longctx_raw import legacy_identity, legacy_identity_sha256

            tokenizer_identity = legacy_identity(plan, tokenizer)
            if self.legacy_experiment_sha256 != legacy_identity_sha256(tokenizer_identity):
                raise ValueError("legacy experiment requires an explicit frozen plan/tokenizer/code identity")
            if plan["eos_policy"] != "none_added" or self.pad_token_id != 248044:
                raise ValueError("historical H8K requires explicit no-added-EOS and padding 248044")
        rank, world = dp_mesh.get_local_rank(), dp_mesh.size()
        if self.trace_raw_dir and self.offline_dir:
            raise ValueError("raw trace selection and offline numeric reading are separate stages")
        leaves = build_leaves(
            plan,
            tokenizer,
            rank,
            world,
            fastpath=self.fastpath,
            trace_raw_dir=self.trace_raw_dir,
            offline_dir=self.offline_dir,
            semantics=self.semantics,
            context_length=self.context_length,
            packing=self.packing,
            obfd_buffer_tokens=self.obfd_buffer_tokens,
            obfd_buffer_documents=self.obfd_buffer_documents,
            text_replay_encoding=self.text_replay_encoding,
            lazy_text_chunk_chars=self.lazy_text_chunk_chars,
        )
        weights = [s["weight"] for s in sorted(plan["sources"], key=lambda s: s["name"])]
        original = StreamingWeightedDataset(leaves, dataset_weights=weights, seed=seed, dp_rank=rank)
        native = SimpleNamespace(
            _dataloader=SimpleNamespace(dataset=original),
            _dp_rank=rank,
            bs_per_iter=1,
            iters_per_step=global_batch_size // world,
            _convert=convert_batch,
            train_state=None,
        )
        identity = hashlib.sha256(
            json.dumps(
                dict(
                    plan_sha256=hashlib.sha256(raw).hexdigest(),
                    dependency=dependency,
                    world=world,
                    global_world=dist.get_world_size(),
                    sequence_parallel_size=self.sequence_parallel_size,
                    semantics=self.semantics,
                    context_length=self.context_length,
                    packing=self.packing,
                    text_replay_encoding=self.text_replay_encoding,
                    lazy_text_chunk_chars=self.lazy_text_chunk_chars,
                    obfd_buffer_tokens=self.obfd_buffer_tokens,
                    obfd_buffer_documents=self.obfd_buffer_documents,
                    obfd_code=(
                        {
                            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                            for name in ("obfd_packer.py", "vendor/obfd/kernel.cpp", "vendor/obfd/upstream.json")
                        }
                        if self.packing == "obfd"
                        else None
                    ),
                    provider_receipt=provider_receipt,
                    tokenizer_identity=tokenizer_identity,
                    seed=seed,
                    global_batch_size=global_batch_size,
                    workers=self.workers,
                    offline_dir=self.offline_dir,
                    prefetch_factor=self.prefetch_factor,
                    code={
                        name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                        for name in (
                            "h_native.py",
                            "provider_semantics.py",
                            "lazy_text_replay.py",
                            "q35_tokenizer.py",
                            "longctx_raw.py",
                            "indexed_jsonl.py",
                            "prefetch.py",
                            "vendor/source_views.py",
                            "vendor/weighted_dataset.py",
                            "vendor/streaming_iterator.py",
                            "v4/v4_windowing.py",
                            "v4/model_tokenizer.py",
                            "v4/v4_messages_wrapper.py",
                            "v4/v4_semantics/tokenization.py",
                            "v4/v4_semantics/dispatcher.py",
                            "v4/v4_semantics/__init__.py",
                            "v4/v4_semantics/segment_schema.py",
                            "v4/label_contract.py",
                            "v4/__init__.py",
                        )
                    },
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        return ConsumedPrefetchDataloader(
            native, workers=self.workers, prefetch_factor=self.prefetch_factor, identity=identity, seed=seed
        )
