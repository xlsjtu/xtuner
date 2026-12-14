"""Bounded online OBFD packing of native InternTrain tokenized chunks.

Only the bin assignment comes from Megatron OBFD. The native tokenizer owns EOS, labels and chunking; the native pack
renderer owns boundaries/padding.
"""

from __future__ import annotations

import copy
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from internlm.data.streaming.packed_dataset import StreamingPackedDataset


_KERNEL = Path(__file__).parent / "vendor" / "obfd" / "kernel.cpp"
SCHEMA = "interntrain-online-obfd-v2-tail-carry"


@lru_cache(maxsize=1)
def _native() -> Any:
    from torch.utils.cpp_extension import load

    code = hashlib.sha256(_KERNEL.read_bytes()).hexdigest()[:16]
    return load(name=f"interntrain_obfd_{code}", sources=[str(_KERNEL)], extra_cflags=["-O3"], with_cuda=False)


def pack_obfd(lengths: np.ndarray, capacity: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preserve upstream stable length buckets and LIFO capacity ties."""
    values = np.asarray(lengths)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError("OBFD lengths must be a 1D integer array")
    if not 0 < capacity <= np.iinfo(np.int32).max // 4:
        raise ValueError("OBFD capacity must fit int32 segment-tree indices")
    if np.any(values < 0) or np.any(values > capacity):
        raise ValueError("native chunks must fit the packed context before OBFD")
    return _native().pack(np.ascontiguousarray(values, dtype=np.int64), capacity)


def _window_hash(items: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for item in items:
        for field in ("input_ids", "labels"):
            values = np.asarray(item[field], dtype="<i8")
            digest.update(len(values).to_bytes(8, "little"))
            digest.update(values.tobytes())
    return digest.hexdigest()


class StreamingPackedDatasetWithOBFD(StreamingPackedDataset):
    """Pack bounded lookahead windows and carry their last incomplete bin.

    Resume stores either a window cursor or at most one packed context of carried tokens and labels. Rebuilding
    verifies both fresh input and carried data before yielding restored packs.
    """

    def __init__(self, *, buffer_tokens: int = 65536, buffer_documents: int = 256, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if buffer_tokens < self.packed_length or buffer_documents < 1:
            raise ValueError("OBFD buffer must hold at least one context and one chunk")
        if self.return_unpacked or self.for_valid or self.drop_last:
            raise ValueError("OBFD requires packed training output with drop_last=False")
        self.buffer_tokens = buffer_tokens
        self.buffer_documents = buffer_documents
        self._resume: dict[str, Any] | None = None
        self._cached_identity = self._build_identity()

    def _identity(self) -> dict[str, Any]:
        return dict(self._cached_identity)

    def _build_identity(self) -> dict[str, Any]:
        return dict(
            schema=SCHEMA,
            capacity=self.packed_length,
            buffer_tokens=self.buffer_tokens,
            buffer_documents=self.buffer_documents,
            code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            kernel_sha256=hashlib.sha256(_KERNEL.read_bytes()).hexdigest(),
        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state = state_dict.get("obfd")
        if not isinstance(state, dict) or state.get("identity") != self._identity():
            raise ValueError("incompatible InternTrain OBFD cursor/configuration")
        self._resume = copy.deepcopy(state)
        self.dataset.load_state_dict(state["window_start"])

    def _chunk_size(self, data: dict[str, Any]) -> int:
        try:
            size = len(data["input_ids"])
            label_size = len(data["labels"])
        except (KeyError, TypeError) as error:
            raise ValueError("OBFD requires text chunks with input_ids and labels") from error
        if size == 0 or size > self.packed_length or label_size != size or "images" in data:
            raise ValueError("OBFD requires nonempty text chunks with native aligned labels within context")
        return size

    def _restored_carry(self, resume: dict[str, Any], key: str) -> list[dict[str, Any]]:
        carry = resume.get(key)
        if not isinstance(carry, list) or any(not isinstance(data, dict) for data in carry):
            raise ValueError("invalid OBFD carried chunks")
        if sum(self._chunk_size(data) for data in carry) > self.packed_length:
            raise ValueError("OBFD carried chunks exceed one packed context")
        if resume.get(f"{key}_hash") != _window_hash(carry):
            raise ValueError("OBFD carried tokens/labels differ from saved data")
        return carry

    def yield_packs(self, iterator: Any, clear_buffer: bool = True) -> Any:
        resume, self._resume = self._resume, None
        previous_state = None
        chunk_offset = 0
        carry: list[dict[str, Any]] = []
        if resume is not None:
            skip = resume["skip_chunks"]
            if type(skip) is not int or skip < 0:
                raise ValueError("invalid OBFD emitted-chunk offset")
            carry = self._restored_carry(resume, "carry" if "pending" not in resume else "pending")
            for _ in range(skip):
                try:
                    skipped = next(iterator)
                except StopIteration as error:
                    raise ValueError("OBFD resume ended before its window") from error
                if skipped["tokenization_states"] != resume["window_start"]:
                    raise ValueError("OBFD resume skipped across a tokenizer cursor")
            previous_state = resume["window_start"]
            chunk_offset = skip

        while True:
            fresh: list[dict[str, Any]] = []
            token_count = 0
            window_start = None
            skip_chunks = 0
            exhausted = False
            while len(fresh) < self.buffer_documents and token_count < self.buffer_tokens:
                try:
                    item = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                state = item["tokenization_states"]
                if state != previous_state:
                    previous_state, chunk_offset = copy.deepcopy(state), 0
                data = item["data"]
                size = self._chunk_size(data)
                if not fresh:
                    window_start, skip_chunks = copy.deepcopy(state), chunk_offset
                fresh.append(data)
                token_count += size
                chunk_offset += 1
            items = carry + fresh
            if not items:
                if resume is not None and "pending" not in resume:
                    raise ValueError("OBFD resume window is missing")
                return
            if not fresh:
                window_start, skip_chunks = previous_state, chunk_offset
            boundaries, indices, remaining = pack_obfd(
                np.asarray([len(data["input_ids"]) for data in items], dtype=np.int64), self.packed_length
            )
            fingerprint = _window_hash(fresh)
            carry_fingerprint = _window_hash(carry)
            retain_last = not exhausted and remaining[-1] > 0
            emit_count = len(remaining) - int(retain_last)
            next_carry = (
                [items[int(document)] for document in indices[boundaries[-2] : boundaries[-1]]] if retain_last else []
            )
            first_bin = 0
            if resume is not None and "pending" not in resume:
                first_bin = resume["next_bin"]
                if (
                    resume["window_hash"] != fingerprint
                    or resume["skip_chunks"] != skip_chunks
                    or type(first_bin) is not int
                    or not 0 <= first_bin < emit_count
                ):
                    raise ValueError("OBFD restored window/order differs from saved data")
            resume = None
            for index in range(first_bin, emit_count):
                pack: list[tuple[Any, int, int]] = []
                positions: list[int] = []
                for document in indices[boundaries[index] : boundaries[index + 1]]:
                    data = items[int(document)]
                    size = len(data["input_ids"])
                    pack.append((data, 0, size))
                    positions.extend(range(size))
                padding = int(remaining[index])
                if padding:
                    pack.append(("padding", 0, padding))
                    positions.extend([0] * padding)
                cursor: dict[str, Any] = dict(identity=self._identity())
                if index + 1 < emit_count:
                    cursor.update(
                        window_start=window_start,
                        skip_chunks=skip_chunks,
                        next_bin=index + 1,
                        window_hash=fingerprint,
                        carry=carry,
                        carry_hash=carry_fingerprint,
                    )
                else:
                    cursor.update(
                        window_start=previous_state,
                        skip_chunks=chunk_offset,
                        pending=next_carry,
                        pending_hash=_window_hash(next_carry),
                    )
                yield dict(
                    data=dict(pack=pack, indexes=positions),
                    packed_states=dict(seq_offset=0, tokenization_states=cursor["window_start"], obfd=cursor),
                )
            carry = next_carry
