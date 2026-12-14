"""Offset-indexed transport for InternLM's existing JSONL cursor semantics.

This opt-in reader leaves parsing, rank selection, epochs and cursor updates in StreamingJsonlDataset. Unassigned
records move the byte cursor without copying their bodies; the original loop receives an ignored newline placeholder.
"""

import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from internlm.data.streaming.jsonl_dataset import StreamingJsonlDataset


SCHEMA_VERSION = 1
IMPLEMENTATION_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_index(path, identity, array_path, meta_path):
    offsets = [0]
    digest = hashlib.sha256()
    position = 0
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            start = 0
            while True:
                newline = chunk.find(b"\n", start)
                if newline < 0:
                    break
                offsets.append(position + newline + 1)
                start = newline + 1
            position += len(chunk)
    observed = _identity(path)
    if position != identity["size"] or observed != identity:
        raise RuntimeError(
            f"JSONL source changed while building its index: {path}; "
            f"expected={identity}, observed={observed}, bytes_read={position}"
        )
    if offsets[-1] != position:
        offsets.append(position)
    array = np.asarray(offsets, dtype=np.uint64)
    array_temp = None
    meta_temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=array_path.parent, delete=False) as stream:
            array_temp = Path(stream.name)
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "source": identity,
            "source_sha256": digest.hexdigest(),
            "index_sha256": _sha_file(array_temp),
            "rows": len(array) - 1,
        }
        with tempfile.NamedTemporaryFile(mode="w", dir=meta_path.parent, delete=False) as stream:
            meta_temp = Path(stream.name)
            json.dump(metadata, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(array_temp, array_path)
        os.replace(meta_temp, meta_path)
    finally:
        for temp in (array_temp, meta_temp):
            if temp is not None and temp.exists():
                temp.unlink()
    return array


def _load_index(array_path, meta_path, identity):
    if not array_path.is_file() or not meta_path.is_file():
        return None
    try:
        metadata = json.loads(meta_path.read_text())
        if metadata["schema_version"] != SCHEMA_VERSION or metadata["source"] != identity:
            return None
        if _sha_file(array_path) != metadata["index_sha256"]:
            return None
        array = np.load(array_path, allow_pickle=False)
        if array.dtype != np.dtype("uint64") or array.ndim != 1 or len(array) < 1:
            return None
        if array[0] != 0 or array[-1] != identity["size"]:
            return None
        if len(array) - 1 != metadata["rows"] or np.any(array[1:] <= array[:-1]):
            return None
        array.flags.writeable = False
        return array
    except (OSError, ValueError, KeyError, TypeError):
        return None


def get_record_offsets(path: str | Path, index_root: str | Path, require_prebuilt: bool = False) -> np.ndarray:
    """Load an immutable source's byte offsets, optionally forbidding rebuilds.

    Args:
        path: Immutable JSONL source file.
        index_root: Persistent cache with two hex prefix directories.
        require_prebuilt: Fail instead of scanning source bodies on cache errors.

    Returns:
        Read-only uint64 offsets including the zero and EOF boundaries.
    """
    identity = _identity(path)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    # Bound shared-directory metadata contention at pretraining scale.
    root = Path(index_root) / key[:2]
    array_path = root / (key + ".npy")
    meta_path = root / (key + ".json")
    # Immutable, verified caches need no exclusive lock. This avoids serializing
    # 1024 ranks when they open the same source; atomic publication plus checksum
    # validation rejects a mismatched pair during a concurrent offline rebuild.
    array = _load_index(array_path, meta_path, identity)
    if array is not None:
        if _identity(path) != identity:
            raise RuntimeError(f"JSONL source changed while loading its index: {path}")
        return array
    if require_prebuilt:
        raise RuntimeError(f"Required prebuilt JSONL index is absent or invalid: {path}")
    root.mkdir(parents=True, exist_ok=True)
    # A per-file GPFS lock prevents 1024 readers from rebuilding the same file.
    # Process exit releases the lock; incomplete temporary files are never read.
    with open(root / (key + ".lock"), "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        array = _load_index(array_path, meta_path, identity)
        if array is None:
            array = _build_index(identity["path"], identity, array_path, meta_path)
        if _identity(path) != identity:
            raise RuntimeError(f"JSONL source changed while loading its index: {path}")
    array.flags.writeable = False
    return array


class _IndexedMmap:
    def __init__(self, inner, dataset, offsets):
        self.inner = inner
        self.dataset = dataset
        self.offsets = offsets
        self.row = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def seek(self, offset, whence=0):
        result = self.inner.seek(offset, whence)
        position = self.inner.tell()
        row = int(np.searchsorted(self.offsets, np.uint64(position), side="left"))
        if row >= len(self.offsets) or int(self.offsets[row]) != position:
            raise ValueError(f"JSONL byte cursor is not a record boundary: {position}")
        self.row = row
        return result

    def readline(self):
        if self.row + 1 >= len(self.offsets):
            return b""
        state = self.dataset.state_dict
        selected = state["line_shift"] % self.dataset.data_world_size == self.dataset.data_rank
        end = int(self.offsets[self.row + 1])
        if selected:
            line = self.inner.readline()
            if self.inner.tell() != end:
                raise RuntimeError(f"JSONL index no longer matches source: {self.dataset.path}")
        else:
            self.inner.seek(end)
            line = b"\n"
        self.row += 1
        return line


class IndexedStreamingJsonlDataset(StreamingJsonlDataset):
    """Original rank/record/cursor contract, with seek-only unassigned
    records."""

    def __init__(self, path, index_root, implementation_sha=None, require_prebuilt=False, **kwargs):
        if implementation_sha and IMPLEMENTATION_SHA != implementation_sha:
            raise RuntimeError("Indexed JSONL reader differs from the frozen recipe implementation")
        super().__init__(path=path, **kwargs)
        self.index_root = index_root
        self.require_prebuilt = require_prebuilt
        self._record_offsets = None
        self._record_identity = None

    def _get_mmap(self):
        inner = super()._get_mmap()
        identity = _identity(self.path)
        opened = os.fstat(self.handles[0].fileno())
        current = os.stat(self.path)
        if (opened.st_ino, opened.st_size, opened.st_mtime_ns) != (
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        ):
            raise RuntimeError(f"JSONL source was replaced while opening: {self.path}")
        if self._record_identity is not None and self._record_identity != identity:
            raise RuntimeError(f"Active JSONL source changed: {self.path}")
        if self._record_offsets is None:
            self._record_offsets = get_record_offsets(
                self.path, self.index_root, require_prebuilt=self.require_prebuilt
            )
            self._record_identity = identity
        return _IndexedMmap(inner, self, self._record_offsets)

    def close(self):
        # The admitted D native base predates the reference's explicit close().
        handles = self.handles
        self.handles = None
        if handles:
            handles[-1].close()
            handles[0].close()

    def __iter__(self):
        try:
            yield from super().__iter__()
        finally:
            self.close()
