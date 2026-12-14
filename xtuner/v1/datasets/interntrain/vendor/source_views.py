"""Plan virtual sources and cache projected row counts without copying
JSONL."""

import hashlib
import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class FileMass:
    file_id: str
    input_tokens: int


@dataclass(frozen=True)
class VirtualSource:
    name: str
    files: tuple[FileMass, ...]
    input_tokens: int
    total_tokens: int

    @property
    def relative_weight(self) -> float:
        return self.input_tokens / self.total_tokens


def virtual_sources(files, count: int, *, seed: int, prefix: str) -> tuple[VirtualSource, ...]:
    """Balance by token mass, then independently shuffle file order in each
    source."""
    files = tuple(files)
    if type(count) is not int or not 1 <= count <= len(files):
        raise ValueError("source count must be in [1, number of files]")
    if any(not f.file_id or type(f.input_tokens) is not int or f.input_tokens <= 0 for f in files):
        raise ValueError("each file must have an ID and positive integer token mass")
    if len({f.file_id for f in files}) != len(files):
        raise ValueError("file IDs must be unique")

    def order(f, purpose):
        return _digest(_json([seed, purpose, f.file_id])), f.file_id

    buckets: list[list[FileMass]] = [[] for _ in range(count)]
    heap = [(0, i) for i in range(count)]
    for f in sorted(files, key=lambda f: (-f.input_tokens, order(f, "assign"))):
        mass, i = heapq.heappop(heap)
        buckets[i].append(f)
        heapq.heappush(heap, (mass + f.input_tokens, i))
    masses = {i: mass for mass, i in heap}
    total = sum(masses.values())
    return tuple(
        VirtualSource(f"{prefix}_{i:04d}", tuple(sorted(bucket, key=lambda f: order(f, "read"))), masses[i], total)
        for i, bucket in enumerate(buckets)
    )


def project_offsets(offsets, labels) -> dict[str, tuple[int, ...]]:
    """Build disjoint, order-preserving record views from original byte
    offsets."""
    groups: dict[str, list[int]] = {}
    previous = -1
    for offset, label in zip(offsets, labels, strict=True):
        if type(offset) is not int or offset <= previous or not isinstance(label, str) or not label:
            raise ValueError("offsets must be strictly increasing and each row needs one label")
        groups.setdefault(label, []).append(offset)
        previous = offset
    return {label: tuple(rows) for label, rows in groups.items()}


def build_row_count_index(manifest_sha256: str, entries) -> bytes:
    """Create a count index from (view_id, file_id, projected offsets)
    tuples."""
    counts: dict[str, dict[str, int]] = {}
    for view_id, file_id, offsets in entries:
        if not view_id or not file_id:
            raise ValueError("view and file IDs must be nonempty")
        group = counts.setdefault(view_id, {})
        if file_id in group:
            raise ValueError(f"duplicate file in view: {view_id}/{file_id}")
        group[file_id] = len(offsets)
    return _json({"version": 1, "manifest_sha256": manifest_sha256, "counts": counts}) + b"\n"


class RowCountIndex:
    """An immutable per-recipe cache; load once and share among file
    readers."""

    def __init__(self, path: Path, *, index_sha256: str, manifest_sha256: str):
        raw = Path(path).read_bytes()
        if _digest(raw) != index_sha256:
            raise ValueError("row-count index checksum mismatch")
        data = json.loads(raw)
        if data.get("version") != 1 or data.get("manifest_sha256") != manifest_sha256:
            raise ValueError("row-count index does not match the selected view manifest")
        counts = data["counts"]
        for group in counts.values():
            if any(type(n) is not int or n < 0 for n in group.values()):
                raise ValueError("row-count entries must be nonnegative integers")
        self.counts = MappingProxyType({view: MappingProxyType(group) for view, group in counts.items()})

    def exhausted_cursor(self, view_id, file_id, *, line_shift, byte_offset, rank, world_size):
        """Return (EOF line shift, row count) only if a skip is proven safe."""
        if not 0 <= rank < world_size or line_shift < 0 or byte_offset < 0:
            raise ValueError("invalid rank or cursor")
        if byte_offset:
            return None
        row_count = self.counts.get(view_id, {}).get(file_id)
        if row_count is None:
            return None
        if row_count == 0:
            return line_shift, 0
        remaining = row_count - line_shift % row_count
        if (rank - line_shift) % world_size >= remaining:
            return line_shift + remaining, row_count
        return None
