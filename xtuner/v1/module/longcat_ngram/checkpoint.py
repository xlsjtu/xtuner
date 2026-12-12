"""Portable row chunks: export/load without reconstructing the table on GPU."""

import json
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import torch
from torch.distributed.tensor import DTensor

from .embedding import LongCatNgramEmbedding
from .table import NgramTable, row_range


def iter_table_chunks(
    table: NgramTable,
    key: str,
    max_bytes: int = 128 * 1024**2,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield bounded CPU BF16 chunks addressed by global row interval.

    Args:
        table (NgramTable): Complete or owner-sharded FP32 training table.
        key (str): Canonical HF weight key before its row-interval suffix.
        max_bytes (int): Maximum output chunk size, apart from a single row.

    Yields:
        tuple: Unique checkpoint key and CPU tensor; no table collective is used.
    """
    weight = table.weight.to_local() if isinstance(table.weight, DTensor) else table.weight
    start = (
        0
        if table.owner_mesh is None
        else row_range(table.rows, table.owner_mesh.size(), table.owner_mesh.get_local_rank())[0]
    )
    chunk_rows = max(1, max_bytes // (2 * table.width))
    for offset in range(0, weight.shape[0], chunk_rows):
        end = min(offset + chunk_rows, weight.shape[0])
        yield (
            f"{key}.rows_{start + offset}_{start + end}",
            weight[offset:end].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        )


def table_chunk_keys(keys: Mapping[str, Any] | set[str], key: str) -> list[tuple[int, int, str]]:
    """Parse and order the row intervals for one table."""
    pattern = re.compile(re.escape(key) + r"\.rows_(\d+)_(\d+)$")
    return sorted((int(match[1]), int(match[2]), name) for name in keys if (match := pattern.fullmatch(name)))


def load_table_chunks(
    table: NgramTable,
    key: str,
    keys: Mapping[str, Any] | set[str],
    load: Callable[[str], torch.Tensor],
) -> None:
    """Load overlapping rows directly into the current owner or complete CPU
    table.

    Args:
        table (NgramTable): Materialized destination with its final dtype/ownership.
        key (str): Canonical table weight key.
        keys (Mapping | set): Keys present in the source checkpoint index.
        load (Callable): Reads one bounded source tensor by key.
    """
    chunks = table_chunk_keys(keys, key)
    previous = 0
    for start, end, _ in chunks:
        if start != previous or end <= start:
            raise ValueError("LongCat checkpoint rows have gaps or overlaps.")
        previous = end
    if previous != table.rows:
        raise ValueError("LongCat checkpoint does not cover the full table.")
    weight = table.weight.to_local() if isinstance(table.weight, DTensor) else table.weight
    begin = (
        0
        if table.owner_mesh is None
        else row_range(table.rows, table.owner_mesh.size(), table.owner_mesh.get_local_rank())[0]
    )
    finish = begin + weight.shape[0]
    with torch.no_grad():
        for start, end, name in chunks:
            left, right = max(begin, start), min(finish, end)
            if left < right:
                value = load(name)
                if tuple(value.shape) != (end - start, table.width):
                    raise ValueError(f"LongCat checkpoint chunk shape mismatch: {name}")
                weight[left - begin : right - begin].copy_(value[left - start : right - start])


def write_ngram_metadata(module: LongCatNgramEmbedding, directory: str | Path, prefix: str) -> None:
    """Write the architecture and explicit loader contract next to HF
    weights."""
    directory = Path(directory)
    metadata = {
        "version": 1,
        "format": "longcat-row-chunks-v1",
        "prefix": prefix,
        "architecture": module.architecture(),
        "config": module.config.model_dump(),
    }
    (directory / "longcat_ngram.json").write_text(json.dumps(metadata, indent=2) + "\n")
    config_path = directory / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        text_config = config.get("text_config", config)
        text_config["longcat_ngram"] = module.config.model_dump()
        config_path.write_text(json.dumps(config, indent=2) + "\n")
