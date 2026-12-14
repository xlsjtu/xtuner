"""Atomic checkpoint IO shared by the production streaming and offline
loaders."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic(path: Path, write: Callable) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"checkpoint output already exists: {path}")
    temporary = path.with_name(path.name + f".partial-{os.getpid()}")
    try:
        with temporary.open("xb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_json(path: Path, value: dict) -> None:
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n").encode()
    _atomic(path, lambda stream: stream.write(payload))


def _metadata(path: Path) -> dict:
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": _sha(path)}


def _checked_file(root: Path, metadata: dict) -> Path:
    name = metadata.get("file")
    if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
        raise ValueError("unsafe checkpoint member name")
    path = root / name
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != metadata.get("bytes")
        or _sha(path) != metadata.get("sha256")
    ):
        raise ValueError(f"checkpoint member missing or checksum mismatch: {name}")
    return path


def _device(group):
    import torch
    import torch.distributed as dist

    backend = str(dist.get_backend(group)).lower()
    if "hccl" in backend:
        return torch.device("npu", torch.npu.current_device())
    if "nccl" in backend:
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")
