"""Frozen legacy H8K experiment: exact BPE, no inserted EOS, one shift.

This format is already rendered. Applying a chat template would change both
tokens and token-index supervision. Stored text EOS ranges may extend by one
token; this historical profile omits it. The default provider adds document EOS.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypedDict


class EncodedRecord(TypedDict):
    input_ids: list[int]
    labels: list[int]


def legacy_identity(plan: dict[str, Any], tokenizer: Any) -> dict[str, str]:
    """Bind experimental caches to the plan, actual tokenizer and local code.

    This is a new cache contract, not an identity upgrade for historical caches. Call on the CPU preparation node with
    the same frozen source as the reader.
    """
    token_path = Path(tokenizer.name_or_path) / "tokenizer.json"
    token_sha = hashlib.sha256(token_path.read_bytes()).hexdigest()
    if token_sha != plan["tokenizer_sha256"]:
        raise ValueError("legacy model tokenizer differs from frozen plan")
    root = Path(__file__).parent
    code = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }
    return dict(
        plan_sha256=hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        tokenizer_sha256=token_sha,
        tokenizer_backend_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        code_sha256=hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
    )


def legacy_identity_sha256(identity: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def record_key(row: dict[str, Any], replay: bool, *, identity: dict[str, str]) -> str:
    value = dict(row=row, replay=replay, identity=identity)
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def write_legacy_cache(
    root: str | Path, records: Iterable[tuple[dict[str, Any], bool]], *, plan: dict[str, Any], tokenizer: Any
) -> None:
    """Independent raw BPE pass for a frozen legacy experiment, without
    packing.

    The output directory must be new. A complete manifest is published last; partial caches and pre-v2 caches cannot be
    used by the reader.
    """
    import numpy as np

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    identity = legacy_identity(plan, tokenizer)
    files = {}
    for row, replay in records:
        key = record_key(row, replay, identity=identity)
        value = encode_record(row, tokenizer, replay=replay, tokenizer_sha256=identity["tokenizer_sha256"])
        path = root / key[:2] / (key + ".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray([value["input_ids"], value["labels"]], dtype=np.int32))
        files[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "manifest.json").write_text(
        json.dumps(dict(schema="legacy-h8k-token-cache-v2", identity=identity, files=files), indent=2) + "\n"
    )


def validate_legacy_cache(root: str | Path, identity: dict[str, str]) -> dict[str, str]:
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    if manifest.get("schema") != "legacy-h8k-token-cache-v2" or manifest.get("identity") != identity:
        raise ValueError("legacy cache plan/tokenizer/code identity differs; regenerate cache")
    return manifest["files"]


def encode_record(row: dict[str, Any], tokenizer: Any, *, replay: bool, tokenizer_sha256: str) -> EncodedRecord:
    text = row["content"]
    if not isinstance(text, str):
        raise ValueError("content must be a string")
    if row.get("text_sha256") != hashlib.sha256(text.encode()).hexdigest():
        raise ValueError("raw text identity mismatch")
    if replay and row.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("replay loss ranges belong to a different tokenizer")
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError("empty raw document; no silent filtering")
    targets = [-100] * len(ids)
    if replay:
        fmt = row["format"]
        if fmt not in ("text", "messages"):
            raise ValueError(f"unsupported replay format: {fmt}")
        expected = len(ids) + (fmt == "text")
        if row["token_len"] != expected:
            raise ValueError("replay BPE length differs from saved supervision coordinates")
        previous = 0
        for left, right in row["loss_ranges"]:
            if type(left) is not int or type(right) is not int or not 0 <= previous <= left < right <= expected:
                raise ValueError("invalid replay loss ranges")
            targets[left : min(right, len(ids))] = ids[left : min(right, len(ids))]
            previous = right
    else:
        targets = list(ids)
    # Preserve the last input token. There is no invented target after the
    # document, and no second shift in the collator.
    labels = targets[1:] + [-100]
    return dict(input_ids=ids, labels=labels)
