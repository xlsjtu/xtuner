# Copyright (c) OpenMMLab. All rights reserved.
"""Read-only identity checks for externally prepared token streams.

Producers record this identity alongside their indexed data. Consumers supply that manifest explicitly; directory names
and obsolete tokenizer paths are not identities. This verifies the tokenizer contract, not the dataset bytes.
"""

import hashlib
import json
from pathlib import Path


_TOKENIZER_SETTINGS = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "unk_token_id",
    "add_bos_token",
    "add_eos_token",
    "padding_side",
    "truncation_side",
)


def tokenizer_identity(tokenizer) -> dict:
    """Describe the reconstructed fast backend and tokenization settings.

    Save the returned JSON at preprocessing time. Backend serialization follows Hugging Face Tokenizers; use the same
    compatible runtime when comparing it. Slow tokenizers have no supported backend identity and fail explicitly.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("Tokenizer provenance requires a fast tokenizer backend")
    return {
        "version": 1,
        "backend_sha256": hashlib.sha256(backend.to_str().encode("utf-8")).hexdigest(),
        "settings": {key: getattr(tokenizer, key, None) for key in _TOKENIZER_SETTINGS},
    }


def validate_tokenizer_provenance(tokenizer, manifest_path: str | Path) -> None:
    """Require the supplied tokenizer to match a producer's existing manifest.

    No data, metadata or tokenizer file is written or repaired. Missing or incomplete provenance fails instead of
    selecting a campaign fallback.
    """
    expected = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(expected, dict) or set(expected) != {"version", "backend_sha256", "settings"}:
        raise ValueError("Tokenizer provenance requires version, backend_sha256 and settings")
    if expected["version"] != 1 or not isinstance(expected["settings"], dict):
        raise ValueError("Unsupported tokenizer provenance format")
    if set(expected["settings"]) != set(_TOKENIZER_SETTINGS):
        raise ValueError("Tokenizer provenance settings are incomplete")
    actual = tokenizer_identity(tokenizer)
    if expected["backend_sha256"] != actual["backend_sha256"]:
        raise ValueError("Tokenizer backend differs from prepared-token provenance")
    if expected["settings"] != actual["settings"]:
        changed = [key for key in _TOKENIZER_SETTINGS if expected["settings"][key] != actual["settings"][key]]
        raise ValueError(f"Tokenizer settings differ from prepared-token provenance: {changed}")
