"""Lazy, full-BPE-equivalent text replay for the admitted Q35 tokenizer.

Safe-separator approach follows interntrain-data-kit PR6 (f0586e71), revalidated for the model-owned tokenizer here.
Messages continue through their original renderer. Full declared token-count validation occurs at document EOF; raw
identity, tokenizer, supervision bounds and the current resumed window are checked before yielding.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from array import array
from collections import deque
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator


TOKENIZER_SHA256 = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
POLICY = "lazy_text_replay_safe_separator_v1"
_SAFE = re.compile(r"\n(?=[^\W_])| (?=[^\W_])")
_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _window_digest(ids: list[int], labels: list[int]) -> str:
    # A window's final label may predict the following window, so it is not a full-record label contract.
    digest = hashlib.sha256()
    for values in (ids, labels):
        packed = array("q", values)
        if sys.byteorder != "little":
            packed.byteswap()
        digest.update(packed.tobytes())
    return digest.hexdigest()


def _runtime_guard(backend: Any) -> tuple:
    def state(component: Any) -> Any:
        return None if component is None else component.__getstate__()

    model = backend.model
    return (
        state(backend.normalizer),
        state(backend.pre_tokenizer),
        state(backend.post_processor),
        state(backend.decoder),
        repr(backend.padding),
        repr(backend.truncation),
        backend.get_vocab_size(with_added_tokens=False),
        tuple(sorted((i, token.__getstate__()) for i, token in backend.get_added_tokens_decoder().items())),
        type(model).__name__,
        tuple(
            getattr(model, key, None)
            for key in (
                "dropout",
                "unk_token",
                "continuing_subword_prefix",
                "end_of_word_suffix",
                "fuse_unk",
                "byte_fallback",
                "ignore_merges",
            )
        ),
    )


@lru_cache(maxsize=1)
def _admit(tokenizer: Any, tokenizer_sha256: str) -> tuple[Any, tuple]:
    from tokenizers import Tokenizer

    asset = Path(tokenizer.name_or_path) / "tokenizer.json"
    if tokenizer_sha256 != TOKENIZER_SHA256 or hashlib.sha256(asset.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("lazy replay requires the explicitly admitted tokenizer JSON")
    backend = tokenizer.backend_tokenizer
    reference = Tokenizer.from_file(str(asset))
    if not tokenizer.is_fast or backend.to_str() != reference.to_str():
        raise ValueError("lazy replay tokenizer backend differs from its frozen asset")
    core = json.loads(reference.to_str())
    expected_pre = {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": _REGEX}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        ],
    }
    if core["normalizer"] != {"type": "NFC"} or core["pre_tokenizer"] != expected_pre:
        raise ValueError("unreviewed lazy replay normalization or pretokenizer")
    if backend.padding is not None or backend.truncation is not None or backend.token_to_id("<|endoftext|>") != 248044:
        raise ValueError("lazy replay tokenizer padding/truncation/EOS differs")
    if any(
        _SAFE.search(token["content"]) or token.get("lstrip") or token.get("rstrip") for token in core["added_tokens"]
    ):
        raise ValueError("unreviewed lazy replay added-token boundary policy")
    return backend, _runtime_guard(backend)


def encoding_pieces(text: str, target_chars: int, start: int = 0) -> Iterator[tuple[int, int]]:
    """Safe character intervals; unseparated text deliberately falls back to
    one piece."""
    if type(target_chars) is not int or target_chars < 1 or not 0 <= start <= len(text):
        raise ValueError("invalid lazy replay character window")
    left = start
    for match in _SAFE.finditer(text, start):
        boundary = match.end() if text[match.start()] == "\n" else match.start()
        if boundary - left >= target_chars:
            yield left, boundary
            left = boundary
    if left < len(text):
        yield left, len(text)


def text_windows(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    tokenizer_sha256: str,
    limit: int,
    target_chars: int = 32768,
    resume: Any = None,
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    from .provider_semantics import validate_raw

    validate_raw(row)
    if row.get("format") != "text" or row.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("lazy replay requires matching text supervision")
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid lazy replay token window")
    backend, guard = _admit(tokenizer, tokenizer_sha256)
    total, ranges = row.get("token_len"), row.get("loss_ranges")
    if type(total) is not int or total < 1 or not isinstance(ranges, list):
        raise ValueError("invalid lazy replay length/ranges")
    previous = 0
    for interval in ranges:
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError("invalid lazy replay loss ranges")
        left, right = interval
        if type(left) is not int or type(right) is not int or not 0 <= previous <= left < right <= total:
            raise ValueError("invalid lazy replay loss ranges")
        previous = right
    if not any(right > max(left, 1) for left, right in ranges):
        raise ValueError("replay record has no effective supervision")
    identity = hashlib.sha256(
        json.dumps(
            dict(text=row["text_sha256"], tokenizer=tokenizer_sha256, tokens=total, ranges=ranges), sort_keys=True
        ).encode()
    ).hexdigest()
    common = dict(policy=POLICY, context_length=limit, target_chars=target_chars, record_identity=identity)
    position = char_start = skip = 0
    if resume is not None:
        keys = set(common) | {"token_offset", "char_offset", "piece_token_offset", "window_hash"}
        if (
            not isinstance(resume, dict)
            or set(resume) != keys
            or any(type(resume[k]) is not type(v) or resume[k] != v for k, v in common.items())
        ):
            raise ValueError("incompatible lazy replay cursor/configuration")
        position, char_start, skip = (resume[k] for k in ("token_offset", "char_offset", "piece_token_offset"))
        if (
            any(type(v) is not int for v in (position, char_start, skip))
            or not 0 <= position < total
            or position % limit
            or skip < 0
        ):
            raise ValueError("invalid lazy replay token cursor")
    text = row["content"]
    if not 0 <= char_start <= len(text):
        raise ValueError("invalid lazy replay character cursor")
    if 0 < char_start < len(text):
        valid = text[char_start] == " " and _SAFE.match(text, char_start) is not None
        valid = valid or (text[char_start - 1] == "\n" and _SAFE.match(text, char_start - 1) is not None)
        if not valid:
            raise ValueError("lazy replay cursor is not a safe encoding boundary")

    def pieces() -> Iterator[tuple[int, list[int]]]:
        for left, right in encoding_pieces(text, target_chars, char_start):
            if backend is not tokenizer.backend_tokenizer or _runtime_guard(backend) != guard:
                raise ValueError("lazy replay tokenizer mutated after admission")
            yield left, list(tokenizer.encode(text[left:right], add_special_tokens=False))
        yield len(text), [248044]

    iterator = iter(pieces())
    queue: deque = deque()
    available = 0
    ended = False
    first = True
    while True:
        while available <= limit and not ended:
            try:
                anchor, ids = next(iterator)
            except StopIteration:
                ended = True
                break
            local_skip = skip if first else 0
            first = False
            if local_skip > len(ids):
                raise ValueError("invalid lazy replay piece offset")
            if len(ids) > local_skip:
                queue.append([anchor, ids, local_skip])
                available += len(ids) - local_skip
            if position + available > total:
                raise ValueError("replay BPE length differs from saved supervision coordinates")
        if ended and position + available != total:
            raise ValueError("replay BPE length differs from saved supervision coordinates")
        if not available:
            return
        count = min(limit, available)
        lookahead: list[int] = []
        for _anchor, ids, offset in queue:
            needed = count + 1 - len(lookahead)
            lookahead.extend(ids[offset : offset + needed])
            if len(lookahead) >= count + 1:
                break
        labels = [-100] * count
        for left, right in ranges:
            lo, hi = max(left, position + 1), min(right, position + count + 1, total)
            if lo < hi:
                begin, end = lo - position - 1, hi - position - 1
                labels[begin:end] = lookahead[begin + 1 : end + 1]
        data = dict(input_ids=lookahead[:count], labels=labels)
        cursor = dict(
            common,
            token_offset=position,
            char_offset=queue[0][0],
            piece_token_offset=queue[0][2],
            window_hash=_window_digest(data["input_ids"], labels),
        )
        if resume is not None:
            if cursor != resume:
                raise ValueError("lazy replay restored window differs from saved input")
            resume = None
        yield data, deepcopy(cursor)
        remaining = count
        while remaining:
            size = min(remaining, len(queue[0][1]) - queue[0][2])
            queue[0][2] += size
            available -= size
            remaining -= size
            if queue[0][2] == len(queue[0][1]):
                queue.popleft()
        position += count
