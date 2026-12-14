"""PR #2 plain-pretrain components and the preserved V4 replay contract.

The external D-side q35_data module is unavailable. The local Q35 adapter uses the model's actual fast tokenizer; its
equivalence is tested, not asserted from an unavailable source hash. Replay is a separate V4 extension, not a PR #2
claim.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any


PROVIDER = "provider_pr2_v4_replay_v1"
LEGACY = "legacy_h8k_no_eos_v1"
EOS_ID = 248044
NATIVE_SHA256 = {
    "data/streaming/tokenizer_wrappers/pretrain_wrapper.py": "45eb642d286ddca6a4da8e562605436a7ba1b07826f6d7d8e4abbf4c984436a7",
    "data/streaming/tokenizer_wrappers/base_wrapper.py": "3131fece73299b6f5cfefa95b336342092cef5f17d4c47f5abc740fbbd746099",
    # H includes two reviewed repeated-save cursor corrections, no packing change.
    "data/streaming/packed_dataset.py": "4954d23475a09c8aeefb6b02cd34289d2e3d0ed10ce9f4462bafc59f95496b23",
}


def verify_native_semantics(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    for name, expected in NATIVE_SHA256.items():
        if hashlib.sha256((root / "internlm" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unreviewed provider component: {name}")
    return dict(
        profile=PROVIDER,
        native_components=NATIVE_SHA256,
        external_q35_data_source_verified=False,
        tokenizer="model fast tokenizer through preserved Hero Q35 adapter",
        replay="preserved V4 canonical messages plus text EOS and saved loss ranges; not stock PR2 pretrain",
    )


def validate_context(context_length: int) -> None:
    if type(context_length) is not int or context_length < 50:
        raise ValueError("provider context must be an integer >= native min_length 50")


def validate_raw(row: dict[str, Any]) -> None:
    text = row.get("content")
    if not isinstance(text, str) or row.get("text_sha256") != hashlib.sha256(text.encode()).hexdigest():
        raise ValueError("raw text identity mismatch")


@lru_cache(maxsize=1)
def _canonical_messages_converter(tokenizer: Any) -> Any:
    from .v4.model_tokenizer import ModelTokenizer
    from .v4.v4_messages_wrapper import V4MessagesTokenizationWrapper

    model = ModelTokenizer.from_hf(tokenizer, use_eos=True)
    return V4MessagesTokenizationWrapper(
        SimpleNamespace(name="canonical-replay"),
        model,
        max_length_per_sample=262144,
        long_sequence_policy="window",
    )


def encode_provider_replay(row: dict[str, Any], tokenizer: Any, *, tokenizer_sha256: str) -> dict[str, Any]:
    """Rebuild V4 supervision coordinates, including text's stored document
    EOS.

    Canonical messages are re-rendered by the preserved V4 converter, including its quality gate, and checked against
    the frozen producer's text and ranges. Never apply another chat template or chunked-text tokenization to replay.
    """
    validate_raw(row)
    if row.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("replay loss ranges belong to a different tokenizer")
    fmt = row.get("format")
    if fmt not in ("text", "messages"):
        raise ValueError(f"unsupported replay format: {fmt}")
    if fmt == "messages":
        if not isinstance(row.get("record"), dict):
            raise ValueError("messages replay requires the original canonical record and quality checks")
        encoded = _canonical_messages_converter(tokenizer).convert(
            dict(record=row["record"]),
            include_rendered_text=True,
        )
        if (
            encoded["rendered_text"] != row["content"]
            or encoded["loss_ranges"] != row["loss_ranges"]
            or len(encoded["input_ids"]) != row["token_len"]
        ):
            raise ValueError("canonical V4 rendering or supervision differs from saved replay")
        return dict(input_ids=encoded["input_ids"], labels=encoded["labels"])
    ids = list(tokenizer.encode(row["content"], add_special_tokens=False))
    if fmt == "text":
        if tokenizer.convert_tokens_to_ids("<|endoftext|>") != EOS_ID:
            raise ValueError("unexpected Q35 document EOS")
        ids.append(EOS_ID)
    if not ids or row.get("token_len") != len(ids):
        raise ValueError("replay BPE length differs from saved supervision coordinates")
    targets = [-100] * len(ids)
    previous = 0
    for left, right in row["loss_ranges"]:
        if type(left) is not int or type(right) is not int or not 0 <= previous <= left < right <= len(ids):
            raise ValueError("invalid replay loss ranges")
        targets[left:right] = ids[left:right]
        previous = right
    labels = targets[1:] + [-100]
    if not any(label != -100 for label in labels):
        raise ValueError("replay record has no effective supervision")
    return dict(input_ids=ids, labels=labels)


def native_pretrain_wrapper(dataset: Any, tokenizer: Any, context_length: int) -> Any:
    from internlm.data.streaming.tokenizer_wrappers.pretrain_wrapper import StreamingPretrainTokenizationWrapper

    from .q35_tokenizer import Q35Tokenizer

    validate_context(context_length)
    return StreamingPretrainTokenizationWrapper(
        dataset=dataset,
        tokenizer=Q35Tokenizer.from_hf(tokenizer, use_bos=False, use_eos=True),
        max_length_per_sample=context_length,
        min_length=50,
        tokenizer_chunk_num=max(8, (context_length + 1023) // 1024),
        tokenizer_chunk=4096,
        overlap_length=512,
        always_bos=False,
    )


def provider_record_windows(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    replay: bool,
    tokenizer_sha256: str,
    context_length: int,
) -> Iterator[dict[str, Any]]:
    """Independent raw preprocessing API; never captures an online loader
    batch."""
    validate_context(context_length)
    if replay:
        from .v4.v4_windowing import windows

        encoded = encode_provider_replay(row, tokenizer, tokenizer_sha256=tokenizer_sha256)
        for data, _ in windows(encoded, context_length):
            yield data
    else:
        validate_raw(row)
        wrapper = native_pretrain_wrapper(SimpleNamespace(name="independent-pretrain"), tokenizer, context_length)
        for ids, labels in wrapper.shard(row["content"]):
            if len(ids) >= wrapper.min_length:
                yield dict(input_ids=ids, labels=labels)


def build_provider_wrapper(
    dataset: Any,
    tokenizer: Any,
    *,
    replay: bool,
    tokenizer_sha256: str,
    context_length: int,
    text_replay_encoding: str = "full",
    lazy_text_chunk_chars: int = 32768,
) -> Any:
    from internlm.data.streaming.tokenizer_wrappers.base_wrapper import StreamingTokenizationWrapper

    from .v4.v4_windowing import CURSOR_KEY, stream_windows

    validate_context(context_length)

    class ValidatedRows:
        def __init__(self, base: Any) -> None:
            self.base, self.name = base, base.name

        def __iter__(self) -> Iterator[dict[str, Any]]:
            for item in self.base:
                validate_raw(item["data"])
                yield item

        @property
        def datasets(self) -> Any:
            return self.base.datasets

        @property
        def state_dict(self) -> Any:
            return self.base.state_dict

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.base.load_state_dict(state)

    if not replay:
        return native_pretrain_wrapper(ValidatedRows(dataset), tokenizer, context_length)

    class ReplayWrapper(StreamingTokenizationWrapper):
        def __init__(self) -> None:
            # Rendered message records already contain their protocol endings.
            super().__init__(
                dataset,
                SimpleNamespace(use_bos=False, use_eos=False),
                max_length_per_sample=context_length,
                min_length=0,
            )
            self.pending: Any = None

        def __iter__(self) -> Iterator[dict[str, Any]]:
            pending, self.pending = self.pending, None
            if text_replay_encoding == "full":
                yield from stream_windows(
                    self.dataset,
                    lambda row: encode_provider_replay(row, tokenizer, tokenizer_sha256=tokenizer_sha256),
                    context_length,
                    resume=pending,
                )
                return
            from copy import deepcopy

            from .lazy_text_replay import text_windows
            from .v4.v4_windowing import windows

            for item in self.dataset:
                row = item["data"]
                anchor = {key: value for key, value in item.items() if key != "data"}
                if CURSOR_KEY in anchor:
                    raise ValueError("window_state_name_collision")
                if row.get("format") == "text":
                    parts = text_windows(
                        row,
                        tokenizer,
                        tokenizer_sha256=tokenizer_sha256,
                        limit=context_length,
                        target_chars=lazy_text_chunk_chars,
                        resume=pending,
                    )
                else:
                    encoded = encode_provider_replay(row, tokenizer, tokenizer_sha256=tokenizer_sha256)
                    parts = windows(encoded, context_length, resume=pending)
                for data, cursor in parts:
                    yield dict(data=data, tokenization_states={**deepcopy(anchor), CURSOR_KEY: cursor})
                pending = None
            if pending is not None:
                raise ValueError("window_resume_record_missing")

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.pending = state[CURSOR_KEY]
            super().load_state_dict(state)

    return ReplayWrapper()
