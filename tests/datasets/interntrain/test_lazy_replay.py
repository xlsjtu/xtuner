"""Model-owned tokenizer parity, laziness and compact consumed-cursor
recovery."""

import copy
import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from xtuner.v1.datasets.interntrain.h_native import HNativeDataloaderConfig, activate


if not os.environ.get("H_IT_NATIVE"):
    pytest.skip("requires pinned native/tokenizer assets", allow_module_level=True)
activate(os.environ["H_IT_NATIVE"])
from xtuner.v1.datasets.interntrain.lazy_text_replay import (  # noqa: E402
    TOKENIZER_SHA256,
    encoding_pieces,
    text_windows,
)
from xtuner.v1.datasets.interntrain.provider_semantics import encode_provider_replay  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    from provider_checkpoint_helpers import load_tokenizer

    return load_tokenizer()


def record(tokenizer, text, partial=False):
    size = len(tokenizer.encode(text, add_special_tokens=False)) + 1
    intervals = [[0, size]] if not partial else [[1, max(2, size // 3)], [max(2, size // 2), size]]
    return dict(
        content=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        format="text",
        tokenizer_sha256=TOKENIZER_SHA256,
        token_len=size,
        loss_ranges=intervals,
    )


@pytest.mark.parametrize("partial", [False, True])
def test_actual_unicode_complete_tokens_and_masked_labels(tokenizer, partial):
    rng = random.Random(77)
    symbols = ["word", " ", "\n", "\r", "\t", "中", "e\u0301", "\u0301", "😀", "'s", "<|im_end|>", "123", "\u00a0"]
    fixtures = ["a" * 10000, "e\u0301\nAlpha 中文\nABC foo\r\n123 " * 10, " hello world " * 100]
    fixtures += ["".join(rng.choice(symbols) for _ in range(100)) for _ in range(100)]
    for text in fixtures:
        row = record(tokenizer, text, partial)
        expected = encode_provider_replay(row, tokenizer, tokenizer_sha256=TOKENIZER_SHA256)
        parts = list(text_windows(row, tokenizer, tokenizer_sha256=TOKENIZER_SHA256, limit=73, target_chars=31))
        assert [x for data, _ in parts for x in data["input_ids"]] == expected["input_ids"]
        assert [x for data, _ in parts for x in data["labels"]] == expected["labels"]


def test_every_window_resume_and_repeated_save(tokenizer):
    row = record(tokenizer, "first\nsecond 中文 third " * 100, partial=True)
    options = dict(tokenizer_sha256=TOKENIZER_SHA256, limit=64, target_chars=79)
    expected = list(text_windows(row, tokenizer, **options))
    for index, (_, cursor) in enumerate(expected):
        actual = list(text_windows(row, tokenizer, resume=cursor, **options))
        assert actual == expected[index:]
        if len(actual) > 1:
            assert list(text_windows(row, tokenizer, resume=actual[1][1], **options)) == expected[index + 1 :]
    cursor = copy.deepcopy(expected[1][1])
    cursor["window_hash"] = "wrong"
    with pytest.raises(ValueError, match="window differs"):
        next(text_windows(row, tokenizer, resume=cursor, **options))
    cursor = copy.deepcopy(expected[1][1])
    cursor["target_chars"] += 1
    with pytest.raises(ValueError, match="incompatible"):
        next(text_windows(row, tokenizer, resume=cursor, **options))


def test_first_window_does_not_encode_document_tail(tokenizer, monkeypatch):
    row = record(tokenizer, "Paragraph with words 中文.\n" * 100000)
    calls = []
    original = tokenizer.encode

    def measured(text, **kwargs):
        calls.append(len(text))
        return original(text, **kwargs)

    monkeypatch.setattr(tokenizer, "encode", measured)
    data, _ = next(text_windows(row, tokenizer, tokenizer_sha256=TOKENIZER_SHA256, limit=8192))
    assert len(data["input_ids"]) == 8192
    assert sum(calls) < len(row["content"]) // 10


def test_invalid_bounds_and_declared_count_rejected(tokenizer):
    row = record(tokenizer, "normal words " * 30)
    row["loss_ranges"] = [[0, row["token_len"] + 1]]
    with pytest.raises(ValueError, match="loss ranges"):
        next(text_windows(row, tokenizer, tokenizer_sha256=TOKENIZER_SHA256, limit=50))
    row = record(tokenizer, "normal words " * 30)
    row["token_len"] += 1
    with pytest.raises(ValueError, match="BPE length"):
        list(text_windows(row, tokenizer, tokenizer_sha256=TOKENIZER_SHA256, limit=50))
    with pytest.raises(ValueError, match="matching text supervision"):
        next(text_windows(row, tokenizer, tokenizer_sha256="wrong", limit=50))


def test_runtime_tokenizer_mutation_rejected(tokenizer):
    from tokenizers import normalizers

    row = record(tokenizer, "normal words " * 300)
    iterator = text_windows(row, tokenizer, tokenizer_sha256=TOKENIZER_SHA256, limit=50, target_chars=64)
    next(iterator)
    backend = tokenizer.backend_tokenizer
    original = backend.normalizer
    try:
        backend.normalizer = normalizers.NFKC()
        with pytest.raises(ValueError, match="mutated"):
            list(iterator)
    finally:
        backend.normalizer = original


def test_encoding_separator_preserves_text_and_falls_back():
    text = "a" * 20 + "   word" + "x" * 20 + " next"
    parts = [text[a:b] for a, b in encoding_pieces(text, 20)]
    assert parts[0] == "a" * 20 + "  " and parts[1].startswith(" word")
    assert "".join(parts) == text
    assert list(encoding_pieces("x" * 100000, 20)) == [(0, 100000)]


@pytest.mark.parametrize("packing", ["native_pad", "obfd"])
@pytest.mark.parametrize("workers", [0, 2])
def test_lazy_provider_consumed_checkpoint(tokenizer, tmp_path, packing, workers):
    from provider_checkpoint_helpers import exercise_resume, make_plan

    plan = make_plan(tmp_path / "data", tokenizer)
    from xtuner.v1.datasets.interntrain.indexed_jsonl import get_record_offsets

    metadata = json.loads(plan.read_text())
    for source in metadata["sources"]:
        source["replay"] = True
        for entry in source["files"]:
            path = Path(entry["path"])
            rows = [
                record(tokenizer, json.loads(line)["content"], partial=True) for line in path.read_text().splitlines()
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            get_record_offsets(path, metadata["index_root"])
    plan.write_text(json.dumps(metadata))
    mesh = SimpleNamespace(size=lambda: 1, get_local_rank=lambda: 0)
    dist.init_process_group("gloo", init_method="file://" + str(tmp_path / "gloo"), rank=0, world_size=1)
    try:

        def factory():
            return HNativeDataloaderConfig(
                source_root=os.environ["H_IT_NATIVE"],
                config_path=str(plan),
                context_length=64,
                packing=packing,
                text_replay_encoding="lazy",
                lazy_text_chunk_chars=80,
                obfd_buffer_tokens=256,
                obfd_buffer_documents=9,
                workers=workers,
                prefetch_factor=3,
            ).build(tokenizer, mesh, global_batch_size=1, micro_batch_size=1, seed=42, total_step=30)

        exercise_resume(tmp_path / "checkpoint", factory)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("limit", [1, 2, 7, 64])
def test_small_windows_and_one_document_eos(tokenizer, limit):
    row = record(tokenizer, "中文 alpha\nsecond word " * 4)
    expected = encode_provider_replay(row, tokenizer, tokenizer_sha256=TOKENIZER_SHA256)
    parts = list(text_windows(row, tokenizer, tokenizer_sha256=TOKENIZER_SHA256, limit=limit, target_chars=11))
    assert [x for data, _ in parts for x in data["input_ids"]] == expected["input_ids"]
    assert [x for data, _ in parts for x in data["labels"]] == expected["labels"]


@pytest.mark.parametrize("encoding", ["full", "lazy"])
@pytest.mark.parametrize("record_format", ["text", "messages"])
def test_cursor_collision_rejected_before_encoding_or_yield(monkeypatch, encoding, record_format):
    from xtuner.v1.datasets.interntrain import lazy_text_replay, provider_semantics
    from xtuner.v1.datasets.interntrain.v4.v4_windowing import CURSOR_KEY

    calls = []

    def forbidden(*args, **kwargs):
        calls.append("encoded")
        raise AssertionError("collision must be rejected before encoding")

    monkeypatch.setattr(provider_semantics, "encode_provider_replay", forbidden)
    monkeypatch.setattr(lazy_text_replay, "text_windows", forbidden)

    class CollisionRows:
        name = "collision"

        def __iter__(self):
            yield dict(data={"format": record_format}, **{CURSOR_KEY: {"upstream": 7}})

    wrapper = provider_semantics.build_provider_wrapper(
        CollisionRows(),
        None,
        replay=True,
        tokenizer_sha256="not-used",
        context_length=64,
        text_replay_encoding=encoding,
    )
    produced = []
    with pytest.raises(ValueError, match="window_state_name_collision"):
        for window in wrapper:
            produced.append(window)
    assert produced == []
    assert calls == []
