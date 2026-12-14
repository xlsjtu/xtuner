"""Indexed transport must preserve native records, cursors and rank
assignment."""

import copy
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from helpers import NATIVE_ROOT


def native_modules(monkeypatch):
    native = Path(os.environ["H_IT_NATIVE"]) if os.environ.get("H_IT_NATIVE") else NATIVE_ROOT / "interntrain"
    if not (native / "internlm/data/streaming/tokenizer_wrappers/base_wrapper.py").is_file():
        pytest.skip("native indexed-reader comparison requires the frozen H or D source snapshot")
    for name in (
        "internlm",
        "internlm.utils",
        "internlm.data",
        "internlm.data.streaming",
        "internlm.data.streaming.tokenizer_wrappers",
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(native.joinpath(*name.split(".")))]
        monkeypatch.setitem(sys.modules, name, module)
    from internlm.data.streaming.tokenizer_wrappers.base_wrapper import StreamingTokenizationWrapper

    monkeypatch.setattr(
        sys.modules["internlm.data.streaming.tokenizer_wrappers"],
        "StreamingTokenizationWrapper",
        StreamingTokenizationWrapper,
        raising=False,
    )


def test_indexed_cursor_epochs_and_sparse_ownership(tmp_path, monkeypatch):
    native_modules(monkeypatch)
    from internlm.data.streaming.jsonl_dataset import StreamingJsonlDataset

    from xtuner.v1.datasets.interntrain.indexed_jsonl import IndexedStreamingJsonlDataset, get_record_offsets

    cache = tmp_path / "cache"
    for endline in (True, False):
        path = tmp_path / f"utf8-{endline}.jsonl"
        path.write_text(
            "\r\n".join(json.dumps(dict(id=i, content="中文\n下一行"), ensure_ascii=False) for i in range(17))
            + ("\r\n" if endline else "")
        )
        offsets = get_record_offsets(path, cache)
        assert len(offsets) == 18
        for rank in range(20):
            old = StreamingJsonlDataset(str(path), data_rank=rank, data_world_size=20)
            indexed = IndexedStreamingJsonlDataset(
                str(path), index_root=cache, require_prebuilt=True, data_rank=rank, data_world_size=20
            )
            for _ in range(3):
                assert list(old) == list(indexed)
                assert old.state_dict == indexed.state_dict
        with patch(
            "xtuner.v1.datasets.interntrain.indexed_jsonl._build_index", side_effect=AssertionError("online scan")
        ):
            assert get_record_offsets(path, cache, require_prebuilt=True).tolist() == offsets.tolist()
    reader = IndexedStreamingJsonlDataset(str(path), index_root=cache, require_prebuilt=True)
    live = iter(reader)
    next(live)
    state = copy.deepcopy(reader.state_dict)
    expected = list(live)
    restored = IndexedStreamingJsonlDataset(str(path), index_root=cache, require_prebuilt=True)
    restored.load_state_dict(state)
    assert list(restored)[1:] == expected


def test_missing_corrupt_or_changed_index_rejected(tmp_path, monkeypatch):
    import pytest

    native_modules(monkeypatch)
    from xtuner.v1.datasets.interntrain.indexed_jsonl import get_record_offsets

    path = tmp_path / "data.jsonl"
    path.write_text('{"id":1}\n')
    cache = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="absent or invalid"):
        get_record_offsets(path, cache, require_prebuilt=True)
    get_record_offsets(path, cache)
    next(cache.rglob("*.npy")).write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="absent or invalid"):
        get_record_offsets(path, cache, require_prebuilt=True)
    get_record_offsets(path, cache)
    path.write_text('{"id":1}\n{"id":2}\n')
    with pytest.raises(RuntimeError, match="absent or invalid"):
        get_record_offsets(path, cache, require_prebuilt=True)
