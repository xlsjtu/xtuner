# Copyright (c) OpenMMLab. All rights reserved.
import json
from unittest.mock import patch

import pytest
from tokenizers import Tokenizer, models, processors

from transformers import PreTrainedTokenizerFast
from xtuner.v1.datasets.config import DatasetConfig, build_datasets
from xtuner.v1.datasets.tokenizer_provenance import tokenizer_identity, validate_tokenizer_provenance


def make_tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1, "a": 2}, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="[EOS]",
        pad_token="[EOS]",
    )


def write_manifest(tmp_path, tokenizer):
    manifest = tmp_path / "provenance.json"
    manifest.write_text(json.dumps(tokenizer_identity(tokenizer)))
    return manifest


def test_relocated_tokenizer_and_read_only_manifest(tmp_path):
    tokenizer = make_tokenizer()
    manifest = write_manifest(tmp_path, tokenizer)
    original = manifest.read_bytes()
    tokenizer.save_pretrained(tmp_path / "relocated")
    relocated = PreTrainedTokenizerFast.from_pretrained(tmp_path / "relocated", local_files_only=True)
    validate_tokenizer_provenance(relocated, manifest)
    assert manifest.read_bytes() == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["provenance.json", "relocated"]


@pytest.mark.parametrize(
    "setting,value",
    [
        ("pad_token", "[UNK]"),
        ("eos_token", "[UNK]"),
        ("bos_token", "[EOS]"),
        ("padding_side", "left"),
        ("truncation_side", "left"),
        ("add_eos_token", True),
    ],
)
def test_special_token_and_processing_mismatch(tmp_path, setting, value):
    tokenizer = make_tokenizer()
    manifest = write_manifest(tmp_path, tokenizer)
    if setting in {"add_bos_token", "add_eos_token"}:
        value = not getattr(tokenizer, setting, False)
    setattr(tokenizer, setting, value)
    with pytest.raises(ValueError, match="differs|differ"):
        validate_tokenizer_provenance(tokenizer, manifest)


def test_changed_vocabulary(tmp_path):
    tokenizer = make_tokenizer()
    manifest = write_manifest(tmp_path, tokenizer)
    tokenizer.add_tokens(["new_token"])
    with pytest.raises(ValueError, match="backend differs"):
        validate_tokenizer_provenance(tokenizer, manifest)


@pytest.mark.parametrize("broken", [{}, {"version": 2}, {"version": 1, "backend_sha256": "abc", "settings": {}}])
def test_incomplete_or_missing_provenance(tmp_path, broken):
    tokenizer = make_tokenizer()
    with pytest.raises(FileNotFoundError):
        validate_tokenizer_provenance(tokenizer, tmp_path / "missing")
    manifest = tmp_path / "invalid.json"
    manifest.write_text(json.dumps(broken))
    with pytest.raises(ValueError):
        validate_tokenizer_provenance(tokenizer, manifest)


def test_opt_in_precedes_dataset_access(tmp_path):
    tokenizer = make_tokenizer()
    manifest = write_manifest(tmp_path, tokenizer)
    tokenizer.padding_side = "left"
    cfg = DatasetConfig(
        anno_path=tmp_path / "absent", class_name="MegatronIndexedDataset", tokenizer_provenance_path=manifest
    )
    with patch("xtuner.v1.datasets.config.resolve_megatron_prefixes") as resolve:
        with pytest.raises(ValueError, match="settings differ"):
            build_datasets([{"dataset": cfg, "tokenize_fn": None}], tokenizer, tokenizer_hash="unused")
        resolve.assert_not_called()
    cfg.tokenizer_provenance_path = None
    with patch("xtuner.v1.datasets.config.resolve_megatron_prefixes", return_value=[]) as resolve:
        assert build_datasets([{"dataset": cfg, "tokenize_fn": None}], tokenizer, tokenizer_hash="unused") == []
        resolve.assert_called_once()


def test_slow_tokenizer_rejected():
    with pytest.raises(ValueError, match="fast tokenizer"):
        tokenizer_identity(object())


def test_changed_bos_postprocessor(tmp_path):
    tokenizer = make_tokenizer()
    manifest = write_manifest(tmp_path, tokenizer)
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="[EOS] $A", special_tokens=[("[EOS]", 1)]
    )
    with pytest.raises(ValueError, match="backend differs"):
        validate_tokenizer_provenance(tokenizer, manifest)
