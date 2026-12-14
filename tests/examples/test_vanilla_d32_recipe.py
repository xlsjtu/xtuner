"""Compare the portable recipe with the independently archived target
config."""

import json
import runpy
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.v1.vanilla_d32.data import DATA_IDENTITY, TOKENIZER_SHA256, MaskedIndexedDataset, prepared_dataloader


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def environment(tmp_path, monkeypatch):
    ready = {"identity": DATA_IDENTITY, "total_steps": 16465, "splits": {"validation_450M": {"tokens": 450076344}}}
    (tmp_path / "ready.json").write_text(json.dumps(ready))
    for key, value in {
        "DATA_DIR": str(tmp_path),
        "WORK_DIR": str(tmp_path / "work"),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "provenance.json"),
        "WORLD_SIZE": "256",
        "WANDB_PROJECT": "recipe-test",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("TOTAL_STEP", "WARMUP_STEPS", "INTRA_LAYER_MICRO_BATCH"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def test_resolved_numerical_fields_match_saved_run(environment):
    archived = json.loads((ROOT / "tests/examples/fixtures/vanilla_d32_2ea38616857f5955.json").read_text())
    config = runpy.run_path(str(ROOT / "examples/v1/vanilla_d32/config.py"))
    trainer = config["trainer"]
    actual = trainer.model_dump(mode="json", serialize_as_any=True)

    def compare(saved, current):
        if isinstance(saved, dict):
            for key, expected in saved.items():
                compare(expected, current[key])
        else:
            assert current == saved

    for section in ("model_cfg", "optim_cfg", "fsdp_cfg", "loss_cfg"):
        compare(archived[section], actual[section])
    assert actual["model_cfg"]["linear_attention"]["conv_compile_boundary"] is False
    for key, expected in archived["trainer"].items():
        assert actual[key] == expected
    assert trainer.optim_cfg.momentum_type == "ema"
    assert trainer.optim_cfg.ns_coeff_type == "fp16_polar_express_5"
    assert trainer.optim_cfg.fp32_update_scaling is True
    assert trainer.optim_cfg.adamw_params_lr == trainer.optim_cfg.embed_lr == trainer.optim_cfg.lm_head_lr == 5e-4
    assert trainer.optim_cfg.lm_head_weight_decay == trainer.optim_cfg.embedding_weight_decay == 0.0
    assert trainer.lr_cfg.initial_step == 0
    assert trainer.evaluation_cfg.interval == 1000
    assert trainer.evaluation_cfg.expected_tokens == 450076344
    assert trainer.evaluation_cfg.dataloader_cfg.pad_token_id == 248044
    assert not trainer.evaluation_cfg.dataloader_cfg.shuffle
    assert not trainer.evaluation_cfg.dataloader_cfg.round_up
    assert config["run_contract"]["layer_groups_per_rank"] == 8


def write_shard(prefix, targets):
    # Three 4-target blocks; second is partial and third is global-batch padding.
    np.arange(13, dtype="<i4").tofile(prefix.with_suffix(".bin"))
    with prefix.with_suffix(".idx").open("wb") as out:
        out.write(b"MMIDIDX\x00\x00" + struct.pack("<Q", 1) + bytes([4]) + struct.pack("<QQ", 1, 2))
        out.write(np.asarray([13], dtype="<i4").tobytes())
        out.write(np.asarray([0], dtype="<i8").tobytes())
        out.write(np.asarray([0, 1], dtype="<i8").tobytes())
    prefix.with_suffix(".json").write_text(json.dumps({"tokens": targets}))


def test_shard_tail_and_batch_padding_never_become_targets(tmp_path):
    prefix = tmp_path / "shard"
    write_shard(prefix, 6)
    dataset = MaskedIndexedDataset(prefix, sequence_length=5)
    assert [dataset[i]["labels"] for i in range(3)] == [
        [-100, 1, 2, 3, 4],
        [-100, 5, 6, -100, -100],
        [-100] * 5,
    ]
    assert dataset[-1]["labels"] == [-100] * 5
    assert sum(sum(x != -100 for x in dataset[i]["labels"]) for i in range(3)) == 6
    with pytest.raises(IndexError):
        dataset[3]


@pytest.mark.parametrize("tokens", [-1, 13, True, 1.5])
def test_invalid_sidecar_fails(tmp_path, tokens):
    prefix = tmp_path / "shard"
    write_shard(prefix, tokens)
    with pytest.raises(ValueError):
        MaskedIndexedDataset(prefix, sequence_length=5)


def test_tokenizer_relocation_requires_existing_matching_backend(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"backend_sha256": TOKENIZER_SHA256}))
    config = prepared_dataloader(tmp_path / "prefixes.txt", manifest)
    tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: "different backend"))
    with pytest.raises(ValueError, match="differs"):
        config.build(tokenizer)
    manifest.write_text(json.dumps({"backend_sha256": "wrong identity"}))
    with pytest.raises(ValueError, match="existing"):
        config.build(tokenizer)
