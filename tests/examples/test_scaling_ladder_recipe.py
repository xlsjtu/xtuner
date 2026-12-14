"""Historical ladder centers and budget accounting remain independently
checkable."""

import hashlib
import json
import math
import runpy
from pathlib import Path

import pytest

from examples.v1.scaling_ladder.data import physical_batch_collator
from examples.v1.scaling_ladder.schedule import aligned_batch, cosine_warmup, ladder_plan, ours_centers


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "compute,expected_lr,batch",
    [
        (10**19, 0.0037795082984970383, 112),
        (3 * 10**19, 0.0033020154854482534, 120),
        (5 * 10**19, 0.0031010268526594814, 144),
        (10**20, 0.00284772197539783, 192),
    ],
)
def test_source_cosine_reduced20_centers(compute, expected_lr, batch):
    for model in ("d8", "d12", "d16", "d20", "d24"):
        row = ladder_plan(model, compute, "cosine", 8)
        assert row["lr"] == pytest.approx(expected_lr, rel=1e-15)
        assert row["global_batch_size"] == batch
        cost = row["tokens_per_step"] * row["flops_per_token"]
        assert (row["total_step"] - 1) * cost < compute <= row["actual_compute"] < compute + cost
        assert row["actual_tokens"] == row["total_step"] * batch * 8192
        assert row["gradient_accumulation"] * 8 * row["intra_layer_micro_batch"] == batch


@pytest.mark.parametrize("compute,batch24", [(10**19, 120), (3 * 10**19, 168), (5 * 10**19, 192), (10**20, 288)])
def test_source_wsd_performance_batches(compute, batch24):
    row = ladder_plan("d24", compute, "wsd", 8)
    assert row["global_batch_size"] == batch24
    assert row["warmup_steps"] == math.ceil(4096 / batch24)
    assert row["decay_steps"] == math.ceil(row["total_step"] / 10)
    assert row["lr"] == ours_centers(compute)[0]


def test_rounding_boundaries_and_invalid_divisibility():
    assert cosine_warmup(810) == 40  # round(40.5), ties-even
    assert cosine_warmup(830) == 42
    assert aligned_batch(40, 8) == 48  # local5 ties4/6 ->6
    with pytest.raises(ValueError, match="divisible"):
        ladder_plan("d8", 10**19, "cosine", 8, batch=113)


@pytest.mark.parametrize("schedule", ["wsd", "cosine"])
def test_config_keeps_source_optimizer_roles(tmp_path, monkeypatch, schedule):
    for key, value in {
        "WORK_DIR": str(tmp_path),
        "DATA_DIR": str(tmp_path),
        "WANDB_PROJECT": "recipe-test",
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "provenance"),
        "WORLD_SIZE": "8",
        "SCHEDULE": schedule,
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("LR", "GLOBAL_BATCH_SIZE", "INTRA_LAYER_MICRO_BATCH", "MODEL", "COMPUTE_BUDGET"):
        monkeypatch.delenv(key, raising=False)
    import examples.v1.scaling_ladder.data as data_module

    monkeypatch.setattr(data_module, "verify_data_contract", lambda root: {"eval_tokens": 100139008})
    trainer = runpy.run_path(str(ROOT / "examples/v1/scaling_ladder/config.py"))["trainer"]
    assert trainer.lr_cfg.initial_step == 1
    assert trainer.optim_cfg.momentum == 0.95 and trainer.optim_cfg.nesterov
    assert trainer.optim_cfg.lm_head_weight_decay == (0 if schedule == "cosine" else 0.1)
    assert trainer.optim_cfg.momentum_type == "ema"
    assert trainer.internal_metrics_cfg.groups == ("A", "B")
    assert trainer.internal_metrics_cfg.internal_metrics_interval == 100
    if schedule == "wsd":
        assert trainer.evaluation_cfg.interval is None
        assert trainer.evaluation_cfg.steps == tuple((k * trainer.total_step + 9) // 10 for k in range(1, 11))
        assert trainer.checkpoint_steps == (trainer.total_step - trainer.lr_cfg.wsd_decay_steps,)


def test_source_physical_batch_context_preserves_documents_and_counts():
    items = [
        {"input_ids": [n, n + 1, n + 2, n + 3, n + 4], "labels": [-100, n + 1, n + 2, n + 3, n + 4], "num_tokens": 5}
        for n in [0, 10, 20, 30]
    ]
    packed = physical_batch_collator(
        items, physical_micro_batch=2, pack_max_length=5, padding_token_idx=0, pack_to_max_length=False
    )
    assert len(packed) == 2
    assert [item["source_sample_count"] for item in packed] == [2, 2]
    assert packed[0]["seq_ctx"].cu_seq_lens_q.tolist() == [0, 4, 8]
    assert packed[0]["seq_ctx"].input_ids.tolist() == [[0, 1, 2, 3, 10, 11, 12, 13]]
    assert packed[0]["shifted_labels"].tolist() == [[1, 2, 3, 4, 11, 12, 13, 14]]


def test_d16_large_wsd_source_physical_batch():
    row = ladder_plan("d16", 10**20, "wsd", 32)
    assert row["intra_layer_micro_batch"] == 9
    assert row["gradient_accumulation"] == 1


def test_ncp_matches_source_native_7e19_configuration(tmp_path, monkeypatch):
    import examples.v1.scaling_ladder.data as data_module

    for key, value in {
        "DATA_DIR": str(tmp_path),
        "WORK_DIR": str(tmp_path / "work"),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "provenance"),
        "WANDB_PROJECT": "recipe-test",
        "MODEL": "ncp32_h1024",
        "COMPUTE_BUDGET": "7e19",
        "SCHEDULE": "cosine",
        "WORLD_SIZE": "16",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("LR", "GLOBAL_BATCH_SIZE", "INTRA_LAYER_MICRO_BATCH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(data_module, "verify_data_contract", lambda root: {"eval_tokens": 100139008})
    trainer = runpy.run_path(str(ROOT / "examples/v1/scaling_ladder/config.py"))["trainer"]
    saved = json.loads((ROOT / "tests/examples/fixtures/ncp32_cosine_7e19.json").read_text())
    actual = trainer.model_dump(mode="json", serialize_as_any=True)

    def compare(old, new):
        if isinstance(old, dict):
            for key, value in old.items():
                compare(value, new[key])
        elif isinstance(old, float):
            assert new == pytest.approx(old, rel=1e-14)
        else:
            assert old == new

    for section in ("model_cfg", "fsdp_cfg"):
        compare(saved[section], actual[section])
    compare(saved["trainer"], actual)
    assert trainer.optim_cfg.lr == pytest.approx(saved["optim_cfg"]["lr"], rel=1e-15)
    assert trainer.lr_cfg.warmup_steps == saved["lr_cfg"]["warmup_steps"]
    assert trainer.lr_cfg.initial_step == 1
    assert trainer.model_cfg.linear_attention.rms_norm_type == "default"
    assert trainer.model_cfg.model_type == "conceptlm_qwen35_moe"
    codebook = trainer.optim_cfg.param_overrides[r"^concept_quantizer\.codebook\.\d+$"]
    assert codebook.algorithm == "adamw"
    assert codebook.weight_decay == 0.1
    assert trainer.loss_cfg.logits_z_loss_alpha == 1e-5
    assert trainer.evaluation_cfg.interval == trainer.total_step
    assert trainer.dataloader_cfg.dataset_config_list[0]["dataset"].sequence_length == 8193
    assert trainer.evaluation_cfg.dataloader_cfg.dataset_config_list[0]["dataset"].sequence_length is None


def test_source_data_contract_checks_hash_and_prefix_identity(tmp_path, monkeypatch):
    import examples.v1.scaling_ladder.data as data_module

    hashes = {}
    for relative in data_module.DATA_HASHES:
        file = tmp_path / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"eval_tokens": 100139008}))
        hashes[relative] = hashlib.sha256(file.read_bytes()).hexdigest()
    prefixes = []
    for i in range(16):
        prefix = tmp_path / f"olmo_500b_qwen35_part{i:03d}_text_document"
        prefix.with_suffix(".bin").touch()
        prefix.with_suffix(".idx").touch()
        prefixes.append(str(prefix))
    manifest = tmp_path / "data_args_path.txt"
    manifest.write_text("\n".join(prefixes) + "\n")
    monkeypatch.setattr(data_module, "DATA_HASHES", hashes)
    assert data_module.verify_data_contract(tmp_path)["eval_tokens"] == 100139008
    manifest.write_text("\n".join(reversed(prefixes)) + "\n")
    with pytest.raises(ValueError, match="prefix order"):
        data_module.verify_data_contract(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        data_module.verify_data_contract(tmp_path)


def test_source_cosine_physical_batch_override():
    assert ladder_plan("d20", 10**20, "cosine", 32)["intra_layer_micro_batch"] == 3
