"""Pinned architecture and native training policy for the 48-layer recipes."""

import json
import runpy
from pathlib import Path

import pytest

from examples.v1.qwen35_48l.model_configs import SOURCE_COMMIT, VARIANTS, model_config
from examples.v1.scaling_ladder.longcat_schedule import base_parameter_count


ROOT = Path(__file__).resolve().parents[2]
SOURCE = json.loads((ROOT / "tests/examples/fixtures/qwen35_48l_sources.json").read_text())


def compare_source(expected, actual):
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare_source(value, actual[key])
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-14)
    else:
        assert actual == expected


@pytest.mark.parametrize("variant", VARIANTS)
def test_architecture_matches_pinned_source(variant):
    model = model_config(variant)
    assert SOURCE["source_commit"] == SOURCE_COMMIT
    compare_source(SOURCE["variants"][variant], model.model_dump(mode="json", serialize_as_any=True))
    assert model.layers_type == ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 12
    assert model.sonicmoe_cfg.routing_mode == "general"
    assert model.float8_cfg is None and model.mtp_config is None
    assert model.num_hidden_layers == 48 and model.n_routed_experts == 256


def test_geometry_counts_and_partial_meta_capacity():
    assert base_parameter_count(model_config("vanilla")) == 41_389_308_672
    meta = model_config("meta")
    assert meta.meta_local_experts == 192 and meta.meta_pool_size == 384
    assert 24 * meta.meta_local_experts + meta.meta_num_pools * meta.meta_pool_size == 24 * 256
    assert meta.meta_topk * 2 == meta.num_experts_per_tok
    with pytest.raises(ValueError, match="plain untied"):
        base_parameter_count(model_config("kda"))


@pytest.mark.parametrize("variant", ["ncp", "meta"])
def test_longcat_48_layer_capacity_and_source_composition(variant):
    model = model_config(variant, longcat=True)
    cfg = model.longcat_ngram
    rows, width = cfg.table_shape(model.vocab_size, model.hidden_size)
    tables = sum(rows) * width
    projections = len(rows) * width * model.hidden_size
    assert len(rows) == 12 and width == 170
    assert tables == 39_512_702_880 and projections == 4_177_920
    assert tables + projections + 42_145_740_416 == 81_662_621_216
    assert cfg.table_lr_multiplier == 5 and cfg.table_grad_clip_mode == "separate"
    assert model.concept_predictor_layers == 24 and model.gr_config.num_branches == 4


def test_rejects_unaudited_variant_combinations():
    with pytest.raises(ValueError, match="VARIANT"):
        model_config("unknown")
    with pytest.raises(ValueError, match="ncp or meta"):
        model_config("vanilla", longcat=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_training_recipe_sets_optimizer_and_preserves_physical_batch(tmp_path, monkeypatch, variant):
    import examples.v1.scaling_ladder.data as data_module

    for key, value in {
        "WORK_DIR": str(tmp_path),
        "DATA_DIR": str(tmp_path),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "provenance"),
        "WANDB_PROJECT": "recipe-test",
        "VARIANT": variant,
        "LONGCAT": "0",
        "WORLD_SIZE": "32",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("TOTAL_STEP", "WARMUP_STEPS", "GLOBAL_BATCH_SIZE", "PHYSICAL_MICRO_BATCH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(data_module, "verify_data_contract", lambda root: {"eval_tokens": 100139008})
    values = runpy.run_path(str(ROOT / "examples/v1/qwen35_48l/config.py"))
    trainer, contract = values["trainer"], values["run_contract"]
    assert trainer.global_batch_size == 128 and trainer.total_step == 100
    assert trainer.intra_layer_micro_batch == 1
    assert trainer.dataloader_cfg.physical_micro_batch == 4
    assert contract["gradient_accumulation"] == 1 and contract["input_tokens_per_step"] == 1_048_576
    assert trainer.optim_cfg.momentum_type == "classical"
    assert trainer.optim_cfg.ns_coeff_type == "bf16_quintic_5"
    assert trainer.optim_cfg.fp32_update_scaling is False
    assert trainer.optim_cfg.momentum == 0.95 and trainer.optim_cfg.nesterov
    assert trainer.optim_cfg.lm_head_weight_decay == 0.1
    assert trainer.optim_cfg.embedding_weight_decay == 0 and trainer.optim_cfg.one_d_weight_decay == 0
    assert trainer.lr_cfg.warmup_steps == 20 and trainer.lr_cfg.decay_steps == 100
    assert trainer.fsdp_cfg.recompute_ratio == 1 and trainer.fsdp_cfg.reshard_after_forward
    assert not trainer.fsdp_cfg.gradient_accumulation_no_sync
    assert trainer.checkpoint_interval == 100 and trainer.evaluation_cfg.interval == 100
    assert trainer.internal_metrics_cfg.groups == ("A", "B")
    assert trainer.dataloader_cfg.dataset_config_list[0]["dataset"].sequence_length == 8193
    assert trainer.evaluation_cfg.dataloader_cfg.dataset_config_list[0]["dataset"].sequence_length is None


def test_source_count_change_is_the_predictor_attention_pattern():
    # 2f818c3a replaced 18 predictor MHA layers with KDA; V7.md retained
    # its old all-full predictor count. Independent projection arithmetic
    # explains the exact difference observed by the meta-model count test.
    hidden, width, heads = 2048, 128, 32
    projection = heads * width
    kda = (
        5 * hidden * projection
        + 3 * projection * 4
        + heads
        + hidden * width
        + width * projection
        + projection
        + hidden * heads
        + width
    )
    mha = hidden * (3 * 16 + 2 * 2) * 256 + 2 * 256
    assert kda == 42_848_416 and mha == 27_263_488
    assert 41_865_211_712 + 18 * (kda - mha) == 42_145_740_416
