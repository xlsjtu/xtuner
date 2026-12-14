"""The LongCat1x source table budget and twelve frozen rows remain exact."""

import runpy
from pathlib import Path

import pytest

from examples.v1.scaling_ladder.longcat_schedule import SOURCE_COMMIT, longcat_ladder_plan
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "model,base,tables,total,flops",
    [
        ("d8", 474069344, 474068952, 948396344, 304128000),
        ("d12", 1121956440, 1121955840, 2244502104, 886394880),
        ("d16", 2262422400, 2262422220, 4525889100, 1934991360),
        ("d20", 4059475160, 4059474792, 8120578112, 3584655360),
        ("d24", 6681841248, 6681841152, 13366041696, 5998510080),
    ],
)
def test_source_native_parameter_and_flops_counts(model, base, tables, total, flops):
    row = longcat_ladder_plan(model, 10**19, 8)
    assert row["base_parameters"] == row["table_parameter_budget"] == base
    assert row["table_parameters"] == tables
    assert row["total_parameters"] == total and row["flops_per_token"] == flops
    hidden = {"d8": 512, "d12": 768, "d16": 1024, "d20": 1280, "d24": 1536}[model]
    cfg = LongCatNgramConfig(table_parameter_budget=base)
    rows, width = cfg.table_shape(248320, hidden)
    assert sum(rows) * width == tables
    assert tables <= base and base - tables < cfg.table_count * width


@pytest.mark.parametrize(
    "model,compute,dp,batch,micro,total,warmup,decay",
    [
        ("d12", 10**19, 8, 112, 14, 12297, 615, 11682),
        ("d16", 3 * 10**19, 8, 168, 7, 11266, 563, 10703),
        ("d16", 5 * 10**19, 16, 224, 7, 14082, 704, 13378),
        ("d20", 10**20, 32, 192, 3, 17737, 887, 16850),
        ("d8", 10**19, 8, 112, 14, 35838, 1792, 34046),
        ("d16", 10**19, 8, 112, 7, 5633, 282, 5351),
        ("d12", 3 * 10**19, 8, 168, 21, 24593, 1230, 23363),
        ("d20", 3 * 10**19, 8, 168, 3, 6081, 304, 5777),
        ("d12", 5 * 10**19, 16, 224, 14, 30741, 1537, 29204),
        ("d20", 5 * 10**19, 16, 224, 7, 7602, 380, 7222),
        ("d16", 10**20, 32, 192, 6, 32858, 1643, 31215),
        ("d24", 10**20, 32, 192, 3, 10600, 530, 10070),
    ],
)
def test_source_twelve_selected_runs(model, compute, dp, batch, micro, total, warmup, decay):
    row = longcat_ladder_plan(model, compute, dp)
    assert row["global_batch_size"] == batch
    assert row["intra_layer_micro_batch"] == micro
    assert row["total_step"] == total and row["warmup_steps"] == warmup and row["decay_steps"] == decay
    assert row["gradient_accumulation"] * dp * micro == batch
    cost = row["tokens_per_step"] * row["flops_per_token"]
    assert (total - 1) * cost < compute <= total * cost


@pytest.mark.parametrize("model", ["ncp32_h1024", "d32", "invalid"])
def test_rejects_models_outside_the_source_ladder(model):
    with pytest.raises(ValueError, match="vanilla d8 through d24"):
        longcat_ladder_plan(model, 10**19, 8)


def test_native_config_sets_table_policy_and_source_retention(tmp_path, monkeypatch):
    import examples.v1.scaling_ladder.data as data_module

    for key, value in {
        "WORK_DIR": str(tmp_path),
        "DATA_DIR": str(tmp_path),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "provenance"),
        "WANDB_PROJECT": "recipe-test",
        "MODEL": "d20",
        "COMPUTE_BUDGET": "3e19",
        "SCHEDULE": "cosine",
        "WORLD_SIZE": "8",
        "LONGCAT": "1",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("GLOBAL_BATCH_SIZE", "INTRA_LAYER_MICRO_BATCH", "LR", "CHECKPOINT_INTERVAL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(data_module, "verify_data_contract", lambda root: {"eval_tokens": 100139008})
    result = runpy.run_path(str(ROOT / "examples/v1/scaling_ladder/config.py"))
    trainer, contract = result["trainer"], result["run_contract"]
    assert contract["source_commit"] == SOURCE_COMMIT and contract["longcat"]
    assert trainer.model_cfg.longcat_ngram.table_parameter_budget == 4059475160
    assert trainer.model_cfg.longcat_ngram.table_lr_multiplier == 5
    assert trainer.model_cfg.longcat_ngram.table_weight_decay == 0
    assert trainer.model_cfg.longcat_ngram.table_grad_clip_mode == "separate"
    assert trainer.global_batch_size == 168 and trainer.dataloader_cfg.physical_micro_batch == 3
    assert trainer.intra_layer_micro_batch == 1
    assert trainer.checkpoint_interval == 609 and trainer.checkpoint_maxkeep == 1
    assert trainer.evaluation_cfg.interval == 609
    assert trainer.lr_cfg.initial_step == 1
    assert trainer.optim_cfg.momentum_type == "ema" and trainer.optim_cfg.fp32_update_scaling
    assert trainer.optim_cfg.ns_coeff_type == "fp16_polar_express_5"
    assert trainer.optim_cfg.momentum == 0.95 and trainer.optim_cfg.nesterov


def test_longcat_explicit_overrides_recompute_horizon():
    row = longcat_ladder_plan("d12", 10**19, 8, batch=64, lr=0.001, micro_batch=4)
    assert row["global_batch_size"] == 64 and row["lr"] == 0.001
    assert row["intra_layer_micro_batch"] == 4 and row["gradient_accumulation"] == 2
    assert row["total_step"] > 12297
    with pytest.raises(ValueError, match="divisible"):
        longcat_ladder_plan("d12", 10**19, 8, batch=65)
