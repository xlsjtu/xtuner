"""D48 architecture, optimizer grouping and external data-config loading (CPU only)."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.ops.moe.sonicmoe import SonicMoEOp


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "examples/v1/ncp_d48_gr_ngram/config.py"


@pytest.fixture
def recipe_env(monkeypatch, tmp_path):
    external = tmp_path / "external_data"
    external.mkdir()
    (external / "reader.py").write_text("PACK_LENGTH = 8192\n")
    config = external / "config.py"
    config.write_text(
        "from xtuner.v1.datasets.config import BaseDataloaderConfig\n"
        "from .reader import PACK_LENGTH\n"
        "class OfflineOBFDConfig(BaseDataloaderConfig):\n"
        "    manifest_path: str\n"
        "    context_length: int = PACK_LENGTH\n"
        "    def build(self, *args, **kwargs):\n"
        "        raise NotImplementedError('Data reading is outside this recipe test')\n"
    )
    monkeypatch.setenv("DATALOADER_CONFIG", str(config))
    for key, value in dict(
        WORK_DIR=str(tmp_path),
        TOKENIZER_PATH=str(tmp_path),
        WORLD_SIZE="256",
    ).items():
        monkeypatch.setenv(key, value)
    for key in (
        "SMOKE_TEST",
        "OPTIMIZER",
        "MUON_EXTRA_SCALE",
        "UPDATE_METRICS_INTERVAL",
        "LONGCAT_NGRAM",
        "GLOBAL_BATCH_SIZE",
        "INTRA_LAYER_MICRO_BATCH",
        "TRAIN_TOKENS",
        "TOTAL_STEP",
        "WARMUP_STEPS",
        "SEQUENCE_LENGTH",
    ):
        monkeypatch.delenv(key, raising=False)


def test_d48_shape_and_native_parameter_count(recipe_env, monkeypatch):
    recipe = runpy.run_path(str(RECIPE))
    trainer, contract = recipe["trainer"], recipe["run_contract"]
    cfg = trainer.model_cfg
    assert cfg.n_routed_experts == 256 and cfg.n_shared_experts == 1 and cfg.num_experts_per_tok == 8
    assert not cfg.with_shared_expert_gate
    assert cfg.hidden_size == 2048 and cfg.moe_intermediate_size == 512
    assert (cfg.concept_encoder_layers, cfg.concept_predictor_layers, cfg.concept_decoder_layers) == (12, 24, 12)
    assert cfg.layers_type == (["linear_attention"] * 3 + ["full_attention"]) * 12
    assert (cfg.attention.num_attention_heads, cfg.attention.num_key_value_heads, cfg.attention.head_dim) == (
        16,
        2,
        256,
    )
    assert (
        cfg.linear_attention.num_key_heads,
        cfg.linear_attention.num_value_heads,
        cfg.linear_attention.head_dim,
    ) == (16, 32, 128)
    assert cfg.linear_attention.conv_kernel_size == 4
    assert cfg.router.scoring_func == "sigmoid" and cfg.router.bias_update_method == "quantile"
    assert cfg.balancing_loss_cfg is None and cfg.z_loss_cfg is None
    assert trainer.loss_cfg.logits_z_loss_alpha == 1e-5
    assert trainer.total_step == 5961 and contract["scheduled_slots"] == 100_008_984_576
    assert trainer.global_batch_size == 2048 and contract["contexts_per_rank"] == 8
    assert trainer.intra_layer_micro_batch == 2 and contract["layer_groups_per_rank"] == 4
    assert trainer.model_cfg.concept_batch_towers and trainer.model_cfg.concept_pack_towers
    assert trainer.model_cfg.sonicmoe_cfg.merge_micro_batches and trainer.loss_cfg.chunk_inplace_backward
    assert trainer.checkpoint_steps == (5961,)
    assert trainer.checkpoint_interval == 1000 and trainer.checkpoint_maxkeep == 1
    assert trainer.lr_cfg.warmup_steps == 600 and trainer.lr_cfg.lr_min == 5e-5
    monkeypatch.setattr(SonicMoEOp, "_resolve_official_api", lambda self: (None, None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)
    with torch.device("meta"):
        model = cfg.build()
    total = sum(p.numel() for p in model.parameters())
    assert total == contract["total_parameters"]
    assert total - sum(p.numel() for p in model.longcat_ngram.parameters()) == 41_635_593_856
    assert contract["table_parameters"] == 19_999_997_952
    assert contract["projection_parameters"] == 4_325_376
    assert cfg.longcat_ngram.table_lr_multiplier == 5 and cfg.longcat_ngram.table_weight_decay == 0
    assert cfg.longcat_ngram.table_grad_clip_mode == "separate"
    assert model.longcat_ngram.scale == 2048**0.5


def test_pair_changes_only_optimizer(recipe_env, monkeypatch):
    from xtuner.v1.config import AdamWConfig, MuonConfig

    monkeypatch.setenv("OPTIMIZER", "muon")
    muon = runpy.run_path(str(RECIPE))["trainer"]
    monkeypatch.setenv("OPTIMIZER", "adamw")
    adamw = runpy.run_path(str(RECIPE))["trainer"]
    assert isinstance(muon.optim_cfg, MuonConfig) and muon.optim_cfg.extra_scale_factor == 0.18
    assert isinstance(adamw.optim_cfg, AdamWConfig)
    assert adamw.model_dump(exclude={"optim_cfg"}) == muon.model_dump(exclude={"optim_cfg"})
    assert adamw.optim_cfg.lr == muon.optim_cfg.lr == 5e-4
    assert adamw.optim_cfg.lm_head_weight_decay == muon.optim_cfg.lm_head_weight_decay == 0
    assert muon.optimizer_metrics_cfg.interval == adamw.optimizer_metrics_cfg.interval == 1
    monkeypatch.setenv("LONGCAT_NGRAM", "0")
    with pytest.raises(ValueError, match="LONGCAT_NGRAM=1"):
        runpy.run_path(str(RECIPE))


@pytest.mark.parametrize("checkpointed", [False, True])
def test_native_pair_decay_groups_match(recipe_env, monkeypatch, checkpointed):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    import xtuner.v1.config.optim as optim_module
    from xtuner.v1.module.longcat_ngram.optim import configure_ngram_optimizer

    monkeypatch.setenv("OPTIMIZER", "muon")
    trainer = runpy.run_path(str(RECIPE))["trainer"]
    monkeypatch.setattr(SonicMoEOp, "_resolve_official_api", lambda self: (None, None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    with torch.device("meta"):
        model = trainer.model_cfg.build()

    if checkpointed:
        for index in model.layers:
            model.layers[index] = checkpoint_wrapper(model.layers[index])

    # Capture the real MuonConfig grouping without materializing a 61.6B optimizer.
    def capture(groups, **kwargs):
        return SimpleNamespace(param_groups=groups, defaults={"lr": kwargs["lr"]}, state={})

    monkeypatch.setattr(optim_module, "Muon", capture)
    muon = trainer.optim_cfg.build(model)
    for group in muon.param_groups:
        group.setdefault("weight_decay", trainer.optim_cfg.weight_decay)
        group.setdefault("lr", trainer.optim_cfg.lr)
        group.setdefault("algorithm", "muon")
    monkeypatch.setenv("OPTIMIZER", "adamw")
    adamw = runpy.run_path(str(RECIPE))["trainer"].optim_cfg.build(model)
    for optimizer in (muon, adamw):
        configure_ngram_optimizer(model, optimizer)
    mg = {id(p): g for g in muon.param_groups for p in g["params"]}
    ag = {id(p): g for g in adamw.param_groups for p in g["params"]}
    assert set(mg) == set(ag)
    differences = [
        (name, mg[id(parameter)]["weight_decay"], ag[id(parameter)]["weight_decay"])
        for name, parameter in model.named_parameters()
        if mg[id(parameter)]["weight_decay"] != ag[id(parameter)]["weight_decay"]
        or mg[id(parameter)]["lr"] != ag[id(parameter)]["lr"]
    ]
    assert not differences, differences
    table = ag[id(model.longcat_ngram.table.weight)]
    assert table["lr"] == 0.0025 and table["weight_decay"] == 0
    for layer in model.layers.values():
        assert mg[id(layer.gate.weight)]["algorithm"] == "adamw"
        assert mg[id(layer.gate.weight)]["weight_decay"] == 0.1
        for parameter in (layer.input_layernorm.parameters(), layer.post_attention_layernorm.parameters()):
            for gamma in parameter:
                assert mg[id(gamma)]["weight_decay"] == ag[id(gamma)]["weight_decay"] == 0.1
        attention = layer.self_attn
        for name in ("q_norm", "k_norm", "o_norm"):
            norm = getattr(attention, name, None)
            if norm is not None:
                assert mg[id(norm.weight)]["weight_decay"] == ag[id(norm.weight)]["weight_decay"] == 0.1
        for name in ("attn_gr", "mlp_gr"):
            block = getattr(layer, name, None)
            if block is not None:
                assert mg[id(block.norm)]["algorithm"] == "adamw"
                assert mg[id(block.norm)]["weight_decay"] == ag[id(block.norm)]["weight_decay"] == 0.1
    for block in (model.prediction_gr, model.final_gr):
        assert mg[id(block.norm)]["algorithm"] == "adamw"
        assert mg[id(block.norm)]["weight_decay"] == ag[id(block.norm)]["weight_decay"] == 0.1


def test_smoke_keeps_full_model_and_never_saves_checkpoint(recipe_env, monkeypatch):
    monkeypatch.setenv("SMOKE_TEST", "1")
    monkeypatch.setenv("WORLD_SIZE", "16")
    trainer = runpy.run_path(str(RECIPE))["trainer"]
    assert trainer.total_step == 3 and trainer.global_batch_size == 16
    assert trainer.model_cfg.num_hidden_layers == 48
    assert trainer.model_cfg.longcat_ngram.table_parameter_budget == 20_000_000_000
    assert trainer.checkpoint_interval is None and trainer.checkpoint_steps == ()
    assert trainer.hf_interval is None and trainer.snapshot_interval is None
    assert trainer.optim_cfg.foreach is True


def test_external_data_configuration_is_used(recipe_env):
    trainer = runpy.run_path(str(RECIPE))["trainer"]
    assert type(trainer.dataloader_cfg).__module__.startswith("_ncp_d48_training_data_")
    assert trainer.dataloader_cfg.context_length == 8192


def test_missing_external_data_configuration_fails(recipe_env, monkeypatch, tmp_path):
    monkeypatch.setenv("DATALOADER_CONFIG", str(tmp_path / "missing.py"))
    with pytest.raises(FileNotFoundError):
        runpy.run_path(str(RECIPE))
