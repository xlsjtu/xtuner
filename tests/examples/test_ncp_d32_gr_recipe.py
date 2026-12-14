"""Keep the standalone D32 GR recipe and launcher isolated from ordinary NCP."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from examples.v1.vanilla_d32.data import DATA_IDENTITY
from xtuner.v1.model.moe.moe import MoEModelOutputs
from xtuner.v1.model.moe.ncp_moe import ConceptLMQwen35MoEGR, ConceptLMQwen35MoEGRConfig
from xtuner.v1.ops.moe.sonicmoe import SonicMoEOp
from xtuner.v1.optim.muon import Muon


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "examples/v1/ncp_d32_gr/config.py"
BASE_RECIPE = ROOT / "examples/v1/ncp_d32/config.py"


@pytest.fixture
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ready = {"identity": DATA_IDENTITY, "total_steps": 16465, "splits": {"validation_450M": {"tokens": 450076344}}}
    (tmp_path / "ready.json").write_text(json.dumps(ready))
    for key, value in {
        "DATA_DIR": str(tmp_path),
        "WORK_DIR": str(tmp_path / "work"),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "tokenizer provenance.json"),
        "WORLD_SIZE": "128",
        "WANDB_PROJECT": "recipe-test",
    }.items():
        monkeypatch.setenv(key, value)
    for key in (
        "TOTAL_STEP",
        "INTRA_LAYER_MICRO_BATCH",
        "NCP_GR",
        "NCP_GR_MAIN_STREAMS",
        "NCP_GR_MAIN_STREAM_VQ",
        "NCP_GR_DEPTH",
        "NCP_GR_HSDP_SIZE",
        "NCP_GR_PACK_LM_HEAD",
        "NCP_GR_COMPILE_ROUTE",
        "EVAL_INTERVAL",
        "CHECKPOINT_INTERVAL",
        "RESUME_CHECKPOINT",
        "EXP_TRACKER",
        "WANDB_MODE",
    ):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


class TestNCPD32GRRecipe:
    def test_longcat_sqrt_recipe(self, environment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        recipe = runpy.run_path(str(RECIPE.with_name("longcat_config.py")))
        base = runpy.run_path(str(RECIPE))["trainer"]
        trainer = recipe["trainer"]
        cfg = trainer.model_cfg
        ngram = cfg.longcat_ngram
        assert ngram.amplification == "sqrt_hidden" and ngram.embedding_dim == 176
        assert (ngram.max_order, ngram.num_subtables, ngram.table_count) == (4, 4, 12)
        assert ngram.table_lr_multiplier == 5 and ngram.table_weight_decay == 0
        assert ngram.table_grad_clip_mode == "separate"
        assert trainer.internal_metrics_cfg.ngram_metrics_interval == 10
        assert base.model_cfg.longcat_ngram is None
        assert base.internal_metrics_cfg.ngram_metrics_interval == 0
        assert cfg.model_dump(exclude={"longcat_ngram"}) == base.model_cfg.model_dump(exclude={"longcat_ngram"})
        assert trainer.model_dump(exclude={"model_cfg", "internal_metrics_cfg"}) == base.model_dump(
            exclude={"model_cfg", "internal_metrics_cfg"}
        )
        monkeypatch.setattr(SonicMoEOp, "_resolve_official_api", lambda self: (None, None))
        monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)
        with torch.device("meta"):
            model = cfg.build()
        count = sum(p.numel() for p in model.parameters())
        assert count == recipe["run_contract"]["total_parameters"]
        assert count - sum(p.numel() for p in model.longcat_ngram.parameters()) == recipe["BASE_PARAMETERS"]
        assert isinstance(model.longcat_ngram.output_norm, torch.nn.Identity)
        assert model.longcat_ngram.scale == 2048**0.5
        assert "longcat_ngram.table.weight" in model.load_spec_mapping

    def test_d32_main_stream_vq_recipe(self, environment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        recipe = runpy.run_path(str(RECIPE))
        trainer = recipe["trainer"]
        cfg = trainer.model_cfg
        assert isinstance(cfg, ConceptLMQwen35MoEGRConfig)
        assert cfg.model_type == "conceptlm_qwen35_moe_gr"
        assert recipe["run_contract"]["tower_depths"] == (8, 16, 8)
        assert cfg.num_hidden_layers == cfg.max_window_layers == len(cfg.layers_type) == 32
        assert cfg.layers_type == (["linear_attention"] * 3 + ["full_attention"]) * 8
        assert cfg.concept_main_streams and cfg.concept_main_stream_vq and cfg.uses_concept_vq
        assert (cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.n_shared_experts) == (128, 8, 1)
        assert trainer.loss_cfg.logits_z_loss_alpha == cfg.lm_loss_cfg.logits_z_loss_alpha == 1e-5
        assert cfg.concept_vq_loss_weight == cfg.concept_hlm_loss_weight == 1.0
        assert cfg.balancing_loss_cfg is None and cfg.log_per_layer_maxvio
        assert cfg.router.scoring_func == "sigmoid" and cfg.router.bias_update_method == "quantile"
        assert cfg.router.norm_topk_prob and cfg.router.router_scaling_factor == 2.826119
        assert cfg.router.quantile_num_bins == 1000 and cfg.with_shared_expert_gate
        assert recipe["world"] == 128 and trainer.intra_layer_micro_batch == 2
        assert recipe["run_contract"]["layer_groups_per_rank"] == 8
        assert cfg.concept_batch_towers and cfg.concept_pack_towers and cfg.sonicmoe_cfg.merge_micro_batches
        assert not cfg.concept_pack_lm_head and trainer.loss_cfg.chunk_size == 16384
        assert trainer.fsdp_cfg.hsdp_sharding_size is None
        assert trainer.fsdp_cfg.recompute_ratio == 0.0
        assert trainer.checkpoint_interval == 1000 and trainer.checkpoint_maxkeep == 3
        monkeypatch.setattr(SonicMoEOp, "_resolve_official_api", lambda self: (None, None))
        monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)
        with torch.device("meta"):
            model = type(cfg).model_validate_json(cfg.model_dump_json()).build()
        assert isinstance(model, ConceptLMQwen35MoEGR)
        assert isinstance(model.norm, torch.nn.Identity)
        assert not any(name.startswith("decoder_fusion_") for name in model.state_dict())
        assert sum(param.numel() for param in model.parameters()) == 15_208_574_720
        for i, layer in enumerate(model.layers.values()):
            assert (layer.attn_gr is None) == (i in model.predictor_indices)
            assert (layer.mlp_gr is None) == (i in model.predictor_indices)
            assert isinstance(layer.input_layernorm, torch.nn.Identity) == (i not in model.predictor_indices)
            assert isinstance(layer.post_attention_layernorm, torch.nn.Identity) == (i not in model.predictor_indices)
        assert len(model.prediction_heads) == len(model.concept_quantizer.codebook) == 32
        assert model.concept_hlm_target_norm.weight is model.concept_vq_pred_norm.weight is None

        # Two globally reduced microbatches favor opposite experts in layer 0.
        # Layer 8 uses fewer concept positions and has one expert at twice the mean.
        counts = torch.full((32, 128), 4, dtype=torch.long)
        counts[0, :64], counts[0, 64:] = 8, 0
        counts[8:24] = 1
        counts[8, :64], counts[8, 64:] = 2, 0
        other = counts.clone()
        other[0] = counts[0].flip(0)
        losses = {key: torch.tensor(0.0) for key in ("ncp_lm_head_loss", "ncp_vq_loss", "ncp_hlm_loss")}
        outputs = [MoEModelOutputs(tokens_per_expert_global=c, extra_info=losses) for c in (counts, other)]
        logs = model.eval().post_micro_batch_forward(outputs)["logs_info"]
        assert {f"maxvio/layer{i}": logs[f"maxvio/layer{i}"] for i in range(32)} == {
            f"maxvio/layer{i}": float(i == 8) for i in range(32)
        }
        assert logs["maxvio/worst_layer"] == 1 and logs["maxvio"] == 1 / 32

    def test_main_streams_recipe(self, environment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("WORLD_SIZE", "256")
        trainer = runpy.run_path(str(RECIPE))["trainer"]
        assert trainer.fsdp_cfg.hsdp_sharding_size == 32
        assert trainer.model_cfg.concept_pack_lm_head
        assert trainer.loss_cfg.chunk_inplace_backward and trainer.loss_cfg.chunk_size == 8192
        monkeypatch.setenv("NCP_GR_HSDP_SIZE", "0")
        monkeypatch.setenv("NCP_GR_PACK_LM_HEAD", "0")
        ungrouped = runpy.run_path(str(RECIPE))["trainer"]
        assert ungrouped.fsdp_cfg.hsdp_sharding_size is None
        assert not ungrouped.model_cfg.concept_pack_lm_head
        assert not ungrouped.loss_cfg.chunk_inplace_backward and ungrouped.loss_cfg.chunk_size == 16384
        cfg = trainer.model_cfg
        assert cfg.balancing_loss_cfg is None and cfg.log_per_layer_maxvio
        assert cfg.z_loss_cfg is None
        assert trainer.loss_cfg.logits_z_loss_alpha == 1e-5
        assert cfg.gr_config.compile_route and not cfg.gr_config.allow_eager_fallback
        assert trainer.intra_layer_micro_batch == 2 and cfg.concept_batch_towers and cfg.concept_pack_towers
        assert cfg.gr_config.fused_read and cfg.gr_config.checkpoint_cache_scales
        assert cfg.sonicmoe_cfg.merge_micro_batches
        monkeypatch.setattr(SonicMoEOp, "_resolve_official_api", lambda self: (None, None))
        monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)
        with torch.device("meta"):
            model = type(cfg).model_validate_json(cfg.model_dump_json()).build()
        for i, layer in enumerate(model.layers.values()):
            assert (layer.attn_gr is None) == (i in model.predictor_indices)
            assert (layer.mlp_gr is None) == (i in model.predictor_indices)
            assert isinstance(layer.input_layernorm, torch.nn.Identity) == (i not in model.predictor_indices)
            assert isinstance(layer.post_attention_layernorm, torch.nn.Identity) == (i not in model.predictor_indices)
        assert sum(param.numel() for param in model.parameters()) == 15_208_574_720
        assert len(model.prediction_heads) == len(model.concept_quantizer.codebook) == 32
        assert all(book.shape == (128, 64) for book in model.concept_quantizer.codebook)
        assert model.concept_hlm_target_norm.weight is model.concept_vq_pred_norm.weight is None
        assert not hasattr(model, "decoder_fusion_repeated_alpha")
        assert set(model.load_spec_mapping) == set(model.state_dict())

    def test_d32_gr_preserves_native_recipe_hyperparameters(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        native = runpy.run_path(str(BASE_RECIPE))["trainer"]
        gr = runpy.run_path(str(RECIPE))["trainer"]
        topology_fields = {
            "model_type",
            "gr_config",
            "concept_main_streams",
            "concept_main_stream_vq",
            "concept_batch_towers",
            "concept_pack_towers",
            "concept_pack_lm_head",
            "router",
            "balancing_loss_cfg",
            "log_per_layer_maxvio",
            "sonicmoe_cfg",
        }
        assert gr.model_cfg.model_dump(exclude=topology_fields) == native.model_cfg.model_dump(exclude=topology_fields)
        assert gr.model_cfg.sonicmoe_cfg.model_dump(exclude={"merge_micro_batches"}) == (
            native.model_cfg.sonicmoe_cfg.model_dump(exclude={"merge_micro_batches"})
        )
        assert native.intra_layer_micro_batch == 1 and gr.intra_layer_micro_batch == 2
        for field in (
            "lr_cfg",
            "loss_cfg",
            "fsdp_cfg",
            "dataloader_cfg",
            "evaluation_cfg",
            "global_batch_size",
            "total_step",
            "seed",
        ):
            assert getattr(gr, field) == getattr(native, field), field

        assert gr.optim_cfg.model_dump(exclude={"param_overrides"}) == native.optim_cfg.model_dump(
            exclude={"param_overrides"}
        )
        native_overrides = native.optim_cfg.param_overrides
        gr_overrides = gr.optim_cfg.param_overrides
        assert all(gr_overrides[key] == value for key, value in native_overrides.items())
        assert set(gr_overrides) - set(native_overrides) == {
            r"^layers\.\d+\.(?:attn_gr|mlp_gr)\.norm$",
            r"^(?:stage_reads\.\w+\.)?final_gr\.norm$",
            r"^prediction_gr\.norm$",
        }

        assert gr.internal_metrics_cfg.monitor_moe_stability
        assert not native.internal_metrics_cfg.monitor_moe_stability
        assert gr.internal_metrics_cfg.model_dump(exclude={"monitor_moe_stability"}) == (
            native.internal_metrics_cfg.model_dump(exclude={"monitor_moe_stability"})
        )
        assert (native.checkpoint_interval, native.checkpoint_maxkeep) == (7000, 5)
        assert (gr.checkpoint_interval, gr.checkpoint_maxkeep) == (1000, 3)

    def test_short_run_keeps_full_lr_horizon_and_explicit_resume(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TOTAL_STEP", "2")
        monkeypatch.setenv("CHECKPOINT_INTERVAL", "2")
        monkeypatch.setenv("EVAL_INTERVAL", "0")
        monkeypatch.setenv("RESUME_CHECKPOINT", str(environment / "current-code checkpoint"))
        trainer = runpy.run_path(str(RECIPE))["trainer"]
        assert trainer.total_step == trainer.checkpoint_interval == 2
        assert trainer.lr_cfg.decay_steps == 16465 and trainer.lr_cfg.warmup_steps == 1600
        assert trainer.lr_cfg.initial_step == 0 and trainer.lr_cfg.lr_min == 1e-4
        assert trainer.evaluation_cfg is None
        assert str(trainer.load_checkpoint_cfg.checkpoint_path) == str(environment / "current-code checkpoint")

    @pytest.mark.parametrize(
        "values",
        [
            {"WORLD_SIZE": "0"},
            {"WORLD_SIZE": "3"},
            {"INTRA_LAYER_MICRO_BATCH": "0"},
            {"WORLD_SIZE": "256", "INTRA_LAYER_MICRO_BATCH": "3"},
            {"TOTAL_STEP": "0"},
            {"TOTAL_STEP": "16466"},
            {"EVAL_INTERVAL": "-1"},
            {"EXP_TRACKER": "unknown"},
        ],
    )
    def test_invalid_training_contract(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch, values: dict[str, str]
    ) -> None:
        for key, value in values.items():
            monkeypatch.setenv(key, value)
        with pytest.raises(ValueError):
            runpy.run_path(str(RECIPE))

    @pytest.mark.parametrize("field,value", [("identity", "different preparation"), ("total_steps", 2)])
    def test_rejects_wrong_preparation(self, environment: Path, field: str, value: str | int) -> None:
        path = environment / "ready.json"
        ready = json.loads(path.read_text())
        ready[field] = value
        path.write_text(json.dumps(ready))
        with pytest.raises(ValueError, match="audited full A276"):
            runpy.run_path(str(RECIPE))

    def test_requires_tokenizer_provenance(self, environment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TOKENIZER_PROVENANCE")
        with pytest.raises(KeyError, match="TOKENIZER_PROVENANCE"):
            runpy.run_path(str(RECIPE))

    def test_legacy_environment_cannot_change_recipe_topology(
        self, environment: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NCP_GR", "1")
        monkeypatch.setenv("NCP_GR_DEPTH", "48")
        monkeypatch.setenv("NCP_GR_MAIN_STREAMS", "0")
        monkeypatch.setenv("NCP_GR_MAIN_STREAM_VQ", "0")
        baseline = runpy.run_path(str(BASE_RECIPE))["trainer"].model_cfg
        gr = runpy.run_path(str(RECIPE))["trainer"].model_cfg
        assert baseline.num_hidden_layers == gr.num_hidden_layers == 32
        assert "gr_config" not in type(baseline).model_fields
        assert baseline.n_routed_experts == gr.n_routed_experts == 128
        assert gr.concept_main_streams and gr.concept_main_stream_vq
        assert gr.model_type != baseline.model_type

    @pytest.mark.parametrize(
        "longcat_ngram,config_override,config_name",
        [
            (None, None, "config.py"),
            ("0", None, "config.py"),
            ("1", None, "longcat_config.py"),
            ("0", "longcat_config.py", "longcat_config.py"),
            ("1", "config.py", "config.py"),
            ("invalid", None, None),
        ],
    )
    def test_launcher_uses_its_own_config_and_worker(
        self, tmp_path: Path, longcat_ngram: str | None, config_override: str | None, config_name: str | None
    ) -> None:
        binaries = tmp_path / "bin"
        binaries.mkdir()
        scripts = {
            "rjob": "import json, sys\nprint(json.dumps(sys.argv[1:]))\n",
            "python": "print('127.0.0.1 29517')\n",
            "torchrun": "import json, os, sys\nprint(json.dumps({'argv': sys.argv[1:], 'world': os.environ['WORLD_SIZE']}))\n",
        }
        for name, body in scripts.items():
            executable = binaries / name
            executable.write_text(f"#!{sys.executable}\n" + body)
            executable.chmod(0o755)
        recipe_dir = RECIPE.parent
        output = tmp_path / "output"
        env = {
            **os.environ,
            "PATH": f"{binaries}:" + os.environ["PATH"],
            "JOB_NAME": "ncp-gr-test",
            "WORK_DIR": str(output),
            "DRY_RUN": "true",
            "NUM_NODES": "16",
            "PROC_PER_NODE": "8",
            "CHARGED_GROUP": "llmshare_temp",
            "PRIORITY": "9",
        }
        env.pop("NCP_CONFIG", None)
        env.pop("LONGCAT_NGRAM", None)
        if longcat_ngram is not None:
            env["LONGCAT_NGRAM"] = longcat_ngram
        command = ["bash", str(recipe_dir / "rjob.sh")]
        if config_override is not None:
            command.extend(["-e", f"NCP_CONFIG={recipe_dir / config_override}"])
        result = subprocess.run(command, env=env, text=True, capture_output=True)
        if config_name is None:
            assert result.returncode == 2 and "LONGCAT_NGRAM must be 0 or 1" in result.stderr
            assert result.stdout == ""
            return
        result.check_returncode()
        args = json.loads(result.stdout)
        assert args[-3:] == ["--", "bash", str(recipe_dir / "entrypoint.sh")]
        assert all(
            option in args
            for option in ("-P=16", "--gpu=8", "--priority=9", "--charged-group=llmshare_temp", "--dry-run=true")
        )
        env.pop("LONGCAT_NGRAM", None)
        for index, arg in enumerate(args[:-1]):
            if arg == "-e":
                key, value = args[index + 1].split("=", 1)
                env[key] = value
        assert env["LONGCAT_NGRAM"] == (longcat_ngram or "0")
        env.update(TRAIN_ENV=str(tmp_path), DRY_RUN="false", KUBEBRAIN_REPLICA="0", TMPDIR=str(tmp_path))
        subprocess.run(
            ["bash", str(recipe_dir / "entrypoint.sh")], env=env, capture_output=True, text=True, check=True
        )
        invocation = json.loads((output / "node-logs/node-0.log").read_text().splitlines()[-1])
        assert invocation["world"] == "128"
        assert "--config=" + str(recipe_dir / config_name) in invocation["argv"]
        assert "examples.v1.ncp_d32_gr.gr_worker" in invocation["argv"]


def test_gr_gamma_native_optimizer_groups(environment, monkeypatch):
    trainer = runpy.run_path(str(RECIPE))["trainer"]
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: None)
    with torch.device("meta"):
        model = trainer.model_cfg.build()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    # Meta parameters exercise native grouping without FSDP communication meshes.
    monkeypatch.setattr(Muon, "_init_moe_subgroups", lambda self: None)
    optimizer = trainer.optim_cfg.build(model)
    groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    norms = [(n, p) for n, p in model.named_parameters() if n.endswith("_gr.norm")]
    assert len(norms) == 34
    for name, parameter in norms:
        assert groups[id(parameter)]["weight_decay"] == 0.1, name
        assert groups[id(parameter)]["algorithm"] == "adamw", name
    controllers = [(n, p) for n, p in model.named_parameters() if "_gr." in n and n.endswith(".weight")]
    assert len(controllers) == 101
    for name, parameter in controllers:
        assert groups[id(parameter)]["algorithm"] == "adamw", name
        assert groups[id(parameter)]["weight_decay"] == 0.1, name
    for parameter in (model.embed_tokens.weight, model.lm_head.weight):
        assert groups[id(parameter)]["algorithm"] == "adamw"
        assert groups[id(parameter)]["weight_decay"] == 0
