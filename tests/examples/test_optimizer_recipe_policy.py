"""Verify recipe policies on actual model parameters and optimizer groups."""

import json
import runpy
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import nn

from examples.v1.optim import moe_optimizer_overrides
from examples.v1.qwen35_48l.model_configs import model_config
from examples.v1.vanilla_d32.data import DATA_IDENTITY
from xtuner.v1.config import MuonConfig
from xtuner.v1.module import RMSNorm
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEGate
from xtuner.v1.module.longcat_ngram.embedding import LongCatNgramEmbedding
from xtuner.v1.module.longcat_ngram.optim import configure_ngram_optimizer
from xtuner.v1.module.residual.gated_residual import GatedResidualBlock
from xtuner.v1.ops.gated_deltanet.fused_rms_norm_gated import FusedRMSNormGated


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def recipe_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import examples.v1.scaling_ladder.data as data_module

    for key in (
        "STAGE",
        "WORLD_SIZE",
        "BRANCH_STEP",
        "TOTAL_STEP",
        "RESUME_CHECKPOINT",
        "AUTO_RESUME",
        "MODEL",
        "COMPUTE_BUDGET",
        "SCHEDULE",
        "LONGCAT",
        "VARIANT",
        "GLOBAL_BATCH_SIZE",
        "PHYSICAL_MICRO_BATCH",
        "INTRA_LAYER_MICRO_BATCH",
        "WARMUP_STEPS",
        "LR",
        "NUM_HIDDEN_LAYERS",
        "SEQ_LEN",
        "CONCEPT_CHUNK_SIZE",
        "CHECKPOINT_INTERVAL",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in {
        "WORK_DIR": str(tmp_path / "work"),
        "DATA_DIR": str(tmp_path),
        "DATA_PATH": str(tmp_path / "tokens"),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "provenance.json"),
        "WANDB_PROJECT": "recipe-test",
    }.items():
        monkeypatch.setenv(key, value)
    (tmp_path / "ready.json").write_text(
        json.dumps(
            {
                "identity": DATA_IDENTITY,
                "total_steps": 16465,
                "splits": {"validation_450M": {"tokens": 450076344}},
            }
        )
    )
    monkeypatch.setattr(data_module, "verify_data_contract", lambda root: {"eval_tokens": 100139008})


def _build(model_cfg: Any, optim_cfg: MuonConfig) -> tuple[nn.Module, torch.optim.Optimizer]:
    # Meta construction preserves real module ownership/shapes without allocating
    # full experiment weights. Compiler and distributed setup are not under test.
    if hasattr(model_cfg, "gr_config"):
        model_cfg.gr_config = replace(model_cfg.gr_config, compile_route=False)
    with torch.device("meta"), patch("torch.cuda.Stream", return_value=None):
        model = model_cfg.build()
    with (
        patch("xtuner.v1.config.optim.dist.get_rank", return_value=1),
        patch("xtuner.v1.optim.muon.Muon._init_moe_subgroups"),
    ):
        optimizer = optim_cfg.build(model)
    configure_ngram_optimizer(model, optimizer)
    return model, optimizer


def _check_groups(model: nn.Module, optimizer: torch.optim.Optimizer, router_decay: float) -> dict[str, int]:
    groups = {id(parameter): group for group in optimizer.param_groups for parameter in group["params"]}
    counts = {"routers": 0, "meta_routers": 0, "gamma": 0, "ordinary_norms": 0, "gr": 0, "tables": 0}
    selected = set()
    for name, module in model.named_modules():
        if isinstance(module, MoEGate):
            counts["routers"] += 1
            counts["meta_routers"] += name.startswith("meta_pools.")
            for parameter in module.parameters(recurse=False):
                group = groups[id(parameter)]
                assert group["algorithm"] == "adamw", name
                if parameter is module.weight:
                    assert group["weight_decay"] == router_decay, name
                selected.add(id(parameter))
        if isinstance(module, (RMSNorm, FusedRMSNormGated, nn.RMSNorm)):
            weight = module.weight
            if weight is None:
                continue
            gamma = getattr(module, "zero_centered", False)
            group = groups[id(weight)]
            assert group["algorithm"] == "adamw", name
            assert group["weight_decay"] == (0.1 if gamma else 0.0), name
            counts["gamma" if gamma else "ordinary_norms"] += 1
            selected.add(id(weight))
        if isinstance(module, GatedResidualBlock):
            group = groups[id(module.norm)]
            assert module.norm.ndim == 2
            assert group["algorithm"] == "adamw" and group["weight_decay"] == 0.1, name
            counts["gr"] += 1
            counts["gamma"] += 1
            selected.add(id(module.norm))
        if isinstance(module, LongCatNgramEmbedding):
            group = groups[id(module.table.weight)]
            assert group["algorithm"] == "adamw" and group["weight_decay"] == 0.0
            assert group["lr"] == pytest.approx(optimizer.defaults["lr"] * 5)
            assert group["longcat_table"] and group["longcat_clip_mode"] == "separate"
            counts["tables"] += 1
    for name, parameter in model.named_parameters():
        if parameter.ndim == 1 and id(parameter) not in selected:
            assert groups[id(parameter)]["weight_decay"] == 0.0, name
    assert any(group["algorithm"] == "muon" for group in optimizer.param_groups)
    return counts


class TestRecipeOptimizerPolicy:
    @pytest.mark.parametrize(
        "recipe,options,router_decay",
        [
            ("vanilla_d16", {}, 0.1),
            ("vanilla_d32", {}, 0.1),
            ("scaling_ladder", {"MODEL": "d8", "SCHEDULE": "cosine"}, 0.0),
            ("scaling_ladder", {"MODEL": "d8", "SCHEDULE": "wsd"}, 0.1),
            ("scaling_ladder", {"MODEL": "ncp16_h512", "SCHEDULE": "cosine"}, 0.0),
            ("scaling_ladder", {"MODEL": "d8", "LONGCAT": "1"}, 0.0),
            *[("qwen35_48l", {"VARIANT": variant}, 0.1) for variant in ("vanilla", "qb", "kda", "gr", "ncp", "meta")],
            ("qwen35_48l", {"VARIANT": "meta", "LONGCAT": "1"}, 0.1),
        ],
    )
    def test_actual_recipe_parameter_groups(
        self,
        recipe_environment: None,
        monkeypatch: pytest.MonkeyPatch,
        recipe: str,
        options: dict[str, str],
        router_decay: float,
    ) -> None:
        for key, value in options.items():
            monkeypatch.setenv(key, value)
        trainer = runpy.run_path(str(ROOT / "examples/v1" / recipe / "config.py"))["trainer"]
        model, optimizer = _build(trainer.model_cfg, trainer.optim_cfg)
        counts = _check_groups(model, optimizer, router_decay)
        assert counts["routers"] >= trainer.model_cfg.num_hidden_layers
        assert counts["gamma"] > 0
        if options.get("VARIANT") == "meta":
            assert counts["meta_routers"] == trainer.model_cfg.meta_num_pools
        if options.get("VARIANT") in ("gr", "ncp", "meta"):
            assert counts["gr"] >= 2 * trainer.model_cfg.num_hidden_layers + 1
        assert counts["tables"] == int(options.get("LONGCAT", "0"))

    @pytest.mark.parametrize(
        "backbone,qk,kda",
        [
            ("default", "default", "default"),
            ("default", "zero_centered", "default"),
            ("zero_centered", "default", "zero_centered"),
        ],
    )
    def test_norm_type_selection_and_router_bias(
        self,
        backbone: str,
        qk: str,
        kda: str,
    ) -> None:
        model_cfg = model_config("kda")
        model_cfg.rms_norm_type = backbone
        model_cfg.attention.rms_norm_type = qk
        model_cfg.linear_attention.rms_norm_type = kda
        model_cfg.gate_bias = True
        optim_cfg = MuonConfig(
            weight_decay=0.1,
            one_d_weight_decay=0.0,
            embedding_weight_decay=0.0,
            lm_head_weight_decay=0.0,
            param_overrides=moe_optimizer_overrides(model_cfg),
        )
        model, optimizer = _build(model_cfg, optim_cfg)
        counts = _check_groups(model, optimizer, 0.1)
        assert (counts["gamma"] > 0) == ("zero_centered" in (backbone, qk, kda))
        assert counts["ordinary_norms"] > 0
        groups = {id(parameter): group for group in optimizer.param_groups for parameter in group["params"]}
        for module in model.modules():
            if isinstance(module, MoEGate):
                assert module.bias is not None
                assert groups[id(module.bias)]["algorithm"] == "adamw"
                assert groups[id(module.bias)]["weight_decay"] == 0.0
