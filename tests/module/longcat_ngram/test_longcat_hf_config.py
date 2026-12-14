"""Public official config round-trip for enabled Qwen3.5 LongCat models."""

import re

import pytest

from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
from xtuner._testing import HFConfigFieldDependency, check_hf_config_save
from xtuner.v1.model.dense.qwen3_5_text import Qwen3_5_VLTextDense2BConfig
from xtuner.v1.model.moe.qwen3_5_text import Qwen3_5_VLTextMoE35BA3BConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig


class TestLongCatHFConfig:
    @pytest.mark.parametrize("moe", [False, True])
    def test_public_from_hf_save_hf_matches_official(self, tmp_path, moe):
        official_cls = Qwen3_5MoeTextConfig if moe else Qwen3_5TextConfig
        config_cls = Qwen3_5_VLTextMoE35BA3BConfig if moe else Qwen3_5_VLTextDense2BConfig
        kwargs = dict(
            vocab_size=17,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            eos_token_id=2,
            bos_token_id=1,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [1, 1, 2],
            },
            architectures=["Qwen3_5MoeForCausalLM" if moe else "Qwen3_5ForCausalLM"],
            dtype="bfloat16",
        )
        if moe:
            kwargs.update(
                num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16
            )
        else:
            kwargs["intermediate_size"] = 64
        official = official_cls(**kwargs)
        official.save_pretrained(tmp_path)
        config = config_cls.from_hf(tmp_path)
        config.longcat_ngram = LongCatNgramConfig(table_parameter_budget=1000)
        assert isinstance(config.hf_config, official_cls)
        assert any(
            re.search(pattern, "model.layers.0.linear_attn.A_log") for pattern in config.hf_save_cfg.fp32_keys_pattern
        )
        check_hf_config_save(
            config,
            tmp_path,
            engine_dependencies=(
                HFConfigFieldDependency(
                    engine="sglang",
                    version="0.5.23",
                    path="/rope_parameters/mrope_interleaved",
                    expected=True,
                    reason="Qwen3.5 interleaved mRoPE is consumed by fused rotary attention; this is a field audit only.",
                    source="https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/qwen3_5.py#L1566",
                ),
            ),
            allowed_export_differences={"/longcat_ngram": "Explicit input module; loaded by LongCatHFModel."},
        )
        exported = tmp_path / "exported"
        config.save_hf(exported)
        restored = config_cls.from_hf(exported)
        assert restored.longcat_ngram == config.longcat_ngram
        assert restored.hf_config.to_dict() == config.hf_config.to_dict()


@pytest.mark.parametrize("variant", ("kda", "gr", "ncp", "meta"))
def test_research_compositions_reject_stock_hf_config(variant):
    from examples.v1.qwen35_48l.model_configs import model_config

    config = model_config(variant)
    config.longcat_ngram = LongCatNgramConfig(table_parameter_budget=1000)
    with pytest.raises(NotImplementedError, match="stock-HF conversion supports only vanilla"):
        _ = config.hf_config


@pytest.mark.parametrize("change", ("sigmoid", "quantile", "scale", "unnormalized", "shared_gate", "mudd"))
def test_stock_hf_config_rejects_unrepresented_forward_semantics(change):
    from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

    if change == "mudd":
        config = Qwen3_5_VLTextDense2BConfig(mudd_enabled=True)
    else:
        config = Qwen3_5_VLTextMoE35BA3BConfig()
        if change == "quantile":
            config.router = NoAuxRouterConfig(
                scoring_func="sigmoid",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
                n_group=1,
                topk_group=1,
                bias_update_method="quantile",
            )
        elif change == "shared_gate":
            config.with_shared_expert_gate = False
        else:
            fields = {
                "sigmoid": {"scoring_func": "sigmoid"},
                "scale": {"router_scaling_factor": 2.0},
                "unnormalized": {"norm_topk_prob": False},
            }
            config.router = config.router.model_copy(update=fields[change])
    config.longcat_ngram = LongCatNgramConfig(table_parameter_budget=1000)
    with pytest.raises(NotImplementedError, match="stock-HF conversion supports only vanilla"):
        _ = config.hf_config
