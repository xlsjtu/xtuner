"""Qwen3.5 shapes adapted from jyhuang's ConceptLM ladder at 9892ab2e.

All variants reuse the native model, attention and expert modules.
"""

from xtuner.v1.loss.moe_loss import BalancingLossConfig
from xtuner.v1.model.moe.ncp_moe import ConceptLMQwen35MoEConfig
from xtuner.v1.model.moe.qwen3_5_text import Qwen3_5_VLTextMoEConfig
from xtuner.v1.module.attention import GatedDeltaNetConfig, KDAConfig, MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig


# Layers, hidden width, full Q/KV heads, recurrent K/V heads, expert width.
SHAPES = {
    "d8": (8, 512, 4, 1, 4, 8, 128),
    "d12": (12, 768, 6, 1, 6, 12, 192),
    "d16": (16, 1024, 8, 1, 8, 16, 256),
    "d20": (20, 1280, 10, 1, 10, 20, 320),
    "d24": (24, 1536, 12, 2, 12, 24, 384),
    "d32": (32, 2048, 16, 2, 16, 32, 512),
}


def model_config(model_id: str, *, kda: bool = False) -> Qwen3_5_VLTextMoEConfig:
    """Build a 3:1 recurrent/full-attention MoE from existing modules."""
    layers, hidden, query, kv, key, value, intermediate = SHAPES[model_id]
    if kda:
        recurrent = KDAConfig(
            num_key_heads=key,
            num_value_heads=value,
            head_dim=128,
            conv_kernel_size=4,
            rms_norm_eps=1e-6,
            rms_norm_type="zero_centered",
            use_full_rank_gate=True,
            gate_lower_bound=-5.0,
        )
    else:
        recurrent = GatedDeltaNetConfig(
            num_key_heads=key,
            num_value_heads=value,
            key_head_dim=128,
            value_head_dim=128,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        )
    config = Qwen3_5_VLTextMoEConfig(
        vocab_size=248320,
        tie_word_embeddings=False,
        pad_token_id=None,
        eos_token_id=248044,
        max_position_embeddings=262144,
        num_hidden_layers=layers,
        max_window_layers=layers,
        hidden_size=hidden,
        intermediate_size=0,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rms_norm_type="zero_centered",
        attention=MHAConfig(
            num_attention_heads=query,
            num_key_value_heads=kv,
            head_dim=256,
            with_gate=True,
            qk_norm=True,
            rms_norm_eps=1e-6,
            rms_norm_type="zero_centered",
            qkv_bias=False,
            o_bias=False,
            dropout=0.0,
            sliding_window=-1,
            attn_impl="flash_attention",
        ),
        linear_attention=recurrent,
        n_routed_experts=128,
        n_shared_experts=1,
        num_experts_per_tok=8,
        moe_intermediate_size=intermediate,
        with_shared_expert_gate=True,
        first_k_dense_replace=0,
        hidden_factor=1.0,
        gate_bias=False,
        moe_bias=False,
        router=GreedyRouterConfig(
            scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0, use_grouped_router=False
        ),
        router_compute_dtype="float32",
        balancing_loss_cfg=BalancingLossConfig(
            balancing_loss_alpha=0.001,
            balancing_loss_global_average=False,
            router_scoring_func="softmax",
        ),
        z_loss_cfg=None,
        mtp_config=None,
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=1e7,
            rope_type="qwen3_vl",
            partial_rotary_factor=0.25,
            mrope_section=[11, 11, 10],
        ),
        expert_backend="sonicmoe",
        ep_size=1,
        expert_tp_size=1,
        dispatcher=None,
        float8_cfg=None,
        compile_cfg=False,
    )
    config.sonicmoe_cfg.routing_mode = "general"
    return config


NCP_SHAPES = {
    "ncp16_h512": ("d8", (4, 8, 4)),
    "ncp32_h1024": ("d16", (8, 16, 8)),
    "ncp48_h1536": ("d24", (12, 24, 12)),
}


def ncp_model_config(model_id: str) -> ConceptLMQwen35MoEConfig:
    """Frozen grouped-KDA meanpooling NCP ladder, without copying model
    code."""
    baseline, depths = NCP_SHAPES[model_id]
    base = model_config(baseline, kda=True)
    # The historical NCP ladder uses ordinary KDA output gain, unlike d32.
    base.linear_attention.rms_norm_type = "default"
    fields = {name: getattr(base, name) for name in type(base).model_fields if name != "model_type"}
    fields.update(num_hidden_layers=sum(depths), max_window_layers=sum(depths))
    return ConceptLMQwen35MoEConfig(
        **fields,
        concept_encoder_layers=depths[0],
        concept_predictor_layers=depths[1],
        concept_decoder_layers=depths[2],
        concept_chunk_size=4,
        concept_chunk_merge_method="meanpooling",
        concept_codebook_size=128,
        concept_num_codebooks=32,
        concept_commitment_cost=0.25,
        concept_merge_mode="raw_logits",
        concept_shift_feature=True,
        concept_detach_hlm_target=True,
        concept_vq_loss_weight=1.0,
        concept_hlm_loss_weight=1.0,
    )
