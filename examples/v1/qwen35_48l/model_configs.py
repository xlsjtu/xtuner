"""Cumulative 48-layer recipes from Chet's benchmark at 611934a0.

Model adapters own execution; this file only composes their existing configs.
"""

from xtuner.v1.loss.moe_loss import BalancingLossConfig
from xtuner.v1.model.moe.qwen3_5_gr import Qwen3_5_GRMoEConfig
from xtuner.v1.model.moe.qwen3_5_ncp import Qwen3_5_NCPMoEConfig
from xtuner.v1.model.moe.qwen3_5_ncp_longcat import Qwen3_5_NCPLongCatMoEConfig, Qwen3_5_NCPMetaLongCatMoEConfig
from xtuner.v1.model.moe.qwen3_5_ncp_meta import Qwen3_5_NCPMetaMoEConfig
from xtuner.v1.model.moe.qwen3_5_text import Qwen3_5_VLTextMoEConfig
from xtuner.v1.module.attention import GatedDeltaNetConfig, KDAConfig, MHAConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig
from xtuner.v1.module.residual.gated_residual import GRConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig


SOURCE_COMMIT = "611934a08a8f95cd1fd4bfb3cd728e62930f2ff2"
VARIANTS = ("vanilla", "qb", "kda", "gr", "ncp", "meta")
SOURCE_VARIANTS = dict(zip(VARIANTS, ("b0", "m1", "k1", "r1", "n1", "x1")))


def model_config(variant: str = "vanilla", *, longcat: bool = False) -> Qwen3_5_VLTextMoEConfig:
    """Build one audited cumulative variant without constructing parameters.

    Args:
        variant (str): Descriptive name of one source benchmark recipe.
        longcat (bool): Add the source LongCat input module to NCP or Meta.

    Returns:
        Qwen3_5_VLTextMoEConfig: Validated composition using native modules.
    """
    if variant not in VARIANTS:
        raise ValueError(f"VARIANT must be one of {VARIANTS}")
    if longcat and variant not in ("ncp", "meta"):
        raise ValueError("The 48-layer LongCat source contract requires VARIANT=ncp or meta")
    stage = VARIANTS.index(variant)
    fields = dict(
        vocab_size=248320,
        tie_word_embeddings=False,
        pad_token_id=None,
        eos_token_id=248044,
        max_position_embeddings=262144,
        num_hidden_layers=48,
        max_window_layers=48,
        use_sliding_window=False,
        hidden_size=2048,
        intermediate_size=0,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rms_norm_type="zero_centered",
        attention=MHAConfig(
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            with_gate=True,
            qk_norm=True,
            rms_norm_eps=1e-6,
            rms_norm_type="zero_centered",
            qkv_bias=False,
            o_bias=False,
            dropout=0.0,
            sliding_window=1024,
            attn_impl="flash_attention",
        ),
        linear_attention=GatedDeltaNetConfig(
            num_key_heads=16,
            num_value_heads=32,
            key_head_dim=128,
            value_head_dim=128,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        ),
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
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
            balancing_loss_alpha=0.001, balancing_loss_global_average=True, router_scoring_func="softmax"
        ),
        z_loss_cfg=None,
        mtp_config=None,
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=1e7, rope_type="qwen3_vl", partial_rotary_factor=0.25, mrope_section=[11, 11, 10]
        ),
        expert_backend="sonicmoe",
        ep_size=1,
        expert_tp_size=1,
        dispatcher=None,
        float8_cfg=None,
        compile_cfg=False,
    )
    model_cls = Qwen3_5_VLTextMoEConfig
    if stage >= 1:
        fields.update(
            router=NoAuxRouterConfig(
                scoring_func="sigmoid",
                norm_topk_prob=True,
                router_scaling_factor=2.6123214141498385,
                n_group=1,
                topk_group=1,
                bias_update_method="quantile",
                quantile_num_bins=1000,
                router_bias_update_speed=0.0,
                use_grouped_router=False,
            ),
            balancing_loss_cfg=None,
            with_shared_expert_gate=False,
        )
    if stage >= 2:
        # Source KDA has equal K/V heads and ordinary output gain (not d32's zero-centered gain).
        fields["linear_attention"] = KDAConfig(
            num_key_heads=32,
            num_value_heads=32,
            head_dim=128,
            conv_kernel_size=4,
            rms_norm_eps=1e-6,
            rms_norm_type="default",
            use_full_rank_gate=True,
            gate_lower_bound=-5.0,
        )
    if stage >= 3:
        model_cls = Qwen3_5_GRMoEConfig
        fields.update(
            gr_config=GRConfig(
                num_branches=4,
                eps=1e-6,
                init_std=0.02,
                compile_route=True,
                allow_eager_fallback=False,
                checkpoint_route=True,
                checkpoint_write=True,
                checkpoint_cache_flat=False,
                checkpoint_cache_scales=False,
            ),
            gr_recompute_last_layer=True,
        )
    if stage >= 4:
        model_cls = Qwen3_5_NCPMoEConfig
        fields.update(
            concept_encoder_layers=12,
            concept_predictor_layers=24,
            concept_decoder_layers=12,
            concept_chunk_size=4,
            concept_num_codebooks=32,
            concept_codebook_size=128,
            concept_commitment_cost=0.25,
            concept_vq_loss_weight=1.0,
            concept_hlm_loss_weight=1.0,
        )
    if stage >= 5:
        model_cls = Qwen3_5_NCPMetaMoEConfig
        fields.update(meta_local_expert_ratio=0.75, meta_num_pools=4, meta_topk=4)
    if longcat:
        model_cls = Qwen3_5_NCPMetaLongCatMoEConfig if variant == "meta" else Qwen3_5_NCPLongCatMoEConfig
        fields["longcat_ngram"] = LongCatNgramConfig()
    config = model_cls(**fields)
    config.sonicmoe_cfg.routing_mode = "general"
    return config
