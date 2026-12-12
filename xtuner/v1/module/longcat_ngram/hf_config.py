"""Official Qwen3.5 text config export for the optional LongCat
architecture."""

from typing import TYPE_CHECKING, Any, cast

from transformers import PretrainedConfig


if TYPE_CHECKING:
    from xtuner.v1.model.base import TransformerConfig
    from xtuner.v1.model.moe.moe import MoEConfig


def qwen35_hf_config(config: "TransformerConfig", *, moe: bool) -> PretrainedConfig:
    """Construct the official backbone config from current XTuner architecture.

    Args:
        config (TransformerConfig): Current text model configuration.
        moe (bool): Select the official MoE text config.

    Returns:
        PretrainedConfig: Official HF config with explicit LongCat metadata.
    """
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
    from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
    from xtuner.v1.module.router.greedy import GreedyRouterConfig

    unsupported = "LongCat stock-HF conversion supports only vanilla Qwen3.5 GDN dense/MoE; use native DCP for research compositions"
    if (
        type(config.attention) is not MHAConfig
        or type(config.linear_attention) is not GatedDeltaNetConfig
        or getattr(config, "gr_config", None) is not None
        or bool(getattr(config, "concept_encoder_layers", False))
        or getattr(config, "mudd_enabled", False)
        or config.mtp_config is not None
        or config.rms_norm_type != "zero_centered"
        or config.hidden_act != "silu"
        or config.use_sliding_window
    ):
        raise NotImplementedError(unsupported)
    attention = config.attention
    linear = config.linear_attention
    if (
        not attention.with_gate
        or not attention.qk_norm
        or attention.o_bias
        or attention.with_sink
        or attention.rms_norm_type != "zero_centered"
        or attention.rms_norm_eps != config.rms_norm_eps
        or attention.dropout != 0.0
        or linear.rms_norm_eps != config.rms_norm_eps
        or linear.hidden_act != "silu"
    ):
        raise NotImplementedError(unsupported)
    if moe:
        moe_config = cast("MoEConfig", config)
        router = moe_config.router
        if (
            type(router) is not GreedyRouterConfig
            or router.scoring_func != "softmax"
            or not router.norm_topk_prob
            or router.router_scaling_factor != 1.0
            or router.use_grouped_router
            or not moe_config.with_shared_expert_gate
            or moe_config.n_shared_experts < 1
            or moe_config.first_k_dense_replace
            or moe_config.gate_bias
            or moe_config.moe_bias
        ):
            raise NotImplementedError(unsupported)
    rope = {key: value for key, value in (config.rope_parameters or {}).items() if value is not None}
    if not rope.get("truncate"):
        rope.pop("truncate", None)
    if config.rope_parameters_cfg is not None and config.rope_parameters_cfg.use_fope:
        raise ValueError("The Qwen3.5 HF loader does not implement FoPE.")
    # XTuner uses this type to select the multi-axis rotary implementation;
    # official Qwen3.5 represents it as default RoPE plus mrope_section.
    if rope.get("rope_type") == "qwen3_vl":
        rope["rope_type"] = "default"
    rope["mrope_interleaved"] = True
    kwargs: dict[str, Any] = {
        "architectures": ["Qwen3_5MoeForCausalLM" if moe else "Qwen3_5ForCausalLM"],
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.attention.num_attention_heads,
        "num_key_value_heads": config.attention.num_key_value_heads,
        "head_dim": config.attention.head_dim,
        "hidden_act": config.hidden_act,
        "max_position_embeddings": config.max_position_embeddings,
        "rms_norm_eps": config.rms_norm_eps,
        "tie_word_embeddings": config.tie_word_embeddings,
        "pad_token_id": config.pad_token_id,
        "bos_token_id": getattr(config, "bos_token_id", None),
        "eos_token_id": config.eos_token_id,
        "attention_bias": config.attention.qkv_bias,
        "linear_conv_kernel_dim": linear.conv_kernel_dim,
        "linear_key_head_dim": linear.key_head_dim,
        "linear_value_head_dim": linear.value_head_dim,
        "linear_num_key_heads": linear.num_key_heads,
        "linear_num_value_heads": linear.num_value_heads,
        "layer_types": config.layers_type,
        "rope_parameters": rope,
        "dtype": "bfloat16",
        "longcat_ngram": config.longcat_ngram.model_dump() if config.longcat_ngram is not None else None,
    }
    if moe:
        moe_config = cast("MoEConfig", config)
        kwargs.update(
            num_experts=moe_config.n_routed_experts,
            num_experts_per_tok=moe_config.num_experts_per_tok,
            moe_intermediate_size=moe_config.moe_intermediate_size,
            shared_expert_intermediate_size=moe_config.moe_intermediate_size * moe_config.n_shared_experts,
        )
        return Qwen3_5MoeTextConfig(**kwargs)
    return Qwen3_5TextConfig(intermediate_size=config.intermediate_size, **kwargs)


def read_qwen35_hf_config(path: str, *, moe: bool, nested_keys: bool = False) -> dict[str, Any]:
    """Read official HF architecture values for the existing XTuner Qwen
    configs.

    Args:
        path (str): Local HF config directory.
        moe (bool): Expected MoE/dense backbone family.
        nested_keys (bool): Whether the XTuner model emits VLM-nested keys by default.

    Returns:
        dict: Constructor arguments including optional LongCat configuration.
    """
    from transformers import AutoConfig, Qwen3_5MoeTextConfig, Qwen3_5TextConfig
    from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
    from xtuner.v1.module.rope import RopeParametersConfig

    source = AutoConfig.from_pretrained(path)
    text = source.get_text_config()
    expected = Qwen3_5MoeTextConfig if moe else Qwen3_5TextConfig
    if not isinstance(text, expected):
        raise ValueError(f"Expected {expected.__name__}.")
    if not isinstance(text.eos_token_id, int):
        raise ValueError("XTuner Qwen3.5 needs one explicit EOS token ID.")
    layers = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(text.num_hidden_layers)]
    if text.layer_types != layers:
        raise ValueError("The current XTuner Qwen3.5 decoder requires a 3:1 GDN/full-attention pattern.")
    if text.attention_dropout != 0 or text.initializer_range != 0.02:
        raise ValueError("This Qwen adapter requires attention_dropout=0 and initializer_range=0.02.")
    rope = RopeParametersConfig.from_hf_config(text)
    if rope is not None and rope.rope_type == "default":
        rope = rope.model_copy(update={"rope_type": "qwen3_vl"})
    source_nested = source is not text
    mapping = None
    if source_nested and not nested_keys:
        mapping = {r"^model\.": "model.language_model."}
    elif nested_keys and not source_nested:
        mapping = {r"^model\.language_model\.": "model."}
    result: dict[str, Any] = {
        key: getattr(text, key)
        for key in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "max_position_embeddings",
            "rms_norm_eps",
            "hidden_act",
            "tie_word_embeddings",
            "pad_token_id",
            "eos_token_id",
            "bos_token_id",
        )
    }
    result.update(
        attention=MHAConfig(
            num_attention_heads=text.num_attention_heads,
            num_key_value_heads=text.num_key_value_heads,
            head_dim=text.head_dim,
            qkv_bias=text.attention_bias,
            with_gate=True,
            qk_norm=True,
            rms_norm_eps=text.rms_norm_eps,
            rms_norm_type="zero_centered",
        ),
        linear_attention=GatedDeltaNetConfig(
            conv_kernel_dim=text.linear_conv_kernel_dim,
            key_head_dim=text.linear_key_head_dim,
            value_head_dim=text.linear_value_head_dim,
            num_key_heads=text.linear_num_key_heads,
            num_value_heads=text.linear_num_value_heads,
            hidden_act=text.hidden_act,
            rms_norm_eps=text.rms_norm_eps,
        ),
        rope_parameters_cfg=rope,
        hf_key_mapping=mapping,
        longcat_ngram=getattr(text, "longcat_ngram", None),
    )
    if moe:
        from xtuner.v1.module.router.greedy import GreedyRouterConfig

        if text.shared_expert_intermediate_size % text.moe_intermediate_size:
            raise ValueError("Shared expert width must be a multiple of the routed expert width.")
        result.update(
            intermediate_size=0,
            n_routed_experts=text.num_experts,
            num_experts_per_tok=text.num_experts_per_tok,
            moe_intermediate_size=text.moe_intermediate_size,
            n_shared_experts=text.shared_expert_intermediate_size // text.moe_intermediate_size,
            router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        )
    else:
        result["intermediate_size"] = text.intermediate_size
    return result
