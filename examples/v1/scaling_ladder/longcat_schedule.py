"""LongCat cosine ladder equations from Rubin Wei's source at 7135cf2b."""

import math

from examples.v1.scaling_ladder.model_configs import model_config
from examples.v1.scaling_ladder.schedule import (
    FLOPS_PER_TOKEN,
    MBS_CAP,
    aligned_batch,
    cosine_warmup,
    ours_centers,
    physical_mbs,
)
from xtuner.v1.model.moe.qwen3_5_text import Qwen3_5_VLTextMoEConfig
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig


SOURCE_COMMIT = "7135cf2bb6af6ce684d60918ea9fdbe47e6e9519"
SOURCE_BATCH = {10**19: 112, 3 * 10**19: 168, 5 * 10**19: 224, 10**20: 192}


def base_parameter_count(config: Qwen3_5_VLTextMoEConfig) -> int:
    """Count the complete physical vanilla GDN model without allocating it.

    Args:
        config (Qwen3_5_VLTextMoEConfig): Untied, all-MoE GDN backbone.

    Returns:
        int: Embeddings, head, attention, experts, routers, gates and norms.
    """
    if (
        type(config) is not Qwen3_5_VLTextMoEConfig
        or not isinstance(config.linear_attention, GatedDeltaNetConfig)
        or not isinstance(config.attention, MHAConfig)
        or config.tie_word_embeddings
        or config.first_k_dense_replace
        or config.mtp_config is not None
        or config.longcat_ngram is not None
        or config.gate_bias
        or config.moe_bias
        or config.attention.qkv_bias
        or config.attention.o_bias
        or config.attention.with_sink
        or not config.attention.with_gate
        or not config.attention.qk_norm
        or set(config.layers_type) - {"full_attention", "linear_attention"}
    ):
        raise ValueError("Parameter equation requires the plain untied, bias-free, gated-MHA/GDN MoE backbone")
    h, layers = config.hidden_size, config.num_hidden_layers
    attn, recurrent = config.attention, config.linear_attention
    k = recurrent.num_key_heads * recurrent.key_head_dim
    v = recurrent.num_value_heads * recurrent.value_head_dim
    gdn = h * (2 * k + 3 * v + 2 * recurrent.num_value_heads)
    gdn += recurrent.conv_kernel_dim * (2 * k + v) + 2 * recurrent.num_value_heads + recurrent.value_head_dim
    mha = h * (3 * attn.num_attention_heads + 2 * attn.num_key_value_heads) * attn.head_dim + 2 * attn.head_dim
    expert = 3 * h * config.moe_intermediate_size * (config.n_routed_experts + config.n_shared_experts)
    layer = expert + h * config.n_routed_experts + h * int(config.with_shared_expert_gate) + 2 * h
    full = config.layers_type.count("full_attention")
    return 2 * config.vocab_size * h + h + layers * layer + full * mha + (layers - full) * gdn


def longcat_ladder_plan(
    model: str,
    compute: int,
    dp: int,
    *,
    batch: int | None = None,
    lr: float | None = None,
    micro_batch: int | None = None,
) -> dict:
    """Resolve source LongCat1x capacity, FLOPs, batching and cosine horizon.

    Args:
        model (str): Vanilla ladder model d8 through d24.
        compute (int): Requested training FLOPs.
        dp (int): Data-parallel world size.
        batch (int | None): Optional global sequence batch.
        lr (float | None): Optional backbone learning rate.
        micro_batch (int | None): Optional physical minibatch.

    Returns:
        dict: Complete one-run contract, including table and projection counts.
    """
    if model not in ("d8", "d12", "d16", "d20", "d24"):
        raise ValueError("The frozen LongCat ladder supports vanilla d8 through d24")
    prior_lr, raw_batch = ours_centers(compute)
    if batch is None:
        batch = SOURCE_BATCH[compute] if compute in SOURCE_BATCH else aligned_batch(raw_batch, dp)
    if dp < 1 or batch < 1 or batch % dp:
        raise ValueError("Global batch must be positive and divisible by WORLD_SIZE")
    cap = 3 if model == "d20" and compute in (3 * 10**19, 10**20) else MBS_CAP[model]
    micro_batch = physical_mbs(batch, dp, cap) if micro_batch is None else micro_batch
    if micro_batch < 1 or batch % (dp * micro_batch):
        raise ValueError("Global batch must be divisible by WORLD_SIZE * INTRA_LAYER_MICRO_BATCH")
    lr = 2 * prior_lr if lr is None else lr
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("LR must be finite and positive")
    config = model_config(model)
    base = base_parameter_count(config)
    ngram = LongCatNgramConfig(table_parameter_budget=base)
    rows, width = ngram.table_shape(config.vocab_size, config.hidden_size)
    table_parameters = sum(rows) * width
    projections = len(rows) * width * config.hidden_size
    flops = FLOPS_PER_TOKEN[model] + 6 * projections
    cost = flops * batch * 8192
    total = (compute + cost - 1) // cost
    warmup = cosine_warmup(total)
    return dict(
        model=model,
        schedule="cosine",
        compute=compute,
        flops_per_token=flops,
        global_batch_size=batch,
        intra_layer_micro_batch=micro_batch,
        lr=lr,
        total_step=total,
        warmup_steps=warmup,
        decay_steps=total - warmup,
        gradient_accumulation=batch // (dp * micro_batch),
        tokens_per_step=batch * 8192,
        actual_tokens=total * batch * 8192,
        actual_compute=total * cost,
        base_parameters=base,
        table_parameter_budget=base,
        table_parameters=table_parameters,
        projection_parameters=projections,
        total_parameters=base + table_parameters + projections,
    )
