"""Shared router and stored-gamma policies for the Qwen3.5 experiment
recipes."""

from xtuner.v1.config.optim import ParamOverride
from xtuner.v1.model.moe.ncp_moe.ncp_moe_gr import ConceptLMQwen35MoEGRConfig
from xtuner.v1.model.moe.qwen3_5_gr import Qwen3_5_GRMoEConfig
from xtuner.v1.model.moe.qwen3_5_ncp import Qwen3_5_NCPMoEConfig
from xtuner.v1.model.moe.qwen3_5_text import Qwen3_5_VLTextMoEConfig
from xtuner.v1.module.attention import KDAConfig


def moe_optimizer_overrides(
    model: Qwen3_5_VLTextMoEConfig, *, router_weight_decay: float | None = None
) -> dict[str, ParamOverride]:
    """Use AdamW for expert routers and decay only zero-centered norm gamma.

    Args:
        model (Qwen3_5_VLTextMoEConfig): Recipe model configuration.
        router_weight_decay (float | None): Preserve a recipe-specific router decay;
            None inherits the optimizer's existing category policy.

    Returns:
        dict[str, ParamOverride]: Native optimizer overrides; no model construction is required.
    """
    overrides = {
        r"^(?:layers|meta_pools)\.\d+\.gate\.(?:weight|bias)$": ParamOverride(
            algorithm="adamw", weight_decay=router_weight_decay
        )
    }
    gamma_patterns = []
    if model.rms_norm_type == "zero_centered":
        gamma_patterns.extend(
            [r"^norm\.weight$", r"^layers\.\d+\.(?:input_layernorm|post_attention_layernorm)\.weight$"]
        )
        if isinstance(model, Qwen3_5_NCPMoEConfig):
            gamma_patterns.append(r"^concept_vq_(?:input|pred)_norm\.weight$")
    if model.attention.qk_norm and model.attention.rms_norm_type == "zero_centered":
        gamma_patterns.append(r"^layers\.\d+\.self_attn\.[qk]_norm\.weight$")
    if isinstance(model.linear_attention, KDAConfig) and model.linear_attention.rms_norm_type == "zero_centered":
        gamma_patterns.append(r"^layers\.\d+\.self_attn\.o_norm\.weight$")
    if isinstance(model, (Qwen3_5_GRMoEConfig, ConceptLMQwen35MoEGRConfig)):
        # GR stores a [branches, hidden] gamma directly, not a norm.weight module.
        gamma_patterns.extend([r"^layers\.\d+\.(?:attn_gr|mlp_gr)\.norm$", r"^(?:stage_reads\.\w+\.)?final_gr\.norm$"])
    if isinstance(model, ConceptLMQwen35MoEGRConfig):
        gamma_patterns.append(r"^prediction_gr\.norm$")
    for pattern in gamma_patterns:
        overrides[pattern] = ParamOverride(algorithm="adamw", weight_decay=0.1)
    return overrides
