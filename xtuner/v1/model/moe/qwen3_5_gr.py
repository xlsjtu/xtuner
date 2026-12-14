"""Gated Residual composition for Qwen3.5 MoE.

The controller equations and initialization come from feat/gr-onto-master, commit
e17400681adecebafd8b2c809382fbf6b102589c. Both sublayer Pre-Norms remain, as in that branch. Only this explicit model
type expands residual states; the existing Qwen configurations and their serialized fields do not change. The adapter
currently supports the single-context, non-EP training.
"""

from functools import partial
from pathlib import Path
from typing import Any, NoReturn

import torch
from pydantic import Field, model_validator
from typing_extensions import Self

from xtuner.v1.config import FSDPConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.base import HFSaveCfg
from xtuner.v1.model.moe.moe import MoEConfig
from xtuner.v1.model.moe.qwen3_5_text import (
    Qwen3_5_VLTextMoE,
    Qwen3_5_VLTextMoE35BA3BConfig,
    Qwen3_5_VLTextMoEConfig,
)
from xtuner.v1.module.attention import GatedDeltaNetConfig, KDAConfig, MHAConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer
from xtuner.v1.module.residual.gated_residual import (
    GatedResidualBlock,
    GRConfig,
    gr_input_expand,
    gr_observed_contract,
)
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig


class Qwen3_5_GRMoE(Qwen3_5_VLTextMoE):
    """Reuse the MoE stack, dispatch, QB lifecycle and FSDP wrapping."""

    config: "Qwen3_5_GRMoEConfig"

    def build_layers(self, config: MoEConfig) -> torch.nn.ModuleDict:
        assert isinstance(config, Qwen3_5_GRMoEConfig)
        self.moe_decoder_layer_cls = partial(MoEDecoderLayer, gr_cfg=config.gr_config)
        return super().build_layers(config)

    def _configure_model_specific_layers(self) -> None:
        super()._configure_model_specific_layers()
        # Register before load-spec discovery and FSDP root sharding.
        self.final_gr = GatedResidualBlock(self.config.hidden_size, self.config.gr_config, use_combine=False)

    def _decoder_stack(self, *, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        branches = gr_input_expand(hidden_states, self.config.gr_config.num_branches)
        branches = super()._decoder_stack(hidden_states=branches, **kwargs)
        if self.config.return_hidden_states:
            kwargs["output"]["hidden_states"] = [
                gr_observed_contract(value) for value in kwargs["output"]["hidden_states"]
            ]
        return self.final_gr(branches)

    def forward(self, seq_ctx, *args, **kwargs):
        if isinstance(seq_ctx, list):
            raise NotImplementedError("GR does not support domino intra-layer microbatching")
        return super().forward(seq_ctx, *args, **kwargs)

    def to_hf_key_list(self, key: str) -> list[str]:
        return [key]

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        return loaded_tensor

    def fully_shard(self, fsdp_config: FSDPConfig) -> Self:
        if fsdp_config.tp_size != 1 or fsdp_config.ep_size != 1:
            raise ValueError("GR currently requires tensor and expert parallel size 1")
        return super().fully_shard(fsdp_config)

    def from_hf(self, hf_path: str | Path, strict: bool = True) -> tuple:
        raise NotImplementedError("GR composition requires a matching native XTuner DCP checkpoint")

    def set_hf(self, hf_path: str | Path) -> NoReturn:
        raise NotImplementedError("GR composition requires a matching native XTuner DCP checkpoint")

    def save_hf(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("GR HuggingFace conversion is unsupported; save an XTuner DCP checkpoint")

    def async_save_hf(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("GR HuggingFace conversion is unsupported; save an XTuner DCP checkpoint")

    def generate(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("GR generation with cached residual branches is unsupported")

    def _should_recompute(self, layer_idx: int | None, mtp_idx: int | None) -> bool:
        # Native MoE exempts the last layer even at ratio=1. GR's multi-stream
        # residual makes its unrecomputed sublayer activations expensive.
        # Keep this opt-in and preserve all partial-recompute policies.
        if (
            self.config.gr_recompute_last_layer
            and layer_idx == self.config.num_hidden_layers - 1
            and mtp_idx is None
            and self.fsdp_config is not None
            and self.fsdp_config.recompute_ratio == 1.0
        ):
            return True
        return super()._should_recompute(layer_idx, mtp_idx)


class Qwen3_5_GRMoEConfig(Qwen3_5_VLTextMoEConfig):
    """Opt-in GR configuration composed from existing attention and expert
    modules."""

    # Reuse preset values; this generic base permits independent GDN/KDA and router composition.
    vocab_size: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["vocab_size"].default
    max_position_embeddings: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["max_position_embeddings"].default
    pad_token_id: int | None = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["pad_token_id"].default
    eos_token_id: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["eos_token_id"].default
    num_hidden_layers: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["num_hidden_layers"].default
    max_window_layers: int | None = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["max_window_layers"].default
    hidden_size: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["hidden_size"].default
    intermediate_size: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["intermediate_size"].default
    rms_norm_eps: float = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["rms_norm_eps"].default
    hidden_act: str = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["hidden_act"].default
    attention: MHAConfig = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["attention"].default
    tie_word_embeddings: bool = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["tie_word_embeddings"].default
    n_routed_experts: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["n_routed_experts"].default
    n_shared_experts: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["n_shared_experts"].default
    num_experts_per_tok: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["num_experts_per_tok"].default
    first_k_dense_replace: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["first_k_dense_replace"].default
    hidden_factor: float = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["hidden_factor"].default
    moe_intermediate_size: int = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["moe_intermediate_size"].default
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=Qwen3_5_VLTextMoE35BA3BConfig.model_fields["rope_parameters_cfg"].default_factory
    )
    model_type: str = "qwen3_5_gr_moe"
    # Native checkpoint keys also drive BaseModel's FSDP mixed-precision exclusions.
    hf_save_cfg: HFSaveCfg = HFSaveCfg(
        fp32_keys_pattern=[
            r"^layers\.\d+\.self_attn\.norm\.weight$",
            r"^layers\.\d+\.self_attn\.A_log$",
            r"^layers\.\d+\.self_attn\.dt_bias$",
        ],
    )
    lm_loss_cfg: CELossConfig = CELossConfig()
    linear_attention: GatedDeltaNetConfig | KDAConfig | None = Qwen3_5_VLTextMoE35BA3BConfig.model_fields[
        "linear_attention"
    ].default
    router: GreedyRouterConfig | NoAuxRouterConfig = Qwen3_5_VLTextMoE35BA3BConfig.model_fields["router"].default
    gr_config: GRConfig = GRConfig()
    gr_recompute_last_layer: bool = False

    @model_validator(mode="before")
    @classmethod
    def read_saved_topology(cls, values: Any) -> Any:
        if isinstance(values, dict):
            # Trainer JSON includes derived layer schedules. Explicit topology
            # fields remain authoritative when reconstructing the configuration.
            return {name: value for name, value in values.items() if name not in cls.model_computed_fields}
        return values

    @model_validator(mode="after")
    def validate_gr(self) -> Self:
        if self.gr_config.checkpoint_cache_flat:
            raise ValueError("GR MoE does not support cached normalized inputs")
        if self.first_k_dense_replace or self.mtp_config is not None or self.ep_size > 1 or self.expert_tp_size > 1:
            raise ValueError("GR requires all-MoE layers, no MTP, and EP/ETP=1")
        return self

    @classmethod
    def from_hf(cls, hf_path: str | Path) -> Self:
        raise NotImplementedError("GR architecture must be configured explicitly, not inferred from HF Qwen")

    def build(self) -> Qwen3_5_GRMoE:
        return Qwen3_5_GRMoE(self)
