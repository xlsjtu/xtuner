# Copyright (c) OpenMMLab. All rights reserved.
"""GR stream routing and stage boundaries for the NCP MoE topology.

The ordinary NCP class owns tower execution, VQ/HLM losses and checkpoint integration. This subclass owns stream
expansion, gated reads/writes, the teacher source and the final stream contraction. Decoder layers are reused.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from pydantic import model_validator
from torch import Tensor, nn
from typing_extensions import Self, override

from xtuner.v1.model.moe.moe import MoEConfig
from xtuner.v1.module.concept.sequence import expand_concepts, merge_chunks
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer
from xtuner.v1.module.residual.gated_residual import (
    GatedResidualBlock,
    GRConfig,
    GRContext,
    gr_input_expand,
    gr_observed_contract,
)
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

from .ncp_moe import ConceptLMQwen35MoE, ConceptLMQwen35MoEConfig, _NcpForwardState


class ConceptLMQwen35MoEGRConfig(ConceptLMQwen35MoEConfig):
    """Configure explicit GR routing around the NCP towers."""

    model_type: Literal["conceptlm_qwen35_moe_gr"] = "conceptlm_qwen35_moe_gr"
    router: GreedyRouterConfig | NoAuxRouterConfig = ConceptLMQwen35MoEConfig.model_fields["router"].default
    gr_config: GRConfig = GRConfig()
    concept_main_streams: Literal[True] = True
    concept_shift_feature: Literal[True] = True
    concept_main_stream_vq: bool = True
    concept_pack_towers: bool = False
    concept_pack_lm_head: bool = False

    @property
    def uses_concept_vq(self) -> bool:
        """Report whether this topology uses VQ and HLM.

        Returns:
            bool: Whether the single-stream predictor uses VQ and HLM supervision.
        """
        return self.concept_main_stream_vq

    @override
    def build(self) -> "ConceptLMQwen35MoEGR":
        """Build the GR model without changing ordinary NCP construction.

        Returns:
            ConceptLMQwen35MoEGR: Model with GR stream routing.
        """
        return ConceptLMQwen35MoEGR(self)

    @model_validator(mode="after")
    def _check_gr_contract(self) -> Self:
        if self.concept_shift_feature is not True:
            raise ValueError("NCP GR requires concept_shift_feature=True for causal decoding")
        if self.gr_config.num_branches != 4:
            raise ValueError("The main-stream concept module requires four GR streams")
        if self.first_k_dense_replace:
            raise ValueError("NCP GR requires all-MoE layers")
        if self.gr_config.checkpoint_cache_flat or (
            self.gr_config.checkpoint_cache_scales and self.expert_backend != "sonicmoe"
        ):
            raise ValueError("MoE layers recompute GR write routes and do not use cached read contexts")
        return self


@dataclass
class _NcpGRForwardState(_NcpForwardState):
    concept_write_scales: Tensor = field(init=False)


class ConceptLMQwen35MoEGR(ConceptLMQwen35MoE):
    """Apply GR to NCP while sharing the ordinary tower and loss execution.

    Args:
        config (ConceptLMQwen35MoEGRConfig): GR topology and backbone configuration.
    """

    config: ConceptLMQwen35MoEGRConfig
    supports_input_ngram = True
    state_type: type[_NcpForwardState] = _NcpGRForwardState

    def __init__(self, config: ConceptLMQwen35MoEGRConfig) -> None:
        config._check_gr_contract()
        super().__init__(config)

    @override
    def build_layers(self, config: MoEConfig) -> nn.ModuleDict:
        """Attach GR to the existing encoder and decoder layer implementations.

        Args:
            config (MoEConfig): Backbone configuration used to build all towers.

        Returns:
            nn.ModuleDict: Four-stream encoder/decoder and single-stream concept layers.
        """
        layer_cls = self.moe_decoder_layer_cls

        def make_layer(*, layer_idx: int, **kwargs: Any) -> MoEDecoderLayer:
            gr = None if layer_idx in self.predictor_indices else self.config.gr_config
            layer = layer_cls(layer_idx=layer_idx, gr_cfg=gr, **kwargs)
            if gr is not None:
                # GR already normalizes the streams before reading a sublayer input.
                cast(Any, layer).input_layernorm = nn.Identity()
                cast(Any, layer).post_attention_layernorm = nn.Identity()
            return layer

        self.moe_decoder_layer_cls = make_layer
        return super().build_layers(config)

    @override
    def init_extra_weights(self) -> set[str]:
        """Report no extra root-owned fusion weights.

        Returns:
            set[str]: Root parameter names initialized by this hook.
        """
        return set()

    @override
    def _configure_model_specific_layers(self) -> None:
        config = self.config
        gr = replace(config.gr_config, checkpoint_cache_scales=True)
        self.prediction_gr = GatedResidualBlock(config.hidden_size, gr)
        self.final_gr = GatedResidualBlock(config.hidden_size, config.gr_config, use_combine=False)
        cast(Any, self).norm = nn.Identity()
        self._configure_concept_modules()

    @override
    def _configure_decoder_fusion(self) -> None:
        # C-to-D uses the boundary GR write; no NCP fusion norms or alpha are registered.
        return None

    @property
    @override
    def _pack_towers_enabled(self) -> bool:
        return self.config.concept_pack_towers

    @property
    @override
    def _pack_lm_head_enabled(self) -> bool:
        return self.config.concept_pack_lm_head

    @override
    def _prepare_input_hidden(self, hidden: Tensor) -> Tensor:
        return gr_input_expand(hidden, self.config.gr_config.num_branches)

    @override
    def _observe_hidden(self, hidden: Tensor) -> Tensor:
        return gr_observed_contract(hidden) if hidden.ndim == 4 else hidden

    @override
    def _prepare_lm_hidden(self, hidden: Tensor) -> Tensor:
        return self.final_gr(hidden)

    @override
    def _pool_concepts(self, state: _NcpForwardState) -> None:
        gr_state = cast(_NcpGRForwardState, state)
        state.encoder_hidden = state.hidden_states
        read, route = self.prediction_gr.read(state.encoder_hidden)
        assert route.scales is not None
        state.hidden_states, state.concept_lengths = self.concept_chunk_merger(read, state.doc_lengths)
        state.concept_hidden = state.hidden_states
        gr_state.concept_write_scales = route.scales.unflatten(1, (-1, self.config.concept_chunk_size)).mean(2)

    @override
    def _concept_target_source(self, state: _NcpForwardState) -> Tensor:
        streams = state.encoder_hidden.detach() if self.config.concept_detach_hlm_target else state.encoder_hidden
        target, _ = merge_chunks(
            streams.mean(dim=-2), state.doc_lengths, self.config.concept_chunk_size, valid_tokens=state.valid_tokens
        )
        return target

    @override
    def _prepare_vq_input(self, concepts: Tensor, target: Tensor) -> Tensor:
        return target.detach()

    @override
    def _prepare_decoder(self, states: list[_NcpForwardState], *, batched: bool) -> None:
        config = self.config
        for state in states:
            update = state.hidden_states
            if config.uses_concept_vq:
                # The last concept layer has already applied its single-stream residual.
                update = self._decode_concepts(update)
                state.predicted = update
            expanded_update = expand_concepts(
                update, state.doc_lengths, state.concept_lengths, config.concept_chunk_size, shift_feature=True
            )
            scales = expand_concepts(
                cast(_NcpGRForwardState, state).concept_write_scales,
                state.doc_lengths,
                state.concept_lengths,
                config.concept_chunk_size,
                shift_feature=True,
            )
            # Expanding the update and its gates together preserves the document-local
            # repeat/shift of their product without materializing a four-stream delta.
            state.hidden_states = self.prediction_gr.write(
                state.encoder_hidden, expanded_update, GRContext(scales=scales)
            )


__all__ = ["ConceptLMQwen35MoEGR", "ConceptLMQwen35MoEGRConfig"]
