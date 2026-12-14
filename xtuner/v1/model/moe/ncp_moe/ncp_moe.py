# Copyright (c) OpenMMLab. All rights reserved.
"""NCP three-tower topology composed from the Qwen3.5 MoE training modules.

Encoder and decoder route tokens; the predictor routes pooled concepts. Each
tower restarts the hybrid attention schedule. Concept modules remain in the
inherited root FSDP group: its forward materializes their parameters for both
quantization and decoding, without bypassing FSDP hooks or duplicating gradient
reductions. DCP uses the ordinary master model/optimizer checkpoint path.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import torch
from pydantic import Field, computed_field, model_validator
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torch.nn import functional as F
from typing_extensions import Self, override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import BalancingLossContext, CELossConfig, LMHeadLossContext, ZLossContext
from xtuner.v1.loss.aux_loss import AuxLossContext
from xtuner.v1.loss.hlm_loss import hlm_loss
from xtuner.v1.loss.utils import global_token_loss_weight
from xtuner.v1.loss.vq_loss import vq_loss
from xtuner.v1.model.moe.moe import MoEBatchForwardInfo, MoELossContextDict, MoEModelOutputs
from xtuner.v1.model.moe.qwen3_5_text import Qwen3_5_VLTextMoE, Qwen3_5_VLTextMoE35BA3BConfig
from xtuner.v1.model.utils import ModelForwardExtraLogInfo
from xtuner.v1.module.attention import KDAConfig
from xtuner.v1.module.concept.quantizer import ConceptQuantizer
from xtuner.v1.module.concept.sequence import (
    ChunkMergeMethod,
    ConceptChunkMerger,
    build_concept_context,
    concept_valid_mask,
    expand_concepts,
    merge_chunks,
    token_valid_mask,
    validate_concept_documents,
)
from xtuner.v1.module.decoder_layer.dense_decoder_layer import DenseDecoderLayerOutput
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayerOutput
from xtuner.v1.module.linear import build_linear
from xtuner.v1.module.linear.linear import _Linear
from xtuner.v1.utils.init_weight import init_params


def ncp_depths(num_layers: int, ratio: tuple[int, int, int] = (1, 2, 1)) -> tuple[int, int, int]:
    """Split ``num_layers`` into encoder/predictor/decoder depths.

    ``ratio`` is the requested encoder:predictor:decoder proportion.  The
    remainder is assigned to the predictor (the tower that runs at concept
    resolution and is therefore the cheapest per layer), so the three depths
    always sum back to ``num_layers``.
    """

    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if len(ratio) != 3 or min(ratio) <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")
    if num_layers < sum(ratio):
        raise ValueError(f"num_layers ({num_layers}) is too small for ratio {ratio}")
    total = sum(ratio)
    encoder = num_layers * ratio[0] // total
    decoder = num_layers * ratio[2] // total
    predictor = num_layers - encoder - decoder
    return encoder, predictor, decoder


def stack_layer_types(depth: int) -> list[Literal["full_attention", "linear_attention"]]:
    """Restart the three-linear/one-full hybrid schedule inside each tower."""

    return ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(depth)]


class ConceptLMQwen35MoEConfig(Qwen3_5_VLTextMoE35BA3BConfig):
    """Qwen3.5 MoE/KDA with explicit encoder, predictor and decoder depths.

    Saved JSON reconstructs the tower depths and attention configuration; read-only computed fields are rebuilt. HF
    conversion and generation are unavailable until the three-tower checkpoint format is supported.
    """

    model_type: str = "conceptlm_qwen35_moe"
    compile_cfg: Literal[False] = False
    lm_loss_cfg: CELossConfig = CELossConfig()
    linear_attention: KDAConfig = KDAConfig(num_heads=32, head_dim=128, rms_norm_eps=1e-6)
    concept_encoder_layers: int = Field(default=10, gt=0)
    concept_predictor_layers: int = Field(default=20, gt=0)
    concept_decoder_layers: int = Field(default=10, gt=0)
    concept_chunk_size: int = Field(default=4, gt=0)
    concept_chunk_merge_method: ChunkMergeMethod = "meanpooling"
    concept_csa_overlap: bool = True
    concept_fuse_prediction_heads: bool = False
    concept_batch_towers: bool = False
    concept_shift_feature: bool = True
    concept_codebook_size: int = Field(default=128, gt=0)
    concept_num_codebooks: int = Field(default=32, gt=0)
    concept_commitment_cost: float = Field(default=0.25, ge=0)
    concept_merge_mode: Literal["raw_logits", "softmax", "hard_top1"] = "raw_logits"
    concept_detach_hlm_target: bool = True
    concept_vq_loss_weight: float = Field(default=1.0, ge=0)
    concept_hlm_loss_weight: float = Field(default=1.0, ge=0)

    @property
    def uses_concept_vq(self) -> bool:
        """Report whether the predictor uses the quantizer.

        Returns:
            bool: True for topologies that decode through the codebooks and train with VQ and HLM.
        """
        return True

    @computed_field
    def layers_type(self) -> list[Literal["full_attention", "linear_attention"]]:
        return (
            stack_layer_types(self.concept_encoder_layers)
            + stack_layer_types(self.concept_predictor_layers)
            + stack_layer_types(self.concept_decoder_layers)
        )

    @model_validator(mode="before")
    @classmethod
    def _read_saved_topology(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Trainer JSON includes read-only views such as layers_type. Tower
            # depths and the attention configs remain the authoritative inputs.
            data = {name: value for name, value in data.items() if name not in cls.model_computed_fields}
        return data

    @model_validator(mode="after")
    def _check_concept_contract(self) -> Self:
        if (
            self.concept_encoder_layers + self.concept_predictor_layers + self.concept_decoder_layers
            != self.num_hidden_layers
        ):
            raise ValueError("NCP tower depths must sum to num_hidden_layers")
        if self.uses_concept_vq and self.hidden_size % self.concept_num_codebooks:
            raise ValueError("hidden_size must be divisible by concept_num_codebooks")
        if self.ep_size != 1 or self.expert_tp_size != 1:
            raise ValueError("NCP currently requires ep_size=expert_tp_size=1")
        if self.mtp_config is not None:
            raise ValueError("NCP does not support MTP")
        if self.generate_config is not None:
            raise ValueError("NCP does not support generation")
        if not isinstance(self.lm_loss_cfg, CELossConfig):
            raise ValueError("NCP requires the language-model cross-entropy loss")
        if self.lm_loss_cfg.loss_reduction != "token":
            raise ValueError("NCP VQ/HLM losses require token loss reduction")
        return self

    @classmethod
    def from_hf(cls, hf_path: str | Path) -> Self:
        raise NotImplementedError("NCP HuggingFace conversion is unsupported; use a matching XTuner DCP checkpoint")

    def save_hf(self, hf_path: str | Path):
        raise NotImplementedError(
            "NCP HuggingFace conversion is unsupported; save the topology config and XTuner DCP checkpoint"
        )

    def build(self) -> "ConceptLMQwen35MoE":
        return ConceptLMQwen35MoE(self)


@dataclass
class _NcpForwardState:
    """One sequence's metadata and live tensors through the three tower
    phases."""

    seq_ctx: SequenceContext
    aux_loss: AuxLossContext
    hidden_states: Tensor
    position_embeddings: tuple[Tensor, Tensor]
    output: dict
    keep_router: bool
    balancing_ctx: BalancingLossContext | None
    z_ctx: ZLossContext | None
    lm_ctx: LMHeadLossContext | None
    doc_lengths: list[int]
    valid_tokens: Tensor
    valid_concepts: Tensor
    token_nonpad_indices: Tensor
    token_non_pad: int
    token_global: Tensor | None
    token_world_size: int
    encoder_hidden: Tensor = field(init=False)
    concept_hidden: Tensor = field(init=False)
    concept_lengths: list[int] = field(init=False)
    concept_ctx: SequenceContext = field(init=False)
    concept_position_embeddings: tuple[Tensor, Tensor] = field(init=False)
    concept_nonpad_indices: Tensor = field(init=False)
    concept_non_pad: int = field(init=False)
    concept_global: Tensor | None = field(init=False)
    concept_world_size: int = field(init=False)
    vq_input: Tensor = field(init=False)
    hlm_target: Tensor = field(init=False)
    vq_vectors: Tensor = field(init=False)
    predicted: Tensor = field(init=False)


class ConceptLMQwen35MoE(Qwen3_5_VLTextMoE):
    """Three ordinary towers with shared packed-sequence, VQ and loss
    modules."""

    config: ConceptLMQwen35MoEConfig
    supports_input_ngram = False
    state_type: type[_NcpForwardState] = _NcpForwardState

    def __init__(self, config: ConceptLMQwen35MoEConfig):
        config._check_concept_contract()
        super().__init__(config)

    @override
    def _configure_model_specific_layers(self) -> None:
        self._configure_concept_modules()

    def _configure_concept_modules(self) -> None:
        config = self.config
        self.concept_chunk_merger = ConceptChunkMerger(
            config.hidden_size,
            config.concept_chunk_size,
            config.concept_chunk_merge_method,
            csa_overlap=config.concept_csa_overlap,
        )
        if not config.uses_concept_vq:
            return
        self.prediction_heads = nn.ModuleList(
            [
                build_linear(config.hidden_size, config.concept_codebook_size, bias=True, float8_cfg=config.float8_cfg)
                for _ in range(config.concept_num_codebooks)
            ]
        )
        self.concept_hlm_target_norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=False
        )
        self.concept_vq_pred_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=False)
        self._configure_decoder_fusion()
        self.concept_quantizer = ConceptQuantizer(
            config.hidden_size,
            config.concept_num_codebooks,
            config.concept_codebook_size,
            config.concept_commitment_cost,
        )

    def _configure_decoder_fusion(self) -> None:
        config = self.config
        self.concept_vq_input_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=False)
        self.decoder_fusion_encoder_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.decoder_fusion_repeated_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.decoder_fusion_repeated_alpha = nn.Parameter(torch.ones(1))

    def init_extra_weights(self) -> set[str]:
        init_params(self.decoder_fusion_repeated_alpha, nn.init.ones_)
        return {"decoder_fusion_repeated_alpha"}

    def _prediction_logits(self, hidden_states: Tensor) -> Tensor:
        """Optionally fuse ordinary projections without replacing their
        parameters.

        Custom/float8 forwards and modules with hooks retain their normal calls. The registered head modules and
        checkpoint/optimizer keys stay unchanged.
        """
        heads = list(self.prediction_heads)
        fuse = self.config.concept_fuse_prediction_heads and all(
            type(head) in (nn.Linear, _Linear)
            and not head._forward_hooks
            and not head._forward_pre_hooks
            and not head._backward_hooks
            and not head._backward_pre_hooks
            and head.bias is not None
            for head in heads
        )
        if not fuse:
            return torch.stack([head(hidden_states) for head in heads], dim=2)
        linears = cast(list[nn.Linear], heads)
        weights, biases = [], []
        for head in linears:
            weights.append(head.weight.to_local() if isinstance(head.weight, DTensor) else head.weight)
            bias = head.bias
            assert bias is not None
            biases.append(bias.to_local() if isinstance(bias, DTensor) else bias)
        projected = F.linear(hidden_states, torch.cat(weights), torch.cat(biases))
        return projected.unflatten(-1, (len(linears), linears[0].out_features))

    @override
    def fully_shard(self, fsdp_config: FSDPConfig) -> Self:
        if fsdp_config.tp_size != 1 or fsdp_config.ep_size != 1:
            raise ValueError("NCP currently requires tensor and expert parallel size 1")
        if fsdp_config.torch_compile:
            raise ValueError("NCP currently requires eager execution; set torch_compile=False")
        # All new modules are registered before MoE initializes its load specs.
        # Leave them in MoE's root group, which owns their full lifetime in forward.
        return super().fully_shard(fsdp_config)

    def from_hf(self, hf_path: str | Path, strict: bool = True) -> tuple:
        raise NotImplementedError("NCP HuggingFace conversion is unsupported; use a matching XTuner DCP checkpoint")

    def set_hf(self, hf_path: str | Path):
        raise NotImplementedError("NCP HuggingFace conversion is unsupported; use a matching XTuner DCP checkpoint")

    def save_hf(self, *args, **kwargs):
        raise NotImplementedError("NCP HuggingFace conversion is unsupported; save an XTuner DCP checkpoint")

    def async_save_hf(self, *args, **kwargs):
        raise NotImplementedError("NCP HuggingFace conversion is unsupported; save an XTuner DCP checkpoint")

    def generate(self, *args, **kwargs):
        raise NotImplementedError("NCP generation is unsupported")

    @property
    def encoder_indices(self) -> range:
        return range(self.config.concept_encoder_layers)

    @property
    def predictor_indices(self) -> range:
        start = self.config.concept_encoder_layers
        return range(start, start + self.config.concept_predictor_layers)

    @property
    def decoder_indices(self) -> range:
        start = self.config.concept_encoder_layers + self.config.concept_predictor_layers
        return range(start, self.config.num_hidden_layers)

    @property
    def _pack_towers_enabled(self) -> bool:
        return False

    @property
    def _pack_lm_head_enabled(self) -> bool:
        return False

    def _prepare_input_hidden(self, hidden: Tensor) -> Tensor:
        return hidden

    def _observe_hidden(self, hidden: Tensor) -> Tensor:
        return hidden

    def _prepare_lm_hidden(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden)

    def _pool_concepts(self, state: _NcpForwardState) -> None:
        state.encoder_hidden = state.hidden_states
        chunked, state.concept_lengths = self.concept_chunk_merger(state.encoder_hidden, state.doc_lengths)
        state.hidden_states = chunked.clone()
        state.concept_hidden = chunked

    def _prepare_vq_input(self, concepts: Tensor, target: Tensor) -> Tensor:
        return self.concept_vq_input_norm(concepts.detach())

    def _run_layer_slice(
        self,
        layer_indices: range,
        states: list[_NcpForwardState],
        *,
        concept: bool = False,
        carry_aux: bool = False,
        batched: bool = False,
    ) -> None:
        """Run layers once per tower while keeping each sequence's auxiliary
        contexts.

        Predictor z-loss travels on the encoder skip, including hard-top1 decoding. The list API shares layer
        materialization, never attention sequence boundaries.
        """
        batched = batched and len(states) > 1
        # Carry the objective mask through list/packed execution and checkpoint replay.
        # Existing host-side counts preserve the all-valid fast path without a new GPU sync.
        contexts = [
            (state.concept_ctx if concept else state.seq_ctx).copy(
                router_valid_token_mask=(
                    None
                    if (state.concept_non_pad if concept else state.token_non_pad) == state.hidden_states.shape[1]
                    else (state.valid_concepts if concept else state.valid_tokens)
                )
            )
            for state in states
        ]
        positions = [state.concept_position_embeddings if concept else state.position_embeddings for state in states]
        context: SequenceContext | list[SequenceContext] = contexts if batched else contexts[0]
        rope = positions if batched else positions[0]
        lengths: list[int] = []
        packed_hidden: Tensor | None = None
        if (
            batched
            and self._pack_towers_enabled
            and all(state.z_ctx is None for state in states)
            and all(
                ctx.sequence_parallel_mesh is None and ctx.rollout_routed_experts is None and ctx.num_padding == 0
                for ctx in contexts
            )
        ):
            context = SequenceContext.cat(contexts)
            rope = (torch.cat([r[0] for r in positions], dim=-2), torch.cat([r[1] for r in positions], dim=-2))
            lengths = [state.hidden_states.shape[1] for state in states]
            packed_hidden = torch.cat([state.hidden_states for state in states], dim=1)
        for layer_idx in layer_indices:
            if packed_hidden is None:
                hidden = [state.hidden_states for state in states] if batched else states[0].hidden_states
            else:
                hidden = packed_hidden
            results: Any = self._call_decoder_layer(
                decoder_layer=self.layers[str(layer_idx)],
                layer_idx=layer_idx,
                hidden_states=hidden,
                position_embeddings=rope,
                seq_ctx=context,
                previous_layer_results=None,
            )
            if packed_hidden is not None:
                # The next layer consumes the packed tensor directly. The per-sequence
                # views below preserve the original loss masks and expert-count bookkeeping.
                packed_output = cast(MoEDecoderLayerOutput, results)
                packed_hidden = packed_output["hidden_states"]
                results = {
                    key: value.split(lengths, dim=1 if key == "hidden_states" else 0)
                    for key, value in cast(dict[str, Tensor], packed_output).items()
                }
            for index, state in enumerate(states):
                result: Any = results
                if batched:
                    result = (
                        {key: value[index] for key, value in cast(dict[str, list[Tensor]], results).items()}
                        if isinstance(results, dict)
                        else results[index]
                    )
                if layer_idx < self.config.first_k_dense_replace:
                    if isinstance(result, Tensor):
                        state.hidden_states = result
                    elif isinstance(result, tuple):
                        state.hidden_states = result[0]
                    else:
                        state.hidden_states = cast(DenseDecoderLayerOutput, result)["hidden_states"]
                else:
                    if not isinstance(result, dict):
                        raise TypeError("An NCP MoE layer must return its routing result dictionary")
                    moe_result = cast(MoEDecoderLayerOutput, result)
                    state.hidden_states = moe_result["hidden_states"]
                    router_logits = moe_result["router_logits"]
                    router_weights = moe_result["router_weights"]
                    if state.keep_router:
                        state.output["router_logits"][f"layer{layer_idx}"] = self._maybe_offload_router(
                            router_logits.detach()
                        )
                        state.output["router_weights"][f"layer{layer_idx}"] = self._maybe_offload_router(
                            router_weights.detach()
                        )
                    nonpad = state.concept_nonpad_indices if concept else state.token_nonpad_indices
                    # Auxiliary contexts consume probabilities and logits independently.
                    # The CE-only path needs just the actual expert assignments.
                    if state.balancing_ctx is not None:
                        router_weights = router_weights.index_select(0, nonpad).contiguous().float()
                    if state.z_ctx is not None:
                        router_logits = router_logits.index_select(0, nonpad).contiguous().float()
                    experts = moe_result["router_topk_ids"]
                    if nonpad.numel() != experts.shape[0]:
                        experts = experts.index_select(0, nonpad).contiguous()
                    accumulated = state.aux_loss.accumulate(
                        selected_router_weights=router_weights,
                        selected_router_logits=router_logits,
                        selected_experts=experts,
                        hidden_states=state.encoder_hidden if carry_aux else state.hidden_states,
                        balancing_ctx=state.balancing_ctx,
                        z_ctx=state.z_ctx,
                        num_tokens_local=state.concept_non_pad if concept else state.token_non_pad,
                        num_tokens_global=state.concept_global if concept else state.token_global,
                        world_size=state.concept_world_size if concept else state.token_world_size,
                    )
                    if carry_aux:
                        state.encoder_hidden = accumulated
                    else:
                        state.hidden_states = accumulated
                if self.config.return_hidden_states:
                    observed = self._observe_hidden(state.hidden_states)
                    state.output["hidden_states"].append(observed)

    @override
    def forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: MoELossContextDict | list[MoELossContextDict] | None,
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        if isinstance(seq_ctx, SequenceContext):
            if isinstance(loss_ctx, list):
                raise ValueError("a single sequence requires a single loss context")
            return self._forward(seq_ctx, loss_ctx, return_router_logits)
        if not seq_ctx or not isinstance(loss_ctx, list) or len(seq_ctx) != len(loss_ctx):
            raise ValueError("seq_ctx and loss_ctx must be nonempty lists of equal length")
        if self.config.return_hidden_states:
            raise NotImplementedError("return_hidden_states is unsupported for intra-layer micro-batches")
        first_positions = seq_ctx[0].position_ids
        if first_positions is None or any(
            ctx.position_ids is None or ctx.position_ids.shape[-1] != first_positions.shape[-1] for ctx in seq_ctx
        ):
            raise ValueError("intra-layer micro-batches must have the same sequence length")
        if self.config.concept_batch_towers:
            outputs = self._forward_many(seq_ctx, loss_ctx, return_router_logits, batched=True)
        else:
            outputs = [
                self._forward(ctx, losses, return_router_logits) for ctx, losses in zip(seq_ctx, loss_ctx, strict=True)
            ]
        extra_info = ModelForwardExtraLogInfo()
        for output in outputs:
            if output.extra_info:
                extra_info.append(output.extra_info)
        losses = [output.loss for output in outputs if output.loss is not None]
        if len(losses) != len(outputs):
            raise ValueError("NCP intra-layer micro-batches require a loss for every sequence")
        logits = [output.logits for output in outputs if output.logits is not None]
        if logits and len(logits) != len(outputs):
            raise ValueError("NCP intra-layer micro-batches must return consistent logits")
        balancing_losses = [output.balancing_loss for output in outputs if output.balancing_loss is not None]
        z_losses = [output.z_loss for output in outputs if output.z_loss is not None]
        result = MoEModelOutputs(
            loss=torch.stack([loss.sum() for loss in losses]).sum(),
            logits=torch.cat(logits, dim=0 if logits[0].ndim == 2 else 1) if logits else None,
            extra_info=extra_info,
            tokens_per_expert_global=torch.stack([output.tokens_per_expert_global for output in outputs]).sum(dim=0),
            balancing_loss=torch.stack(balancing_losses).sum() if balancing_losses else None,
            z_loss=torch.stack(z_losses).sum() if z_losses else None,
        )
        router_logits = [output.router_logits for output in outputs if output.router_logits is not None]
        if router_logits:
            result.router_logits = {
                name: torch.stack([value[name].squeeze(0) for value in router_logits], dim=0).unsqueeze(0)
                for name in router_logits[0]
            }
        router_weights = [output.router_weights for output in outputs if output.router_weights is not None]
        if router_weights:
            result.router_weights = {
                name: torch.stack([value[name].squeeze(0) for value in router_weights], dim=0).unsqueeze(0)
                for name in router_weights[0]
            }
        return result

    @override
    def post_micro_batch_forward(self, batch_outputs: Sequence[MoEModelOutputs]) -> MoEBatchForwardInfo:
        info = super().post_micro_batch_forward(batch_outputs)
        if not self.config.uses_concept_vq:
            return info
        logs = info["logs_info"]
        if logs is None:
            raise RuntimeError("NCP training requires batch loss logs")
        for key in ("ncp_lm_head_loss", "ncp_vq_loss", "ncp_hlm_loss"):
            components = []
            for output in batch_outputs:
                if output.extra_info is None:
                    raise RuntimeError("NCP training requires component loss logs")
                component = output.extra_info[key]
                if not isinstance(component, Tensor):
                    raise TypeError("NCP component loss logs must be tensors")
                components.append(component.detach().float().sum())
            logs[f"reduced_{key}"] = torch.stack(components).sum().item()
        return info

    def _forward(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: MoELossContextDict | None,
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        return self._forward_many([seq_ctx], [loss_ctx], return_router_logits, batched=False)[0]

    def _forward_many(
        self,
        seq_contexts: list[SequenceContext],
        loss_contexts: Sequence[MoELossContextDict | None],
        return_router_logits: bool,
        *,
        batched: bool,
    ) -> list[MoEModelOutputs]:
        states = [
            self._prepare_sequence(ctx, losses, return_router_logits)
            for ctx, losses in zip(seq_contexts, loss_contexts, strict=True)
        ]
        self._run_layer_slice(self.encoder_indices, states, batched=batched)
        self._prepare_concepts(states, batched=batched)
        self._run_layer_slice(self.predictor_indices, states, concept=True, carry_aux=True, batched=batched)
        self._prepare_decoder(states, batched=batched)
        self._run_layer_slice(self.decoder_indices, states, batched=batched)
        if batched and len(states) > 1 and self._pack_lm_head_enabled:
            lm_contexts = [state.lm_ctx for state in states]
            if all(
                type(ctx) is LMHeadLossContext
                and ctx.loss_cfg == self.config.lm_loss_cfg
                and ctx.loss_cfg.mode == "chunk"
                and ctx.loss_cfg.loss_reduction == "token"
                and not state.keep_router
                and state.balancing_ctx is None
                and state.z_ctx is None
                for state, ctx in zip(states, lm_contexts, strict=True)
            ):
                # The per-token weights were calibrated over the entire optimizer step.
                # The chunked head can consume them in one call after output preparation.
                hidden = self._prepare_lm_hidden(torch.cat([state.hidden_states for state in states], dim=1))
                lm_ctx = LMHeadLossContext.cat(cast(list[LMHeadLossContext], lm_contexts))
                loss, (logits, extra) = self.lm_head(hidden, lm_ctx)
                if self.config.uses_concept_vq:
                    loss, extra = self._add_concept_losses(states, loss, extra)
                counts = [
                    state.aux_loss.finalize(balancing_ctx=None, z_ctx=None, non_pad_token=state.token_non_pad)[2]
                    for state in states
                ]
                return [
                    MoEModelOutputs(
                        loss=loss, logits=logits, extra_info=extra, tokens_per_expert_global=torch.stack(counts).sum(0)
                    )
                ]
        return [self._finish_sequence(state) for state in states]

    def _prepare_sequence(
        self, seq_ctx: SequenceContext, loss_ctx: MoELossContextDict | None, return_router_logits: bool
    ) -> _NcpForwardState:
        config = self.config
        chunk_size = config.concept_chunk_size
        doc_lengths = validate_concept_documents(seq_ctx, chunk_size)
        input_ids = seq_ctx.input_ids
        position_ids = seq_ctx.position_ids
        if self.longcat_ngram is not None:
            hidden_states = self.embed_main_input(seq_ctx)
        elif input_ids is not None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            assert seq_ctx.inputs_embeds is not None, "inputs_embeds should not be None when input_ids is None"
            hidden_states = seq_ctx.inputs_embeds.clone()

        assert position_ids is not None
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_states = self._prepare_input_hidden(hidden_states)

        output: dict = {}
        if config.return_hidden_states:
            output["hidden_states"] = []
        keep_router = config.return_router_results or return_router_logits
        if keep_router:
            output["router_logits"] = {}
            output["router_weights"] = {}
        else:
            output["router_logits"] = None
            output["router_weights"] = None

        self._mark_dynamic(seq_ctx)
        balancing_ctx, z_ctx = self._extract_aux_loss_ctx(loss_ctx)
        balancing_ctx = cast(BalancingLossContext | None, balancing_ctx)
        z_ctx = cast(ZLossContext | None, z_ctx)

        lm_ctx = cast(LMHeadLossContext, loss_ctx["lm"]) if loss_ctx is not None else None
        shifted_labels = getattr(lm_ctx.loss_kwargs, "shifted_labels", None) if lm_ctx is not None else None
        if lm_ctx is not None and shifted_labels is None:
            raise ValueError("ConceptLM requires shifted_labels in the LM loss context")
        if lm_ctx is not None and lm_ctx.loss_cfg.loss_reduction != "token":
            raise ValueError("NCP MoE VQ/HLM losses require token loss reduction")
        valid_tokens = token_valid_mask(
            seq_ctx, shifted_labels, lm_ctx.loss_cfg.ignore_idx if lm_ctx is not None else -100
        )
        valid_concepts = concept_valid_mask(
            valid_tokens, chunk_size, allow_partial=config.concept_chunk_merge_method == "meanpooling"
        )

        # Token-resolution bookkeeping for the encoder / decoder stacks.
        token_nonpad_indices = torch.nonzero(valid_tokens, as_tuple=True)[1]
        token_non_pad = token_nonpad_indices.numel()
        token_global, token_world_size = self._z_loss_dist_token_count(z_ctx, token_non_pad, valid_tokens.device)

        return self.state_type(
            seq_ctx=seq_ctx,
            aux_loss=AuxLossContext(self.aux_loss.loss_cfg),
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            output=output,
            keep_router=keep_router,
            balancing_ctx=balancing_ctx,
            z_ctx=z_ctx,
            lm_ctx=lm_ctx,
            doc_lengths=doc_lengths,
            valid_tokens=valid_tokens,
            valid_concepts=valid_concepts,
            token_nonpad_indices=token_nonpad_indices,
            token_non_pad=token_non_pad,
            token_global=token_global,
            token_world_size=token_world_size,
        )

    def _prepare_concepts(self, states: list[_NcpForwardState], *, batched: bool) -> None:
        chunk_size = self.config.concept_chunk_size
        for state in states:
            self._pool_concepts(state)
            state.concept_ctx = build_concept_context(
                state.concept_hidden, state.concept_lengths, chunk_size, state.seq_ctx.position_ids
            )
            self._mark_dynamic(state.concept_ctx)
            state.concept_position_embeddings = self.rotary_emb(state.concept_hidden, state.concept_ctx.position_ids)
            state.concept_nonpad_indices = torch.nonzero(state.valid_concepts, as_tuple=True)[1]
            state.concept_non_pad = state.concept_nonpad_indices.numel()
            state.concept_global, state.concept_world_size = self._z_loss_dist_token_count(
                state.z_ctx, state.concept_non_pad, state.valid_concepts.device
            )
        if not self.config.uses_concept_vq:
            return
        # Group pointwise operations only. Pooling and successor masks are document-local.
        groups = [states] if batched else [[state] for state in states]
        for group in groups:
            sources = [self._concept_target_source(state) for state in group]
            lengths = [source.shape[1] for source in sources]
            concepts = torch.cat(sources, dim=1) if len(group) > 1 else sources[0]
            hlm_target = self.concept_hlm_target_norm(concepts)
            vq_input = self._prepare_vq_input(concepts, hlm_target)
            vq_vectors, _ = cast(
                tuple[Tensor, Tensor], self.concept_quantizer(vq_input.transpose(0, 1), quantize_only=True)
            )
            for state, inputs, targets, vectors in zip(
                group,
                vq_input.split(lengths, dim=1),
                hlm_target.split(lengths, dim=1),
                vq_vectors.split(lengths, dim=0),
                strict=True,
            ):
                state.vq_input, state.hlm_target, state.vq_vectors = inputs, targets, vectors

    def _concept_target_source(self, state: _NcpForwardState) -> Tensor:
        if self.config.concept_chunk_merge_method == "meanpooling":
            target, _ = merge_chunks(
                state.encoder_hidden,
                state.doc_lengths,
                self.config.concept_chunk_size,
                valid_tokens=state.valid_tokens,
            )
            return target
        return state.concept_hidden

    def _decode_concepts(self, hidden: Tensor) -> Tensor:
        logits = self._prediction_logits(hidden)
        decoded = self.concept_quantizer.decode_logits(logits.transpose(0, 1), mode=self.config.concept_merge_mode)
        return decoded.transpose(0, 1).to(dtype=hidden.dtype)

    def _prepare_decoder(self, states: list[_NcpForwardState], *, batched: bool) -> None:
        config = self.config
        groups = [states] if batched else [[state] for state in states]
        for group in groups:
            lengths = [state.hidden_states.shape[1] for state in group]
            hidden = (
                torch.cat([state.hidden_states for state in group], dim=1)
                if len(group) > 1
                else group[0].hidden_states
            )
            decoder_concepts = self._decode_concepts(hidden)
            expanded = []
            for state, concepts in zip(group, decoder_concepts.split(lengths, dim=1), strict=True):
                state.predicted = concepts
                expanded.append(
                    expand_concepts(
                        concepts,
                        state.doc_lengths,
                        state.concept_lengths,
                        config.concept_chunk_size,
                        config.concept_shift_feature,
                    )
                )
            token_lengths = [state.encoder_hidden.shape[1] for state in group]
            encoder = (
                torch.cat([state.encoder_hidden for state in group], dim=1)
                if len(group) > 1
                else group[0].encoder_hidden
            )
            repeated = torch.cat(expanded, dim=1) if len(group) > 1 else expanded[0]
            decoder_input = self.decoder_fusion_encoder_norm(encoder) + (
                self.decoder_fusion_repeated_alpha.to(dtype=encoder.dtype)
                * self.decoder_fusion_repeated_norm(repeated.to(dtype=encoder.dtype))
            )
            for state, hidden in zip(group, decoder_input.split(token_lengths, dim=1), strict=True):
                state.hidden_states = hidden

    def _finish_sequence(self, state: _NcpForwardState) -> MoEModelOutputs:
        output = state.output
        lm_ctx = state.lm_ctx
        balancing_ctx = state.balancing_ctx
        z_ctx = state.z_ctx
        token_non_pad = state.token_non_pad
        keep_router = state.keep_router
        hidden_states = self._prepare_lm_hidden(state.hidden_states)

        # Compute loss
        lm_loss, (logits, extra_info) = self.lm_head(hidden_states, lm_ctx)  # type: ignore[call-overload]
        output["logits"] = logits
        if lm_ctx is not None and self.config.uses_concept_vq:
            if lm_loss is None:
                raise RuntimeError("NCP training requires a language-model loss")
            lm_loss, extra_info = self._add_concept_losses([state], lm_loss, extra_info)
        output["loss"] = lm_loss
        output["extra_info"] = extra_info

        balancing_loss, z_loss, tokens_per_expert_global = state.aux_loss.finalize(
            balancing_ctx=balancing_ctx,
            z_ctx=z_ctx,
            non_pad_token=token_non_pad,
        )
        if balancing_loss is not None:
            output["balancing_loss"] = balancing_loss
        if z_loss is not None:
            output["z_loss"] = z_loss
        output["tokens_per_expert_global"] = tokens_per_expert_global

        if keep_router:
            for key in ("router_logits", "router_weights"):
                output[key] = {name: value.detach().unsqueeze(0) for name, value in output[key].items()}

        return MoEModelOutputs(**output)

    def _add_concept_losses(
        self, states: list[_NcpForwardState], lm_loss: Tensor, extra_info: dict[str, Any]
    ) -> tuple[Tensor, ModelForwardExtraLogInfo]:
        config = self.config
        vq_total = lm_loss.new_zeros(())
        hlm_total = lm_loss.new_zeros(())
        for state in states:
            assert state.lm_ctx is not None
            loss_weight = state.lm_ctx.loss_kwargs.loss_weight
            if loss_weight is None:
                raise ValueError("ConceptLM requires globally calibrated LM loss weights")
            # Keep each sequence's CE calibration across ranks and gradient accumulation.
            token_weight = global_token_loss_weight(loss_weight, state.valid_tokens)
            vq, _ = vq_loss(
                state.vq_vectors,
                state.vq_input.transpose(0, 1),
                state.valid_concepts.transpose(0, 1),
                commitment_cost=config.concept_commitment_cost,
                chunk_size=config.concept_chunk_size,
                loss_weight=config.concept_vq_loss_weight,
                token_weight=token_weight,
            )
            hlm, _ = hlm_loss(
                [state.predicted],
                [state.hlm_target],
                [state.concept_lengths],
                [state.valid_concepts],
                self.concept_vq_pred_norm,
                detach_target=config.concept_detach_hlm_target,
                chunk_size=config.concept_chunk_size,
                loss_weight=config.concept_hlm_loss_weight,
                token_weight=token_weight,
            )
            vq_total = vq_total + vq
            hlm_total = hlm_total + hlm
        components = ModelForwardExtraLogInfo()
        if extra_info:
            components.append(extra_info)
        components["ncp_lm_head_loss"] = lm_loss.detach()
        components["ncp_vq_loss"] = vq_total.detach()
        components["ncp_hlm_loss"] = hlm_total.detach()
        return lm_loss + vq_total + hlm_total, components


__all__ = ["ConceptLMQwen35MoE", "ConceptLMQwen35MoEConfig", "ncp_depths"]
