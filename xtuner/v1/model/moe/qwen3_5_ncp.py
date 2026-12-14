"""Three MoE/GR stages with the existing document-aware NCP primitives.

All decoder layers remain in the native flat ModuleDict, so FSDP wrapping, activation recomputation and global-step QB
hooks are inherited unchanged. Only the sequence resolution and the stage-boundary GR reads change.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from pydantic import Field, computed_field, model_validator
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.nn.functional import all_reduce
from typing_extensions import Self

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossConfig, LMHeadLossContext
from xtuner.v1.model.moe.moe import MoE, MoEBatchForwardInfo, MoELossContextDict, MoEModelOutputs
from xtuner.v1.model.moe.ncp_stage import run_ncp_stage, run_ncp_stage_microbatch
from xtuner.v1.model.moe.qwen3_5_gr import Qwen3_5_GRMoE, Qwen3_5_GRMoEConfig
from xtuner.v1.model.utils import ModelForwardExtraLogInfo
from xtuner.v1.module import RMSNorm
from xtuner.v1.module.concept.quantizer import ConceptQuantizer
from xtuner.v1.module.concept.sequence import (
    build_concept_context,
    document_lengths,
    expand_concepts,
    merge_chunks,
    next_concept_mse,
)
from xtuner.v1.module.residual.gated_residual import GatedResidualBlock, GRConfig


if TYPE_CHECKING:
    from xtuner.v1.datasets.collator import ColateItem


class NCPAuxiliaryContext(TypedDict):
    denominator: torch.Tensor
    mask: torch.Tensor


class NCPLossContextDict(MoELossContextDict):
    ncp: NCPAuxiliaryContext


class StageRead(nn.Module):
    """Read a stage boundary with the same controller as the final GR read.

    Args:
        hidden_size (int): Hidden width.
        config (GRConfig): Unchanged GR settings.
    """

    def __init__(self, hidden_size: int, config: GRConfig) -> None:
        super().__init__()
        self.final_gr = GatedResidualBlock(hidden_size, config, use_combine=False)

    def forward(self, branches: torch.Tensor) -> torch.Tensor:
        """Read residual branches into one hidden stream.

        Args:
            branches (Tensor): Residual states with trailing shape [branches, H].

        Returns:
            Tensor: Single-stream hidden states.
        """
        return self.final_gr(branches)


def _stack_router_observations(values: list[torch.Tensor]) -> torch.Tensor:
    """Stack microbatch observations, marking absent concept positions as
    NaN."""
    if all(value.shape == values[0].shape for value in values):
        return torch.stack(values).unsqueeze(0)
    max_tokens = max(value.shape[0] for value in values)
    return torch.stack(
        [F.pad(value, (0, 0, 0, max_tokens - value.shape[0]), value=float("nan")) for value in values]
    ).unsqueeze(0)


def calibrated_auxiliary(
    vq_numerator: torch.Tensor,
    hlm_numerator: torch.Tensor,
    denominator: torch.Tensor,
    chunk_size: int,
    vq_weight: float,
    hlm_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same differentiable WORLD-sum calibration as native token CE.

    Args:
        vq_numerator (Tensor): Local sum of valid VQ losses.
        hlm_numerator (Tensor): Local sum of valid next-concept errors.
        denominator (Tensor): Valid LM targets over all microbatches and ranks.
        chunk_size (int): Tokens per concept.
        vq_weight (float): VQ coefficient.
        hlm_weight (float): HLM coefficient.

    Returns:
        tuple[Tensor, Tensor]: Global microbatch contributions to VQ and HLM.
    """
    losses = torch.stack((vq_weight * vq_numerator, hlm_weight * hlm_numerator)) * chunk_size / denominator
    if dist.is_initialized():
        losses = all_reduce(losses, group=dist.group.WORLD)
    return losses[0], losses[1]


class Qwen3_5_NCPMoE(Qwen3_5_GRMoE):
    """GR layers composed as encoder, concept predictor and decoder."""

    config: "Qwen3_5_NCPMoEConfig"
    supports_input_ngram = True

    def ncp_layer_kwargs(self, index: int) -> dict[str, Any]:
        """Return explicit cross-layer inputs; ordinary NCP has none."""
        return {}

    def to_hf_key_list(self, key: str) -> list[str]:
        # This from-scratch composite is not an HF Qwen checkpoint architecture.
        return [key]

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        """Read the native tensors written under NCP's identity checkpoint
        keys.

        Unlike HF Qwen's gate_up_proj, NCP fused experts are already 2D. Flattening them again would destroy the
        canonical expert matrix shape.
        """
        return loaded_tensor

    # Match MoE's typed loss API. BaseModel still declares invariant untyped
    # dict lists; retain MoE's narrow override exception until that API is unified.
    def build_loss_ctx_batch(  # type: ignore[override]
        self,
        data_batch: list["ColateItem"],  # type: ignore[override]
        sp_mesh: DeviceMesh | None = None,
    ) -> list[MoELossContextDict]:
        """Add one shared global denominator to the native LM contexts.

        Args:
            data_batch (list[dict]): All microbatches in this training step.
            sp_mesh (Any): Native sequence-parallel mesh; QB requires SP=1.

        Returns:
            list[dict]: Native contexts plus NCP masks and normalization.
        """
        contexts = super().build_loss_ctx_batch(data_batch, sp_mesh)
        lm_contexts = [cast(LMHeadLossContext, ctx["lm"]) for ctx in contexts]
        masks = [ctx.loss_kwargs.shifted_labels.ne(ctx.loss_cfg.ignore_idx) for ctx in lm_contexts]
        denominator = torch.stack([mask.sum().float() for mask in masks]).sum()
        if dist.is_initialized():
            dist.all_reduce(denominator)
        if denominator.item() <= 0:
            raise ValueError("NCP global batch has no valid targets")
        for ctx, mask in zip(contexts, masks, strict=True):
            cast(NCPLossContextDict, ctx)["ncp"] = {"denominator": denominator, "mask": mask}
        return contexts

    def post_micro_batch_forward(self, batch_outputs: Sequence[MoEModelOutputs]) -> MoEBatchForwardInfo:
        """Sum globally reduced component metrics over the step's microbatches.

        Args:
            batch_outputs (Sequence[MoEModelOutputs]): Completed microbatch outputs.

        Returns:
            MoEBatchForwardInfo: Native logs with the NCP loss breakdown.
        """
        info = super().post_micro_batch_forward(batch_outputs)
        # LMHeadLossContext.forward and calibrated_auxiliary already WORLD-sum
        # these components. Only sum microbatches here; another rank average
        # would reduce identical global values and add redundant collectives.
        for key in ("ncp_lm_loss", "ncp_vq_loss", "ncp_hlm_loss"):
            components = []
            for output in batch_outputs:
                if output.extra_info is None:
                    raise RuntimeError("NCP training requires component loss logs")
                component = output.extra_info[key]
                if not isinstance(component, torch.Tensor):
                    raise TypeError("NCP component loss logs must be tensors")
                components.append(component.detach().float().sum())
            info["logs_info"][f"reduced_{key}"] = torch.stack(components).sum().item()
        return info

    def _configure_model_specific_layers(self) -> None:
        super()._configure_model_specific_layers()
        cfg = self.config
        self.stage_reads = nn.ModuleDict(
            {name: StageRead(cfg.hidden_size, cfg.gr_config) for name in ("encoder", "predictor")}
        )
        self.prediction_heads = nn.ModuleList(
            [
                nn.Linear(cfg.hidden_size, cfg.concept_codebook_size, bias=True)
                for _ in range(cfg.concept_num_codebooks)
            ]
        )
        self.concept_vq_input_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, type=cfg.rms_norm_type)
        self.concept_vq_pred_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, type=cfg.rms_norm_type)
        self.concept_quantizer = ConceptQuantizer(
            cfg.hidden_size, cfg.concept_num_codebooks, cfg.concept_codebook_size, cfg.concept_commitment_cost
        )

    def forward(
        self,
        seq_ctx: list[SequenceContext] | SequenceContext,
        loss_ctx: list[MoELossContextDict] | MoELossContextDict | None,
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        return cast(MoEModelOutputs, MoE.forward(self, seq_ctx, loss_ctx, return_router_logits))

    def _forward(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: MoELossContextDict | None,
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        cfg = self.config
        if seq_ctx.sequence_parallel_mesh is not None and seq_ctx.sequence_parallel_mesh.size() > 1:
            raise NotImplementedError("NCP concept pooling currently requires sequence parallel size 1")
        if seq_ctx.rollout_routed_experts is not None:
            raise NotImplementedError("NCP routing replay needs separate token and concept-resolution assignments")
        hidden = self.embed_main_input(seq_ctx)
        keep = cfg.return_router_results or return_router_logits
        output: dict[str, Any] = {"router_logits": {} if keep else None, "router_weights": {} if keep else None}
        if cfg.return_hidden_states:
            output["hidden_states"] = []
        lengths = document_lengths(seq_ctx)
        encoder_end = cfg.concept_encoder_layers
        predictor_end = encoder_end + cfg.concept_predictor_layers
        encoder = run_ncp_stage(self, hidden, seq_ctx, 0, encoder_end, self.stage_reads["encoder"], keep, output)
        concept, concept_lengths = merge_chunks(encoder, lengths, cfg.concept_chunk_size)
        concept_ctx = build_concept_context(concept, concept_lengths, cfg.concept_chunk_size)
        # Route only real concept positions; loss validity is handled separately.
        valid_concepts, _ = merge_chunks(seq_ctx.mask.unsqueeze(-1).float(), lengths, cfg.concept_chunk_size)
        # SequenceContext represents padding as a trailing count, not a writable
        # mask. Original token padding is also a contiguous tail.
        concept_ctx.num_padding = int(valid_concepts.squeeze(-1).eq(0).sum().item())
        predicted_hidden = run_ncp_stage(
            self, concept, concept_ctx, encoder_end, predictor_end, self.stage_reads["predictor"], keep, output
        )
        logits = torch.stack([head(predicted_hidden) for head in self.prediction_heads], dim=2)
        predicted = self.concept_quantizer.decode_logits(logits.transpose(0, 1), mode="raw_logits")
        predicted = predicted.transpose(0, 1).to(concept.dtype)
        expanded = expand_concepts(predicted, lengths, concept_lengths, cfg.concept_chunk_size, True)
        decoded = run_ncp_stage(
            self,
            encoder + expanded.to(encoder.dtype),
            seq_ctx,
            predictor_end,
            cfg.num_hidden_layers,
            self.final_gr,
            keep,
            output,
        )
        lm_context = cast(LMHeadLossContext, loss_ctx["lm"]) if loss_ctx is not None else None
        lm_loss, (lm_logits, extra) = self.lm_head(self.norm(decoded), lm_context)
        output.update(loss=lm_loss, logits=lm_logits, extra_info=extra)
        if loss_ctx is not None:
            if lm_loss is None:
                raise RuntimeError("NCP training requires a language-model loss")
            ctx = cast(NCPLossContextDict, loss_ctx)["ncp"]
            valid_loss, _ = merge_chunks(
                ctx["mask"].to(concept.device).unsqueeze(-1).float(), lengths, cfg.concept_chunk_size
            )
            valid_loss = valid_loss.squeeze(-1).gt(0)
            quantized = self.concept_quantizer(
                self.concept_vq_input_norm(concept.detach()).transpose(0, 1), valid_loss.transpose(0, 1)
            )
            target = F.rms_norm(concept, (cfg.hidden_size,), eps=cfg.rms_norm_eps).detach()
            hlm, _ = next_concept_mse(
                self.concept_vq_pred_norm(predicted), target, concept_lengths, valid_mask=valid_loss
            )
            vq_loss, hlm_loss = calibrated_auxiliary(
                quantized.numerator,
                hlm,
                ctx["denominator"],
                cfg.concept_chunk_size,
                cfg.concept_vq_loss_weight,
                cfg.concept_hlm_loss_weight,
            )
            output["loss"] = lm_loss + vq_loss + hlm_loss
            # The engine sums all top-level tensor fields containing "loss".
            # Keep this breakdown in logging metadata so the objective is counted once.
            components = ModelForwardExtraLogInfo()
            if extra:
                components.append(extra)
            components["ncp_lm_loss"] = lm_loss.detach()
            components["ncp_vq_loss"] = vq_loss.detach()
            components["ncp_hlm_loss"] = hlm_loss.detach()
            output["extra_info"] = components
        _, _, counts = self.aux_loss.finalize(balancing_ctx=None, z_ctx=None, non_pad_token=sum(lengths))
        output["tokens_per_expert_global"] = counts
        return MoEModelOutputs(**output)

    def _micro_batch_forward(
        self,
        seq_ctx_list: list[SequenceContext],
        loss_ctx_list: list[MoELossContextDict],
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        if self.config.return_hidden_states:
            raise NotImplementedError("NCP micro-batch hidden-state observations are not supported")
        if not seq_ctx_list or len(seq_ctx_list) != len(loss_ctx_list):
            raise ValueError("NCP micro-batch inputs must be nonempty and have matching lengths")
        if any(
            seq_ctx.sequence_parallel_mesh is not None and seq_ctx.sequence_parallel_mesh.size() > 1
            for seq_ctx in seq_ctx_list
        ):
            raise NotImplementedError("NCP concept pooling currently requires sequence parallel size 1")
        if any(seq_ctx.rollout_routed_experts is not None for seq_ctx in seq_ctx_list):
            raise NotImplementedError("NCP routing replay needs separate token and concept-resolution assignments")
        cfg = self.config
        keep = cfg.return_router_results or return_router_logits
        observations: list[dict[str, Any]] = [
            {"router_logits": {} if keep else None, "router_weights": {} if keep else None} for _ in seq_ctx_list
        ]
        hidden_list = [self.embed_main_input(seq_ctx) for seq_ctx in seq_ctx_list]
        lengths_list = [document_lengths(seq_ctx) for seq_ctx in seq_ctx_list]
        encoder_end = cfg.concept_encoder_layers
        predictor_end = encoder_end + cfg.concept_predictor_layers
        encoder_list = run_ncp_stage_microbatch(
            self, hidden_list, seq_ctx_list, 0, encoder_end, self.stage_reads["encoder"], keep, observations
        )

        concept_list = []
        concept_ctx_list = []
        concept_lengths_list = []
        for encoder, seq_ctx, lengths in zip(encoder_list, seq_ctx_list, lengths_list):
            concept, concept_lengths = merge_chunks(encoder, lengths, cfg.concept_chunk_size)
            concept_ctx = build_concept_context(concept, concept_lengths, cfg.concept_chunk_size)
            valid_concepts, _ = merge_chunks(seq_ctx.mask.unsqueeze(-1).float(), lengths, cfg.concept_chunk_size)
            concept_ctx.num_padding = int(valid_concepts.squeeze(-1).eq(0).sum().item())
            concept_list.append(concept)
            concept_ctx_list.append(concept_ctx)
            concept_lengths_list.append(concept_lengths)

        predicted_hidden_list = run_ncp_stage_microbatch(
            self,
            concept_list,
            concept_ctx_list,
            encoder_end,
            predictor_end,
            self.stage_reads["predictor"],
            keep,
            observations,
        )
        decoder_inputs = []
        predicted_list = []
        for encoder, predicted_hidden, concept, lengths, concept_lengths in zip(
            encoder_list, predicted_hidden_list, concept_list, lengths_list, concept_lengths_list
        ):
            logits = torch.stack([head(predicted_hidden) for head in self.prediction_heads], dim=2)
            predicted = self.concept_quantizer.decode_logits(logits.transpose(0, 1), mode="raw_logits")
            predicted = predicted.transpose(0, 1).to(concept.dtype)
            expanded = expand_concepts(predicted, lengths, concept_lengths, cfg.concept_chunk_size, True)
            decoder_inputs.append(encoder + expanded.to(encoder.dtype))
            predicted_list.append(predicted)

        decoded_list = run_ncp_stage_microbatch(
            self,
            decoder_inputs,
            seq_ctx_list,
            predictor_end,
            cfg.num_hidden_layers,
            self.final_gr,
            keep,
            observations,
        )
        lm_contexts = [cast(LMHeadLossContext, loss_ctx["lm"]) for loss_ctx in loss_ctx_list]
        cat_loss_ctx = type(lm_contexts[0]).cat(lm_contexts)
        lm_loss, (lm_logits, extra) = self.lm_head(self.norm(torch.cat(decoded_list, dim=1)), cat_loss_ctx)
        lm_loss = lm_loss.sum()
        output: dict[str, Any] = {"logits": lm_logits}
        vq_losses = []
        hlm_losses = []
        for loss_ctx, concept, predicted, lengths, concept_lengths in zip(
            loss_ctx_list, concept_list, predicted_list, lengths_list, concept_lengths_list
        ):
            ctx = cast(NCPLossContextDict, loss_ctx)["ncp"]
            valid_loss, _ = merge_chunks(
                ctx["mask"].to(concept.device).unsqueeze(-1).float(), lengths, cfg.concept_chunk_size
            )
            valid_loss = valid_loss.squeeze(-1).gt(0)
            quantized = self.concept_quantizer(
                self.concept_vq_input_norm(concept.detach()).transpose(0, 1), valid_loss.transpose(0, 1)
            )
            target = F.rms_norm(concept, (cfg.hidden_size,), eps=cfg.rms_norm_eps).detach()
            hlm, _ = next_concept_mse(
                self.concept_vq_pred_norm(predicted), target, concept_lengths, valid_mask=valid_loss
            )
            vq_loss, hlm_loss = calibrated_auxiliary(
                quantized.numerator,
                hlm,
                ctx["denominator"],
                cfg.concept_chunk_size,
                cfg.concept_vq_loss_weight,
                cfg.concept_hlm_loss_weight,
            )
            vq_losses.append(vq_loss)
            hlm_losses.append(hlm_loss)
        vq_total = torch.stack(vq_losses).sum()
        hlm_total = torch.stack(hlm_losses).sum()
        output["loss"] = lm_loss + vq_total + hlm_total
        # Match _forward: keep the component breakdown in logging metadata so
        # the engine counts the objective once and the monitor names survive.
        components = ModelForwardExtraLogInfo()
        if extra:
            components.append(extra)
        components["ncp_lm_loss"] = lm_loss.detach()
        components["ncp_vq_loss"] = vq_total.detach()
        components["ncp_hlm_loss"] = hlm_total.detach()
        output["extra_info"] = components
        if keep:
            for name in ("router_logits", "router_weights"):
                output[name] = {
                    key: _stack_router_observations([observation[name][key] for observation in observations])
                    for key in observations[0][name]
                }
        non_pad_token = sum(sum(lengths) for lengths in lengths_list)
        _, _, counts = self.aux_loss.finalize(balancing_ctx=None, z_ctx=None, non_pad_token=non_pad_token)
        output["tokens_per_expert_global"] = counts
        return MoEModelOutputs(**output)


class Qwen3_5_NCPMoEConfig(Qwen3_5_GRMoEConfig):
    """Three-stage NCP configuration with document-aware concept pooling."""

    model_type: str = "qwen3_5_ncp_moe"
    num_hidden_layers: int = 48
    balancing_loss_cfg: None = None
    concept_encoder_layers: int = Field(default=12, gt=0)
    concept_predictor_layers: int = Field(default=24, gt=0)
    concept_decoder_layers: int = Field(default=12, gt=0)
    concept_chunk_size: int = Field(default=4, gt=0)
    concept_num_codebooks: int = Field(default=32, gt=0)
    concept_codebook_size: int = Field(default=128, gt=0)
    concept_commitment_cost: float = 0.25
    concept_vq_loss_weight: float = 1.0
    concept_hlm_loss_weight: float = 1.0

    @computed_field
    def layers_type(self) -> list[Literal["full_attention", "linear_attention"]]:
        def hybrid(count: int) -> list[Literal["full_attention", "linear_attention"]]:
            return ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(count)]

        return (
            hybrid(self.concept_encoder_layers)
            + hybrid(self.concept_predictor_layers)
            + hybrid(self.concept_decoder_layers)
        )

    @model_validator(mode="after")
    def validate_ncp(self) -> Self:
        if (
            sum((self.concept_encoder_layers, self.concept_predictor_layers, self.concept_decoder_layers))
            != self.num_hidden_layers
        ):
            raise ValueError("NCP depths must sum to num_hidden_layers")
        if min(self.concept_encoder_layers, self.concept_predictor_layers, self.concept_decoder_layers) < 1:
            raise ValueError("Each NCP stage needs at least one layer")
        if self.hidden_size % self.concept_num_codebooks or self.concept_chunk_size < 1:
            raise ValueError("Invalid NCP chunk or codebook dimensions")
        if self.expert_backend == "sonicmoe" and self.sonicmoe_cfg.routing_mode == "token_rounding":
            raise ValueError("NCP stage accounting requires full router scores; token_rounding is unsupported")
        if self.balancing_loss_cfg is not None or self.z_loss_cfg is not None:
            raise ValueError("NCP supports aux-free MoE routing only")
        if not isinstance(self.lm_loss_cfg, CELossConfig):
            raise ValueError("NCP requires language-model cross-entropy loss")
        if self.lm_loss_cfg.loss_reduction != "token":
            raise ValueError("NCP requires token-normalized LM loss")
        return self

    def build(self) -> Qwen3_5_NCPMoE:
        """Build the NCP adapter.

        Returns:
            Qwen3_5_NCPMoE: Model with inherited FSDP and QB lifecycle.
        """
        return Qwen3_5_NCPMoE(self)
