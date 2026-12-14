# Copyright (c) OpenMMLab. All rights reserved.
"""Aligned dense NCP composition from stable cd3b8153 (IamMI).

This is a separate architecture from the legacy ConceptLM 2B and V2 models:
concept norms are parameter-free and decoder fusion is normalized and scaled.
Old checkpoints are therefore not exact-resume checkpoints for this model.
Tower construction, MUDD and FSDP policies reuse the existing dense composition.
"""

from pathlib import Path
from typing import Any, Literal, cast

import torch
from pydantic import Field, model_validator
from torch import Tensor, nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
from typing_extensions import Self, override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import BaseLossContext, CELossConfig, LMHeadLossContext
from xtuner.v1.loss.hlm_loss import hlm_loss
from xtuner.v1.loss.utils import global_token_loss_weight
from xtuner.v1.loss.vq_loss import vq_loss
from xtuner.v1.module.concept.sequence import (
    build_concept_context,
    concept_valid_mask,
    expand_concepts,
    merge_chunks,
    token_valid_mask,
    validate_concept_documents,
)
from xtuner.v1.utils.init_weight import init_params

from ..base import HFSaveCfg
from .conceptlm_qwen35_2b import ConceptLMQwen35, ConceptLMQwen35Config
from .dense import DenseModelOutputs


class NCPQwen35DenseConfig(ConceptLMQwen35Config):
    """Dense NCP with label-aware concepts and normalized decoder fusion."""

    model_type: Literal["ncp_qwen35_dense"] = "ncp_qwen35_dense"
    concept_chunk_size: int = Field(default=4, gt=0)
    concept_encoder_layers: int = Field(default=12, ge=0)
    concept_predictor_layers: int = Field(default=8, ge=0)
    concept_decoder_layers: int = Field(default=12, ge=0)
    compile_cfg: Literal[False] = False
    lm_loss_cfg: CELossConfig = CELossConfig()
    hf_key_mapping: dict[str, str] | None = None
    hf_save_cfg: HFSaveCfg = HFSaveCfg(
        fp32_keys_pattern=[
            r"^(encoder_layers|predictor_layers|decoder_layers)\.\d+\.self_attn\.(norm\.weight|A_log|dt_bias)$"
        ]
    )

    @model_validator(mode="before")
    @classmethod
    def read_saved_config(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Trainer JSON also contains read-only views of the authoritative
            # tower/attention/RoPE configuration; reconstruct these on loading.
            data = {name: value for name, value in data.items() if name not in cls.model_computed_fields}
        return data

    @model_validator(mode="after")
    def validate_ncp_losses(self) -> Self:
        if self.mtp_config is not None:
            raise ValueError("Dense NCP does not support MTP")
        if self.generate_config is not None:
            raise ValueError("Dense NCP does not support generation")
        if not isinstance(self.lm_loss_cfg, CELossConfig):
            raise ValueError("Dense NCP requires the language-model cross-entropy loss")
        if self.lm_loss_cfg.loss_reduction != "token":
            raise ValueError("Dense NCP VQ/HLM losses require token loss reduction")
        return self

    @classmethod
    def from_hf(cls, hf_path: str | Path) -> Self:
        raise NotImplementedError(
            "Dense NCP HuggingFace conversion is unsupported; use a matching XTuner DCP checkpoint"
        )

    def save_hf(self, hf_path: str | Path):
        raise NotImplementedError(
            "Dense NCP HuggingFace conversion is unsupported; save the config and DCP checkpoint"
        )

    @override
    def build(self) -> "NCPQwen35Dense":  # type: ignore[override]
        return NCPQwen35Dense(self)


class NCPQwen35Dense(ConceptLMQwen35):
    """Reuse Qwen3.5 dense towers with the stable NCP fusion equations."""

    config: NCPQwen35DenseConfig

    def __init__(self, config: NCPQwen35DenseConfig):
        super().__init__(config)
        # New architecture deliberately replaces the legacy affine norm type.
        self.concept_vq_input_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=False)  # type: ignore[assignment]
        self.concept_vq_target_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=False)
        self.concept_vq_pred_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=False)  # type: ignore[assignment]
        self.decoder_fusion_encoder_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.decoder_fusion_repeated_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.decoder_fusion_repeated_alpha = nn.Parameter(torch.ones(1))
        self._init_load_spec()

    def init_extra_weights(self) -> set[str]:
        init_params(self.decoder_fusion_repeated_alpha, nn.init.ones_)
        return {"decoder_fusion_repeated_alpha"}

    @override
    def fully_shard(self, fsdp_config: FSDPConfig) -> Self:
        if fsdp_config.tp_size != 1 or fsdp_config.ep_size != 1:
            raise ValueError("Dense NCP requires tensor and expert parallel size 1")
        if fsdp_config.torch_compile:
            raise ValueError("Dense NCP requires eager execution; set torch_compile=False")
        return super().fully_shard(fsdp_config)

    def from_hf(self, hf_path: str | Path, strict: bool = True) -> tuple:
        raise NotImplementedError(
            "Dense NCP HuggingFace conversion is unsupported; use a matching XTuner DCP checkpoint"
        )

    def set_hf(self, hf_path: str | Path):
        raise NotImplementedError(
            "Dense NCP HuggingFace conversion is unsupported; use a matching XTuner DCP checkpoint"
        )

    def save_hf(self, *args, **kwargs):
        raise NotImplementedError("Dense NCP HuggingFace conversion is unsupported; save an XTuner DCP checkpoint")

    def async_save_hf(self, *args, **kwargs):
        raise NotImplementedError("Dense NCP HuggingFace conversion is unsupported; save an XTuner DCP checkpoint")

    def generate(self, *args, **kwargs):
        raise NotImplementedError("Dense NCP generation is unsupported")

    @override
    def _fully_shard(
        self,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy,
        reshard_after_forward: bool,
        offload_policy: CPUOffloadPolicy | None,
        module: nn.Module | None = None,
    ) -> None:
        # The inherited policy lists the legacy affine concept norms as units.
        # Parameter-free norms need no FSDP unit; fusion weights remain on root
        # together with prediction heads and optional MUDD parameters.
        if module is not None and next(module.parameters(), None) is None:
            return
        super()._fully_shard(mesh, mp_policy, reshard_after_forward, offload_policy, module)

    @override
    def forward(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: dict[str, BaseLossContext | list[BaseLossContext]] | None = None,
        return_intermediates: bool = False,
    ) -> DenseModelOutputs | tuple[DenseModelOutputs, dict[str, Tensor]]:
        if not isinstance(seq_ctx, SequenceContext):
            raise TypeError("Dense NCP requires one packed SequenceContext per forward")
        config = self.config
        chunk_size = config.concept_chunk_size
        doc_lengths = validate_concept_documents(seq_ctx, chunk_size)
        lm_ctx = cast(LMHeadLossContext, loss_ctx["lm"]) if loss_ctx is not None else None
        if lm_ctx is not None and not isinstance(lm_ctx, LMHeadLossContext):
            raise TypeError("Dense NCP requires one LMHeadLossContext per packed sequence")
        labels = lm_ctx.loss_kwargs.shifted_labels if lm_ctx is not None else None
        if lm_ctx is not None and labels is None:
            raise ValueError("Dense NCP requires shifted_labels in the LM loss context")
        if lm_ctx is not None and lm_ctx.loss_cfg.loss_reduction != "token":
            raise ValueError("Dense NCP VQ/HLM losses require token loss reduction")
        valid_tokens = token_valid_mask(seq_ctx, labels, lm_ctx.loss_cfg.ignore_idx if lm_ctx is not None else -100)
        valid_concepts = concept_valid_mask(valid_tokens, chunk_size)
        if seq_ctx.input_ids is not None:
            hidden_states = self.embed_tokens(seq_ctx.input_ids)
        else:
            assert seq_ctx.inputs_embeds is not None
            hidden_states = seq_ctx.inputs_embeds
        assert seq_ctx.position_ids is not None
        position_embeddings = self.rotary_emb(hidden_states, seq_ctx.position_ids)
        self._mark_dynamic(seq_ctx)
        encoder_hidden = self._run_stack(
            self.encoder_layers, self.encoder_mudd, hidden_states, position_embeddings, seq_ctx
        )
        concept_hidden, concept_lengths = merge_chunks(
            encoder_hidden, doc_lengths, chunk_size, config.concept_chunk_merge_method
        )
        vq_input = self.concept_vq_input_norm(concept_hidden.detach())
        vq_target = self.concept_vq_target_norm(concept_hidden)
        concept_ctx = build_concept_context(concept_hidden, concept_lengths, chunk_size, seq_ctx.position_ids)
        concept_positions = self.rotary_emb(concept_hidden, concept_ctx.position_ids)
        predictor_records: list[Tensor] = []
        predicted_hidden = self._run_stack(
            self.predictor_layers,
            self.predictor_mudd,
            concept_hidden,
            concept_positions,
            concept_ctx,
            records=predictor_records if return_intermediates else None,
        )
        prediction_logits = torch.stack([head(predicted_hidden) for head in self.prediction_heads], dim=2)
        predicted = (
            self.concept_quantizer.decode_logits(prediction_logits.transpose(0, 1), mode=config.concept_merge_mode)
            .transpose(0, 1)
            .to(dtype=concept_hidden.dtype)
        )
        expanded = expand_concepts(predicted, doc_lengths, concept_lengths, chunk_size, config.concept_shift_feature)
        decoder_input = self.decoder_fusion_encoder_norm(encoder_hidden) + (
            self.decoder_fusion_repeated_alpha.to(dtype=encoder_hidden.dtype)
            * self.decoder_fusion_repeated_norm(expanded.to(dtype=encoder_hidden.dtype))
        )
        decoder_hidden = self._run_stack(
            self.decoder_layers, self.decoder_mudd, decoder_input, position_embeddings, seq_ctx
        )
        hidden_states = self.norm(decoder_hidden)
        lm_loss, (logits, extra_info) = self.lm_head(hidden_states, lm_ctx)
        output = dict(logits=logits, extra_info=extra_info)
        if lm_ctx is not None:
            if lm_loss is None:
                raise RuntimeError("Dense NCP training requires a language-model loss")
            loss_weight = lm_ctx.loss_kwargs.loss_weight
            if loss_weight is None:
                raise ValueError("Dense NCP requires globally calibrated LM loss weights")
            token_weight = global_token_loss_weight(loss_weight, valid_tokens)
            vectors, _ = self.concept_quantizer(vq_input.transpose(0, 1), quantize_only=True)
            vq, _ = vq_loss(
                vectors,
                vq_input.transpose(0, 1),
                valid_concepts.transpose(0, 1),
                commitment_cost=config.concept_commitment_cost,
                chunk_size=chunk_size,
                loss_weight=config.concept_vq_loss_weight,
                token_weight=token_weight,
            )
            hlm, _ = hlm_loss(
                [predicted],
                [vq_target],
                [concept_lengths],
                [valid_concepts],
                self.concept_vq_pred_norm,
                detach_target=config.concept_detach_hlm_target,
                chunk_size=chunk_size,
                loss_weight=config.concept_hlm_loss_weight,
                token_weight=token_weight,
            )
            output["loss"] = lm_loss + vq + hlm
        result = DenseModelOutputs(**output)
        if return_intermediates:
            intermediates = dict(
                encoder_hidden=encoder_hidden,
                concept_hidden=concept_hidden,
                predicted=predicted,
                decoder_input=decoder_input,
                decoder_hidden=decoder_hidden,
            )
            intermediates.update({f"predictor_layer{i}": value for i, value in enumerate(predictor_records)})
            return result, intermediates
        return result
