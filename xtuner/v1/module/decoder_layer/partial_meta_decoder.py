"""Partial MetaMoE using the native QB routers and SonicMoE expert kernels.

Pool assignment/independent normalization follow metamoe-ncp-merge at 803b3c6d. Unlike that branch's Softmax adapter,
this adapter retains V5's Sigmoid + QB. The model owns each shared pool exactly once and passes it explicitly into the
layer, including activation recomputation.
"""

import torch
from torch import nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.decoder_layer.moe_decoder_layer import (
    MoEBlock,
    MoEDecoderLayer,
    MoEDecoderLayerOutput,
    MoEGate,
)
from xtuner.v1.utils import ForwardState


class MetaExpertPool(nn.Module):
    """One cross-layer expert bank and its shared router (not an always-on
    expert)."""

    def __init__(self, gate: MoEGate, experts: MoEBlock) -> None:
        super().__init__()
        self.gate = gate
        self.experts = experts


class PartialMetaDecoderLayer(MoEDecoderLayer):
    """Preserve the native attention/GR/shared expert; split routed work into
    two banks."""

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]],
        meta_pool: MetaExpertPool | None = None,
    ) -> MoEDecoderLayerOutput:
        """Run independently normalized local/meta routing, then one residual
        write.

        Args:
            hidden_states (Tensor): Native GR residual streams.
            seq_ctx (SequenceContext): Concept-resolution context and padding mask.
            position_embeddings (tuple): Native rotary embeddings.
            meta_pool (MetaExpertPool): Root-owned shared parameters, never registered here.

        Returns:
            dict: Native layer outputs; meta IDs are offset only for observability.
        """
        if isinstance(hidden_states, list) or isinstance(seq_ctx, list) or isinstance(position_embeddings, list):
            raise NotImplementedError("Partial MetaMoE does not support domino microbatching")
        if seq_ctx.rollout_routed_experts is not None:
            raise NotImplementedError("Partial MetaMoE does not support routing replay")
        if meta_pool is None:
            raise ValueError("Partial MetaMoE requires its root-owned meta_pool")
        residual, inputs, local, _, mlp_gr_context = self._pre_moe_forward(
            hidden_states, seq_ctx, position_embeddings, state=ForwardState.TRAINING
        )
        meta = meta_pool.gate(inputs, valid_token_mask=seq_ctx.mask)
        flat = inputs.reshape(-1, inputs.shape[-1])
        local_out = self.experts.forward_routed(
            flat, local["topk_ids"], local["topk_weights"], local["router_weights"]
        )
        meta_out = meta_pool.experts.forward_routed(
            flat, meta["topk_ids"], meta["topk_weights"], meta["router_weights"]
        )
        # Each router already applies half of the original routed scale.
        # The ordinary per-layer shared expert is added once, without this scale.
        shared = self._shared_experts_forward(inputs) if self.n_shared_experts else None
        hidden_states = self._post_moe_forward(
            (local_out + meta_out).view_as(inputs), residual, shared, mlp_gr_context
        )
        return {
            "hidden_states": hidden_states,
            "router_logits": torch.cat((local["logits"], meta["logits"]), dim=-1),
            "router_weights": torch.cat((local["router_weights"], meta["router_weights"]), dim=-1),
            "router_topk_ids": torch.cat((local["topk_ids"], meta["topk_ids"] + self.n_routed_experts), dim=-1),
        }
