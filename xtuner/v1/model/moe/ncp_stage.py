"""NCP stage execution without registering or renaming model parameters."""

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.residual.gated_residual import gr_input_expand, gr_observed_contract


if TYPE_CHECKING:
    from xtuner.v1.model.moe.qwen3_5_ncp import Qwen3_5_NCPMoE


def _router_observations(
    result: dict[str, Any], seq_ctx: SequenceContext, valid: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    if seq_ctx.num_padding == 0:
        return result["router_weights"], result["router_logits"], result["router_topk_ids"], seq_ctx.mask.numel()
    if valid is None:
        valid = torch.nonzero(seq_ctx.mask.reshape(-1), as_tuple=True)[0]
    return (
        result["router_weights"].index_select(0, valid).contiguous(),
        result["router_logits"].index_select(0, valid).contiguous(),
        result["router_topk_ids"].index_select(0, valid).contiguous(),
        valid.numel(),
    )


def run_ncp_stage(
    model: "Qwen3_5_NCPMoE",
    hidden: torch.Tensor,
    seq_ctx: SequenceContext,
    start: int,
    end: int,
    read: nn.Module,
    keep_router: bool,
    output: dict[str, Any],
) -> torch.Tensor:
    """Execute one NCP stage in the original order, preserving GR and router
    observations.

    Args:
        model (Qwen3_5_NCPMoE): Owner of the existing flat layer registry.
        hidden (torch.Tensor): Token or concept-resolution hidden states.
        seq_ctx (SequenceContext): Matching sequence boundaries and mask.
        start (int): Inclusive layer index.
        end (int): Exclusive layer index.
        read (nn.Module): Existing stage-boundary residual read.
        keep_router (bool): Whether to retain detached router observations.
        output (dict[str, Any]): Existing output accumulator.

    Returns:
        torch.Tensor: Contracted stage output, with unchanged parameter registration.
    """
    positions = model.rotary_emb(hidden, seq_ctx.position_ids)
    branches = gr_input_expand(hidden, model.config.gr_config.num_branches)
    valid = torch.nonzero(seq_ctx.mask.reshape(-1), as_tuple=True)[0] if seq_ctx.num_padding else None
    for index in range(start, end):
        result = model.layers[str(index)](
            branches, seq_ctx=seq_ctx, position_embeddings=positions, **model.ncp_layer_kwargs(index)
        )
        router_weights, router_logits, experts, num_tokens = _router_observations(result, seq_ctx, valid)
        branches = model.aux_loss.accumulate(
            selected_router_weights=router_weights.contiguous().float(),
            selected_router_logits=router_logits.contiguous().float(),
            selected_experts=experts.contiguous(),
            hidden_states=result["hidden_states"],
            num_tokens_local=num_tokens,
        )
        if keep_router:
            output["router_logits"][f"layer{index}"] = result["router_logits"].detach()
            output["router_weights"][f"layer{index}"] = result["router_weights"].detach()
        if model.config.return_hidden_states:
            output["hidden_states"].append(gr_observed_contract(branches))
    return read(branches)


def run_ncp_stage_microbatch(
    model: "Qwen3_5_NCPMoE",
    hidden_list: list[torch.Tensor],
    seq_ctx_list: list[SequenceContext],
    start: int,
    end: int,
    read: nn.Module,
    keep_router: bool,
    output_list: list[dict[str, Any]],
) -> list[torch.Tensor]:
    """Pack equal-shaped micro-batches and isolate unequal concept lengths."""
    if not hidden_list or len(hidden_list) != len(seq_ctx_list) or len(hidden_list) != len(output_list):
        raise ValueError("NCP micro-batch inputs must be nonempty and have matching lengths")
    if any(model.ncp_layer_kwargs(index) for index in range(start, end)):
        raise NotImplementedError("Micro-batch NCP currently supports the ordinary N1 stage inputs only")
    positions = [model.rotary_emb(hidden, seq_ctx.position_ids) for hidden, seq_ctx in zip(hidden_list, seq_ctx_list)]
    branches = [gr_input_expand(hidden, model.config.gr_config.num_branches) for hidden in hidden_list]
    valid = [torch.nonzero(seq_ctx.mask.reshape(-1), as_tuple=True)[0] for seq_ctx in seq_ctx_list]
    pack_equal_shapes = all(branch.shape == branches[0].shape for branch in branches)
    if len(branches) > 1 and dist.is_available() and dist.is_initialized():
        decision = torch.tensor(int(pack_equal_shapes), dtype=torch.int32, device=branches[0].device)
        dist.all_reduce(decision, op=dist.ReduceOp.MIN)
        pack_equal_shapes = bool(decision.item())
    for index in range(start, end):
        if pack_equal_shapes:
            result = model.layers[str(index)](branches, seq_ctx=seq_ctx_list, position_embeddings=positions)
            branches = result["hidden_states"]
            router_weights = result["router_weights"]
            router_logits = result["router_logits"]
            router_topk_ids = result["router_topk_ids"]
        else:
            results = [
                model.layers[str(index)](branch, seq_ctx=seq_ctx, position_embeddings=position)
                for branch, seq_ctx, position in zip(branches, seq_ctx_list, positions)
            ]
            branches = [result["hidden_states"] for result in results]
            router_weights = [result["router_weights"] for result in results]
            router_logits = [result["router_logits"] for result in results]
            router_topk_ids = [result["router_topk_ids"] for result in results]
        for micro_batch, output in enumerate(output_list):
            branches[micro_batch] = model.aux_loss.accumulate(
                selected_router_weights=router_weights[micro_batch]
                .index_select(0, valid[micro_batch])
                .contiguous()
                .float(),
                selected_router_logits=router_logits[micro_batch]
                .index_select(0, valid[micro_batch])
                .contiguous()
                .float(),
                selected_experts=router_topk_ids[micro_batch].index_select(0, valid[micro_batch]).contiguous(),
                hidden_states=branches[micro_batch],
                num_tokens_local=valid[micro_batch].numel(),
            )
            if keep_router:
                output["router_logits"][f"layer{index}"] = router_logits[micro_batch].detach()
                output["router_weights"][f"layer{index}"] = router_weights[micro_batch].detach()
            if model.config.return_hidden_states:
                output["hidden_states"].append(gr_observed_contract(branches[micro_batch]))
        model.aux_loss.sum_micro_batch_expert_counts(len(branches))
    return [read(branch) for branch in branches]
