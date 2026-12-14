from typing import Annotated, Literal

import torch
import torch.nn as nn
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict
from torch import distributed as dist
from torch.distributed._functional_collectives import all_reduce

from xtuner.v1.utils.device import get_device


DEVICE = get_device()


class _AllReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, group, tensor):
        ctx.group = group
        ctx.op = op
        tensor = tensor.clone(memory_format=torch.contiguous_format)
        tensor = all_reduce(tensor, op, group=group)
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        return (None, None) + (_AllReduce.apply(ctx.op, ctx.group, grad_output),)


def all_reduce_autograd(tensor, op, group):
    return _AllReduce.apply(op, group, tensor)


class BalancingLossConfig(BaseModel):
    """Balancing loss configuration for MoE models.

    Args:
        balancing_loss_alpha (float): Weight for the balancing loss. Defaults to 0.001.
        balancing_loss_global_average (bool): Whether to perform global averaging across all ranks.
            Defaults to True.
        router_scoring_func (str): Router scoring function type. Options are "sigmoid" and "softmax".
            Defaults to "softmax".
    """

    model_config = ConfigDict(extra="forbid")
    balancing_loss_alpha: Annotated[float, Parameter(help="weight for balancing loss")] = 0.001
    balancing_loss_global_average: Annotated[bool, Parameter(help="global average for balancing loss")] = True
    router_scoring_func: Annotated[Literal["sigmoid", "softmax"], Parameter(help="router scoring function")] = (
        "softmax"
    )

    def build(self) -> "BalancingLossContext":
        """Build BalancingLossContext.

        Returns:
            BalancingLossContext: Built loss context.
        """
        loss_kwargs = BalancingLossKwargs()
        return BalancingLossContext(self, loss_kwargs)


class BalancingLossKwargs(BaseModel):
    """Keyword arguments for balancing loss computation.

    This class is empty as all parameters are passed to forward().
    """

    model_config = ConfigDict(title="balancing loss keyword arguments", extra="forbid", arbitrary_types_allowed=True)


class BalancingLossContext(nn.Module):
    """Balancing loss context for MoE models.

    Args:
        loss_cfg (BalancingLossConfig): The configuration for the balancing loss.
        loss_kwargs (BalancingLossKwargs): The keyword arguments for the balancing loss.
    """

    def __init__(self, loss_cfg: BalancingLossConfig, loss_kwargs: BalancingLossKwargs):
        super().__init__()
        self.loss_cfg = loss_cfg
        self.loss_kwargs = loss_kwargs
        self._batch_size = 1
        # Standard finalize receives total expert counts from AuxLossContext.
        self.routing_weights_sum_list: list[torch.Tensor] = []
        # Batched callers retain per-sequence assignments for finalize_batches().
        self.tokens_per_expert_list: list[torch.Tensor] = []

    @staticmethod
    def build_batches(
        loss_ctx_list: list["BalancingLossContext"],
    ) -> list["BalancingLossContext"]:
        """Build batches for balancing loss contexts.

        For balancing loss, we set the batch size for proper gradient accumulation.

        Args:
            loss_ctx_list (list[BalancingLossContext]): List of loss contexts.

        Returns:
            list[BalancingLossContext]: The same list with batch_size set.
        """
        for loss_ctx in loss_ctx_list:
            loss_ctx._batch_size = len(loss_ctx_list)
        return loss_ctx_list

    def accumulate(
        self,
        *,
        router_weights: torch.Tensor,
        selected_experts: torch.Tensor | None = None,
    ) -> None:
        """Update the per-layer differentiable accumulator for balancing loss.

        Args:
            router_weights (torch.Tensor): Router weights with non-padding tokens already selected.
                Shape: ``(non_pad, n_routed_experts)``.
            selected_experts (torch.Tensor | None): Routed expert IDs for this sequence.
                Batched callers provide them to preserve per-sequence counts. Defaults to None.
        """
        # router_weights.sum(dim=0) is [n_routed_experts]; sum's backward does not save the input
        # tensor, so the [non_pad, n_routed_experts] activation is not pinned by this accumulator.
        self.routing_weights_sum_list.append(router_weights.sum(dim=0))
        if selected_experts is not None:
            self.tokens_per_expert_list.append(
                torch.histc(
                    selected_experts.float(),
                    bins=router_weights.shape[-1],
                    min=0,
                    max=router_weights.shape[-1],
                ).to(torch.long)
            )

    @staticmethod
    def accumulate_batches(
        loss_ctx_list: list["BalancingLossContext"],
        *,
        router_weights: torch.Tensor,
        selected_experts: torch.Tensor,
    ) -> torch.Tensor:
        """Batch statistics for equal-length sequences with every position
        valid.

        Args:
            loss_ctx_list (list[BalancingLossContext]): One independent context per sequence.
            router_weights (torch.Tensor): Packed probabilities, shaped ``(sequences * length, experts)``.
            selected_experts (torch.Tensor): Packed assignments, shaped ``(sequences * length, top_k)``.

        Returns:
            torch.Tensor: Total integer expert counts for this layer's load statistics.
        """
        batch = len(loss_ctx_list)
        if router_weights.ndim != 2 or selected_experts.ndim != 2:
            raise ValueError("Router probabilities and assignments must be two-dimensional")
        if not batch or not router_weights.shape[0] or router_weights.shape[0] % batch:
            raise ValueError("Batched balancing statistics require nonempty equal-length sequences")
        if selected_experts.shape[0] != router_weights.shape[0]:
            raise ValueError("Router probabilities and assignments must cover the same positions")
        length, experts = router_weights.shape[0] // batch, router_weights.shape[-1]
        weights = router_weights.float().reshape(batch, length, experts).sum(dim=1)
        offsets = torch.arange(batch, device=selected_experts.device, dtype=selected_experts.dtype)[:, None, None]
        assignments = selected_experts.reshape(batch, length, -1) + offsets * experts
        counts = torch.histc(assignments.float(), bins=batch * experts, min=0, max=batch * experts)
        counts = counts.reshape(batch, experts).to(torch.long)
        for ctx, weight_sum, expert_counts in zip(loss_ctx_list, weights.unbind(), counts.unbind(), strict=True):
            ctx.routing_weights_sum_list.append(weight_sum)
            ctx.tokens_per_expert_list.append(expert_counts)
        return counts.sum(dim=0)

    @staticmethod
    def finalize_batches(
        loss_ctx_list: list["BalancingLossContext"],
        *,
        n_routed_experts: int,
        num_experts_per_tok: int,
    ) -> torch.Tensor:
        """Compute each sequence's balancing loss, then sum with its calibrated
        batch weight.

        Args:
            loss_ctx_list (list[BalancingLossContext]): One context per sequence, ordered by batch index.
            n_routed_experts (int): Number of routed experts.
            num_experts_per_tok (int): Number of experts selected per routed position.

        Returns:
            torch.Tensor: Sum of the per-sequence balancing losses divided by the context batch size.
        """
        if not loss_ctx_list:
            raise ValueError("Sequence balancing requires at least one context")
        first = loss_ctx_list[0]
        layers = len(first.routing_weights_sum_list)
        if not layers or any(
            len(ctx.routing_weights_sum_list) != layers or len(ctx.tokens_per_expert_list) != layers
            for ctx in loss_ctx_list
        ):
            raise ValueError("Each sequence must accumulate probabilities and assignments for the same layers")
        if any(ctx.loss_cfg != first.loss_cfg or ctx.batch_size != first.batch_size for ctx in loss_ctx_list):
            raise ValueError("Sequence balancing contexts must share a loss configuration and batch size")
        weights = torch.stack(
            [torch.stack(ctx.routing_weights_sum_list, dim=0) for ctx in loss_ctx_list], dim=1
        )  # (layers, sequences, experts)
        counts = torch.stack([torch.stack(ctx.tokens_per_expert_list, dim=0) for ctx in loss_ctx_list], dim=1)
        for ctx in loss_ctx_list:
            ctx.routing_weights_sum_list = []
            ctx.tokens_per_expert_list = []

        cfg = loss_ctx_list[0].loss_cfg
        if cfg.balancing_loss_global_average and dist.is_initialized():
            group = dist.group.WORLD
            assert group is not None
            weights = all_reduce_autograd(weights, "sum", group)
            counts = all_reduce(counts, "sum", group)

        assignments = counts.sum(dim=-1)
        positions = (assignments // num_experts_per_tok).clamp_min(1)
        loss = n_routed_experts * (counts * weights).sum(dim=-1) / assignments.clamp_min(1) / positions
        return loss.sum() * cfg.balancing_loss_alpha / loss_ctx_list[0].batch_size

    def finalize(
        self,
        *,
        tokens_per_expert_local: torch.Tensor,
        tokens_per_expert_global: torch.Tensor,
        n_routed_experts: int,
        num_experts_per_tok: int,
        non_pad_token: int,
    ) -> torch.Tensor:
        """Finalize balancing loss from accumulators.

        Args:
            tokens_per_expert_local (torch.Tensor): Per-layer expert token counts on this rank,
                ``(num_layers, n_routed_experts)``. Used by the non-global-average branch.
            tokens_per_expert_global (torch.Tensor): All-reduced ``tokens_per_expert``,
                ``(num_layers, n_routed_experts)``. Used by the global-average branch.
            n_routed_experts (int): Number of routed experts.
            num_experts_per_tok (int): Number of experts selected per token.
            non_pad_token (int): Caller-provided token count, retained for compatibility.
                Each layer is normalized by its own routed position count instead.

        Returns:
            torch.Tensor: Final balancing loss.
        """
        routing_weights_sum_list = self.routing_weights_sum_list
        self.routing_weights_sum_list = []
        self.tokens_per_expert_list = []
        if self.loss_cfg.balancing_loss_alpha == 0 or not routing_weights_sum_list:
            return torch.tensor(0.0, device=tokens_per_expert_local.device, dtype=torch.float32)

        local_gating_sum = torch.stack(routing_weights_sum_list, dim=0)

        if self.loss_cfg.balancing_loss_global_average and dist.is_initialized():
            group = dist.group.WORLD
            assert group is not None
            tokens_global = tokens_per_expert_global.sum(-1)
            seqlen_global = tokens_global // num_experts_per_tok

            routing_weights_sum_global = all_reduce_autograd(local_gating_sum, "sum", group)
            routing_weights_mean_global = routing_weights_sum_global / seqlen_global.clamp_min(1).unsqueeze(-1)
            scale_global = n_routed_experts / tokens_global.clamp_min(1)
            tokens_per_expert_for_loss = tokens_per_expert_global
        else:
            # NCP routes tokens in encoder/decoder but concepts in predictor.
            # Recover each layer's position count from its actual assignments.
            tokens_local = tokens_per_expert_local.sum(-1)
            seqlen_local = tokens_local // num_experts_per_tok
            scale_global = n_routed_experts / tokens_local.clamp_min(1)
            routing_weights_mean_global = local_gating_sum / seqlen_local.clamp_min(1).unsqueeze(-1)
            tokens_per_expert_for_loss = tokens_per_expert_local

        loss = scale_global * (tokens_per_expert_for_loss * routing_weights_mean_global).sum(-1)
        loss = loss.sum() * self.loss_cfg.balancing_loss_alpha
        return loss / self._batch_size

    @property
    def batch_size(self) -> int:
        return self._batch_size


class ZLossConfig(BaseModel):
    """Z-loss configuration for MoE models.

    Args:
        z_loss_alpha (float): Weight for the z-loss. Defaults to 0.001.
        z_loss_global_average (bool): Whether to perform global averaging across all ranks.
            Defaults to True.
    """

    model_config = ConfigDict(extra="forbid")
    z_loss_alpha: Annotated[float, Parameter(help="weight for z-loss")] = 0.001
    z_loss_global_average: Annotated[bool, Parameter(help="global average for z-loss")] = True

    def build(self) -> "ZLossContext":
        """Build ZLossContext.

        Returns:
            ZLossContext: Built loss context.
        """
        loss_kwargs = ZLossKwargs()
        return ZLossContext(self, loss_kwargs)


class ZLossKwargs(BaseModel):
    """Keyword arguments for z-loss computation."""

    model_config = ConfigDict(title="z-loss keyword arguments", extra="forbid", arbitrary_types_allowed=True)


class ZLossContext(nn.Module):
    """Z-loss context for MoE models.

    Args:
        loss_cfg (ZLossConfig): The configuration for the z-loss.
        loss_kwargs (ZLossKwargs): The keyword arguments for the z-loss.
    """

    def __init__(self, loss_cfg: ZLossConfig, loss_kwargs: ZLossKwargs):
        super().__init__()
        self.loss_cfg = loss_cfg
        self.loss_kwargs = loss_kwargs
        self._batch_size = 1
        # Z-loss is folded into a running detached scalar for logging only. The differentiable
        # per-layer scalar is injected back into the main forward graph via AuxLossScaler at
        # accumulate() time, so we never need to keep per-layer logsum tensors around. This is
        # the memory-saving pattern adapted from Megatron's MoEAuxLossAutoScaler.
        self._running_loss_for_log: torch.Tensor | None = None

    @staticmethod
    def build_batches(
        loss_ctx_list: list["ZLossContext"],
    ) -> list["ZLossContext"]:
        """Build batches for z-loss contexts.

        For z-loss, we set the batch size for proper gradient accumulation.

        Args:
            loss_ctx_list (list[ZLossContext]): List of loss contexts.

        Returns:
            list[ZLossContext]: The same list with batch_size set.
        """
        for loss_ctx in loss_ctx_list:
            loss_ctx._batch_size = len(loss_ctx_list)
        return loss_ctx_list

    def accumulate(
        self,
        *,
        router_logits: torch.Tensor,
        num_tokens_local: int,
        num_tokens_global: torch.Tensor | None,
        world_size: int,
    ) -> torch.Tensor:
        """Compute z-loss for one layer and return it as a scalar with autograd
        attached.

        The caller is expected to inject the returned scalar back into the main forward graph
        via :class:`AuxLossScaler`; the autograd graph behind this scalar (logsumexp -> square ->
        sum -> scaling) is then released as soon as the corresponding layer is reached during
        backward, instead of being pinned until a global ``finalize()``.

        Args:
            router_logits (torch.Tensor): Router logits with non-padding tokens already selected.
                Shape ``(non_pad, n_routed_experts)``.
            num_tokens_local (int): Number of non-padding tokens on this rank for the current
                forward (constant across MoE layers in a single forward).
            num_tokens_global (torch.Tensor | None): All-reduced non-padding token count across
                ranks, as an int64 scalar tensor. ``None`` when ``z_loss_global_average`` is off
                or the process group is not initialized.
            world_size (int): Number of ranks contributing to ``num_tokens_global``. Ignored when
                ``num_tokens_global`` is ``None``.

        Returns:
            torch.Tensor: Per-layer z-loss as a 0-d tensor with autograd graph back to
            ``router_logits``.
        """
        if self.loss_cfg.z_loss_alpha == 0:
            zero = torch.tensor(0.0, device=router_logits.device, dtype=torch.float32)
            self._update_running(zero)
            return zero

        denom_local = max(num_tokens_local, 1)
        loss = torch.logsumexp(router_logits, dim=-1).square().sum() / denom_local

        if self.loss_cfg.z_loss_global_average and num_tokens_global is not None:
            # Equivalent to scaling each layer's local loss by num_tokens_local * world_size /
            # num_tokens_global, matching the original list-based finalize formula.
            denom_global = torch.clamp(num_tokens_global, min=1)
            loss = loss * num_tokens_local * world_size / denom_global

        loss = loss * self.loss_cfg.z_loss_alpha / self._batch_size
        self._update_running(loss.detach())
        return loss

    def finalize(self) -> torch.Tensor:
        """Return the accumulated z-loss as a detached scalar for logging only.

        The differentiable contribution has already been injected into the main forward graph at
        each ``accumulate()`` call, so this value carries no autograd graph; it exists purely to
        populate the logging field on the model output.
        """
        value = self._running_loss_for_log
        self._running_loss_for_log = None
        if value is None:
            return torch.tensor(0.0, device=DEVICE, dtype=torch.float32)
        return value

    def _update_running(self, value: torch.Tensor) -> None:
        if self._running_loss_for_log is None:
            self._running_loss_for_log = value.clone()
        else:
            self._running_loss_for_log = self._running_loss_for_log + value

    @property
    def batch_size(self) -> int:
        return self._batch_size
