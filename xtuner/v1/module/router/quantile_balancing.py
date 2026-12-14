"""Step-delayed Quantile Balancing (QB), with bounded-memory global statistics.

Su Jianlin, https://kexue.fm/archives/11619, derives the bias as a dual
threshold (his beta is minus our bias). Kimi K3, section 2.3.3 and appendix D,
specify the training implementation used here: Top-(k+1) cutoff, histograms
of required_bias = cutoff - scores, pooled counts, and within-bin interpolation.
This is a PyTorch reference, not an implementation of the author's NumPy demo's
repeated, same-batch assignment solver. No current-batch rerouting is performed.
"""

import torch
import torch.distributed as dist
from torch import nn

from .protocol import RouterResults


@torch.no_grad()
def recover_quantile_bias(
    histogram: torch.Tensor, lower: torch.Tensor, width: torch.Tensor, top_k: int
) -> torch.Tensor:
    """Recover mean-centered bias using K3 appendix D's empirical-CDF
    convention.

    Args:
        histogram (torch.Tensor): Global INT64 counts, shaped [experts, bins].
        lower (torch.Tensor): FP32 lower bin edge shared by the complete step.
        width (torch.Tensor): FP32 bin width shared by the complete step.
        top_k (int): Number of selected routed experts per token.

    Returns:
        torch.Tensor: FP32 bias for the next step, shaped [experts].
    """
    if histogram.dtype != torch.int64 or histogram.ndim != 2:
        raise ValueError("QB requires a two-dimensional INT64 histogram")
    if not 0 < top_k < histogram.shape[0]:
        raise ValueError("QB requires 0 < top_k < num_experts")
    if torch.any(histogram < 0):
        raise RuntimeError("QB histogram contains negative counts")
    cdf = histogram.cumsum(dim=-1, dtype=torch.int64)
    totals = cdf[:, -1]
    if totals[0] <= 0 or torch.any(totals != totals[0]):
        raise RuntimeError("QB requires nonempty, equally populated expert histograms")
    q = totals[0].double() * top_k / histogram.shape[0]
    bins = (cdf >= q.ceil().to(torch.int64)).to(torch.int64).argmax(dim=-1, keepdim=True)
    counts = histogram.gather(1, bins).squeeze(1)
    before = cdf.gather(1, bins).squeeze(1) - counts
    fraction = ((q - before.double()) / counts.double()).clamp(0, 1)
    bias = lower.double() + (bins.squeeze(1).double() + fraction) * width.double()
    bias = (bias - bias.mean()).float()
    if not torch.isfinite(bias).all():
        raise RuntimeError("QB recovered a nonfinite bias")
    return bias


class QuantileBalanceTracker(nn.Module):
    """Collect one full optimizer step's required-bias distribution.

    Counts use INT64 throughout to avoid INT32 overflow before all-reduce. All
    buffers are temporary, excluded from checkpoints, and rebuilt at step entry
    from the persistent router bias (including after checkpoint restoration).

    Args:
        num_experts (int): Routed expert count.
        num_bins (int): Histogram resolution; K3 uses 1000.
        device (torch.device | str): Device of the owning router.
    """

    histogram: torch.Tensor
    lower: torch.Tensor
    width: torch.Tensor
    offsets: torch.Tensor

    def __init__(self, num_experts: int, num_bins: int, device: torch.device | str) -> None:
        super().__init__()
        if num_bins < 2:
            raise ValueError("QB num_bins must be at least 2")
        self.num_bins = num_bins
        self.active = False
        self.register_buffer("histogram", torch.zeros(num_experts, num_bins, dtype=torch.int64, device=device), False)
        self.register_buffer("lower", torch.zeros((), dtype=torch.float32, device=device), False)
        self.register_buffer("width", torch.zeros((), dtype=torch.float32, device=device), False)
        self.register_buffer("offsets", torch.arange(num_experts, dtype=torch.int64, device=device) * num_bins, False)

    @torch.no_grad()
    def begin_step(self, bias: torch.Tensor) -> None:
        """Reset temporary state and derive bin edges from the loaded/current
        bias.

        Args:
            bias (torch.Tensor): Persistent FP32 bias, fixed throughout this step.
        """
        if bias.dtype != torch.float32 or not torch.isfinite(bias).all():
            raise ValueError("QB requires finite FP32 bias")
        self.histogram.zero_()
        # to_empty/meta materialization does not preserve arange or zeros.
        self.offsets.copy_(torch.arange(bias.numel(), device=bias.device, dtype=torch.int64) * self.num_bins)
        self.lower.copy_(bias.min() - 1)
        self.width.copy_((bias.max() - bias.min() + 2) / self.num_bins)
        self.active = True

    @torch.compiler.disable
    @torch.no_grad()
    def accumulate(
        self,
        scores: torch.Tensor,
        cutoff: torch.Tensor,
        valid_token_mask: torch.Tensor | None,
        all_tokens_valid: bool = False,
    ) -> None:
        """Accumulate all experts for valid tokens without communication or
        autograd.

        Args:
            scores (torch.Tensor): FP32 sigmoid scores [tokens, experts].
            cutoff (torch.Tensor): FP32 (k+1)-th biased scores [tokens].
            valid_token_mask (torch.Tensor): True for real tokens, false for padding.
            all_tokens_valid (bool): Sequence metadata guarantees that no padding selection is needed.
        """
        if all_tokens_valid:
            required_bias = cutoff[:, None] - scores.detach()
        else:
            if valid_token_mask is None:
                raise ValueError("QB valid-token mask is required when all_tokens_valid=False")
            mask = valid_token_mask.reshape(-1).bool()
            if mask.numel() != scores.shape[0]:
                raise ValueError("QB valid-token mask must match the local router token dimension")
            required_bias = cutoff[mask, None] - scores.detach()[mask]
        bins = ((required_bias - self.lower) / self.width).floor().clamp(0, self.num_bins - 1).long()
        indices = (bins + self.offsets).flatten()
        counts = torch.bincount(indices, minlength=self.histogram.numel())
        self.histogram.add_(counts.view_as(self.histogram))

    @torch.no_grad()
    def finish_step(self, bias: torch.Tensor, top_k: int, group: dist.ProcessGroup | None) -> None:
        """Pool counts once, update next-step bias, then clear temporary state.

        Args:
            bias (torch.Tensor): Persistent FP32 router bias to update in place.
            top_k (int): Number of routed experts per token.
            group (dist.ProcessGroup | None): Model's full data-parallel process group.
        """
        if not self.active:
            raise RuntimeError("QB finish_step called without begin_step")
        if dist.is_initialized():
            dist.all_reduce(self.histogram, group=group)
        bias.copy_(recover_quantile_bias(self.histogram, self.lower, self.width, top_k))
        self.histogram.zero_()
        self.active = False


def quantile_routing(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    scaling_factor: float,
    tracker: QuantileBalanceTracker,
    training: bool,
    valid_token_mask: torch.Tensor | None,
    all_tokens_valid: bool = False,
    compute_expert_counts: bool = True,
) -> RouterResults:
    """Route with old bias; gather mixture weights only from unbiased scores.

    Args:
        logits (torch.Tensor): FP32 router projection outputs [tokens, experts].
        bias (torch.Tensor): Persistent FP32 non-gradient bias [experts].
        top_k (int): Actual experts per token; the extra cutoff expert is not dispatched.
        scaling_factor (float): Existing, unchanged routed-output multiplier.
        tracker (QuantileBalanceTracker): Owning router's temporary statistics.
        training (bool): Whether to select k+1 rather than k entries.
        valid_token_mask (torch.Tensor | None): True for valid local tokens.
        all_tokens_valid (bool): Sequence metadata guarantees that no padding selection is needed.
        compute_expert_counts (bool): Materialize the optional expert-frequency result.

    Returns:
        RouterResults: Existing dispatcher interface, unchanged shapes and semantics.
    """
    if logits.dtype != torch.float32 or bias.dtype != torch.float32:
        raise ValueError("QB requires FP32 logits and bias")
    scores = logits.sigmoid()
    with torch.no_grad():
        values, indices = (scores.detach() + bias).topk(top_k + int(training), dim=-1, sorted=True)
        selected = indices[:, :top_k].contiguous()
    weights = scores.gather(1, selected)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * scaling_factor
    # XTuner uses reentrant checkpointing: original forward is no-grad, replay
    # is grad-enabled. Ordinary forward and checkpoint replay therefore count once.
    if training and tracker.active and torch.is_grad_enabled():
        if valid_token_mask is None and not all_tokens_valid:
            raise ValueError("QB training statistics require the SequenceContext valid-token mask")
        tracker.accumulate(scores, values[:, top_k], valid_token_mask, all_tokens_valid)
    counts = torch.bincount(selected.flatten(), minlength=logits.shape[-1]).float() if compute_expert_counts else None
    return {
        "logits": logits,
        "router_weights": scores / scores.sum(-1, keepdim=True).clamp_min(1e-20),
        "topk_weights": weights,
        "topk_ids": selected,
        "tokens_per_expert": counts,
    }
