"""Load statistics for banks with different expert counts, excluding padded
columns."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


def expert_load_statistics(counts, sizes=None, labels=None):
    """Return mean, maximum, normalized absolute deviation and named banks.

    Args:
        counts (Tensor): [banks, max_experts] globally summed integer loads.
        sizes (tuple | None): Real expert count per bank; None means no padding.
        labels (tuple | None): Bank names; native layers retain their old names.

    Returns:
        tuple: Mean, maximum, relative absolute deviation, and row labels.
    """
    values = counts.float()
    if sizes is None:
        mean = values.mean(1)
        deviation = (values - mean[:, None]).abs().mean(1)
        maximum = values.amax(1)
    else:
        widths = torch.tensor(sizes, device=counts.device)
        if widths.shape != (counts.shape[0],) or any(width < 1 or width > counts.shape[1] for width in sizes):
            raise ValueError("Expert load layout does not match counts")
        valid = torch.arange(counts.shape[1], device=counts.device)[None, :] < widths[:, None]
        mean = (values * valid).sum(1) / widths
        deviation = ((values - mean[:, None]).abs() * valid).sum(1) / widths
        maximum = values.masked_fill(~valid, 0).amax(1)
    labels = labels or tuple(f"layer{i}" for i in range(counts.shape[0]))
    # An empty bank has no imbalance; avoid NaN in padding-only batches.
    relative_deviation = deviation / mean.clamp_min(torch.finfo(mean.dtype).tiny)
    return mean, maximum, relative_deviation, labels


class PartialMetaLoadContext(nn.Module):
    """Observe per-layer local banks and pooled shared banks without adding
    losses.

    QB itself remains in the routers and is finalized at the global-step boundary. This context only replaces the
    native uniform-E logging accumulator.
    """

    def __init__(self, depths, experts: int, local: int, pools: int, pool_size: int, topk: int):
        super().__init__()
        self.encoder, self.special, self.decoder = depths
        self.experts, self.local, self.pools, self.pool_size, self.topk = experts, local, pools, pool_size, topk
        self.sizes = tuple(
            [experts] * self.encoder + [local] * self.special + [experts] * self.decoder + [pool_size] * pools
        )
        self.labels = tuple(
            [f"layer{i}" for i in range(self.encoder)]
            + [f"layer{i}_local" for i in range(self.encoder, self.encoder + self.special)]
            + [f"layer{i}" for i in range(self.encoder + self.special, sum(depths))]
            + [f"meta_pool{i}" for i in range(pools)]
        )
        self._counts: list[torch.Tensor] = []

    def accumulate(self, *, selected_experts, hidden_states, **kwargs):
        """Count valid assignments once outside the checkpointed layer."""
        index = len(self._counts)
        special = self.encoder <= index < self.encoder + self.special
        if index >= self.encoder + self.special + self.decoder:
            raise RuntimeError("Missing PartialMetaLoadContext.finalize")
        width = self.local + self.pool_size if special else self.experts
        count = torch.histc(selected_experts.detach().float(), bins=width, min=0, max=width).long()
        self._counts.append(count)
        return hidden_states

    def finalize(self, *, balancing_ctx, z_ctx, non_pad_token):
        """Pool observations by parameter ownership, then reduce the existing
        metric once."""
        if balancing_ctx is not None or z_ctx is not None:
            raise ValueError("Partial MetaMoE uses QB without auxiliary losses")
        if len(self._counts) != self.encoder + self.special + self.decoder:
            raise RuntimeError("Incomplete Partial MetaMoE layer observations")
        width = max(self.sizes)
        rows = []
        pools = [torch.zeros_like(self._counts[self.encoder][self.local :]) for _ in range(self.pools)]
        for i, count in enumerate(self._counts):
            if self.encoder <= i < self.encoder + self.special:
                pools[(i - self.encoder) % self.pools] += count[self.local :]
                count = count[: self.local]
            rows.append(F.pad(count, (0, width - count.numel())))
        rows.extend(F.pad(count, (0, width - count.numel())) for count in pools)
        counts = torch.stack(rows)
        self._counts.clear()
        if dist.is_initialized():
            dist.all_reduce(counts, group=dist.group.WORLD)
        return None, None, counts
