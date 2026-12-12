"""Step-scoped diagnostics for sigmoid MoE with general SonicMoE routing."""

import math
from statistics import median
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist


if TYPE_CHECKING:
    from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEBlock
    from xtuner.v1.module.router.protocol import RouterResults


class MoEStabilityMetrics:
    def __init__(self, layers: int, experts: int, device: torch.device) -> None:
        # Per layer: valid positions, sum of peak weight, entropy, squared log-partition.
        self.router = torch.zeros((layers, 4), dtype=torch.float64, device=device)
        # All assignments, sampled assignments, and sum of sampled mean-square expert outputs.
        self.experts = self.router.new_zeros((layers, 3, experts))
        self.attention_max = self.router.new_full((layers,), -torch.inf)

    @torch.no_grad()
    def observe_router(
        self, layer: int, inputs: torch.Tensor, result: "RouterResults", experts: "MoEBlock", padding: int
    ) -> None:
        logits = result["logits"]
        n = logits.shape[0] - padding
        if not n:
            return
        logits = logits[:n]
        ids = result["topk_ids"][:n]
        weights = result["topk_weights"][:n].float()
        p = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        self.router[layer, 0] += n
        self.router[layer, 1] += p.amax(-1).sum(dtype=torch.float64)
        self.router[layer, 2] -= torch.special.xlogy(p, p).sum(dtype=torch.float64)
        self.router[layer, 3] += logits.float().logsumexp(-1).square().sum(dtype=torch.float64)
        counts, sampled, squares = self.experts[layer].unbind()
        counts.add_(torch.bincount(ids.reshape(-1).long(), minlength=counts.numel()))

        # Reuse the actual expert kernel. A separate input row and unit gate per
        # assignment gives the unweighted expert output before Top-K combination.
        positions = torch.arange(min(n, 64), device=ids.device) * n // min(n, 64)
        selected = ids[positions]
        k = selected.shape[1]
        x = inputs.reshape(-1, inputs.shape[-1])[positions].repeat_interleave(k, dim=0)
        expert_ids = selected.reshape(-1, 1)
        unit_weights = weights.new_ones(expert_ids.shape)
        output = experts.forward_routed(
            x, expert_ids, unit_weights, result["router_weights"][positions].repeat_interleave(k, dim=0), decoding=True
        )
        index = expert_ids.flatten().long()
        sampled.add_(torch.bincount(index, minlength=counts.numel()))
        squares.index_add_(0, index, output.float().square().mean(-1).double())

    @torch.no_grad()
    def observe_attention(
        self, layer: int, q: torch.Tensor, k: torch.Tensor, boundaries: torch.Tensor, padding: int, scale: float
    ) -> None:
        """Reduce scaled, post-RoPE GQA logits over causal pairs in each packed
        document."""
        valid = q.shape[2] - padding
        ends = boundaries.tolist()
        kv_heads = k.shape[1]
        for left, right in zip(ends, ends[1:]):
            end = min(right, valid)
            for start in range(left, end, 128):
                stop = min(start + 128, end)
                # Fold query heads sharing a KV head into its matrix's row axis.
                queries = q[0, :, start:stop].float().reshape(kv_heads, -1, q.shape[-1])
                keys = k[0, :, left:stop].float().transpose(1, 2)
                scores = torch.bmm(queries, keys).view(q.shape[1], stop - start, stop - left)
                positions = torch.arange(start, stop, device=q.device)
                future = torch.arange(left, stop, device=q.device)[None, :] > positions[:, None]
                peak = scores.masked_fill_(future, -torch.inf).amax() * scale
                self.attention_max[layer] = torch.maximum(self.attention_max[layer], peak)

    def finish(self) -> dict[str, float]:
        """Reduce sufficient statistics across ranks and emit per-layer
        scalars."""
        if dist.is_initialized():
            dist.all_reduce(self.router)
            dist.all_reduce(self.experts)
            dist.all_reduce(self.attention_max, op=dist.ReduceOp.MAX)
        metrics: dict[str, float] = {}
        for i, ((n, top, entropy, lse_sq), (loads, sampled, squares), peak) in enumerate(
            zip(self.router.tolist(), self.experts.tolist(), self.attention_max.tolist(), strict=True)
        ):
            prefix = f"stability/layer{i}/"
            if peak != -math.inf:
                metrics[prefix + "max_attention_logit"] = peak
            if n:
                metrics[prefix + "top_weight_mean"] = top / n
                metrics[prefix + "routing_entropy_mean"] = entropy / n
                metrics[prefix + "router_logsumexp_rms"] = math.sqrt(lse_sq / n)
                metrics[prefix + "idle_experts"] = loads.count(0)
            rms = [math.sqrt(s / c) for c, s in zip(sampled, squares, strict=True) if c]
            metrics[prefix + "experts_sampled"] = len(rms)
            if rms:
                middle = median(rms)
                metrics[prefix + "expert_output_rms_median"] = middle
                if middle > 0:
                    metrics[prefix + "expert_output_rms_min_over_median"] = min(rms) / middle
                    metrics[prefix + "expert_output_rms_max_over_median"] = max(rms) / middle
        return metrics
