"""Sample LongCat input contributions using ByteFoundry's n-gram metric
definitions."""

from functools import partial
from pathlib import Path
from typing import cast

import torch
import torch.distributed as dist
from torch import nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.longcat_ngram import LongCatNgramEmbedding

from .ngram_usage import NgramUsage


class NgramMetrics:
    """Observe the first local microbatch every N optimizer steps, before
    recomputation."""

    sample_size = 256
    checkpoint_name = "longcat_ngram_metrics.npz"

    def __init__(self, model: nn.Module, interval: int):
        embedding = getattr(model, "longcat_ngram", None)
        if not isinstance(embedding, LongCatNgramEmbedding):
            raise ValueError("N-gram metrics require a LongCat input embedding")
        self.embedding = embedding
        self.interval = interval
        self.order = embedding.config.max_order
        self.split = embedding.config.num_subtables
        self.device = cast(torch.Tensor, embedding.projections[0].weight).device
        writer = not dist.is_initialized() or dist.get_rank() == 0
        self.usage = NgramUsage(embedding.architecture(), embedding.rows) if writer else None
        self.step = 0
        self.end_step()
        attention = cast(nn.Module, cast(nn.ModuleDict, model.layers)["0"].self_attn)
        self.hooks = [
            model.register_forward_pre_hook(self._enter, with_kwargs=True),
            model.register_forward_hook(self._leave, with_kwargs=True, always_call=True),
            embedding.register_forward_pre_hook(self._begin),
            embedding.register_forward_hook(self._fused),
            attention.register_forward_hook(self._attention),
            *[
                projection.register_forward_hook(partial(self._projection, index))
                for index, projection in enumerate(embedding.projections)
            ],
        ]

    def begin_step(self, step: int) -> None:
        self.end_step()
        self.step = step
        self.enabled = step % self.interval == 0

    def end_step(self) -> None:
        self.enabled = False
        self.sampled = False
        self.in_forward = False
        self.collecting = False
        self.awaiting_attention = False
        self.sequence = None
        self.positions = None
        self.order_sum: torch.Tensor | None = None
        self.squares: list[torch.Tensor] = []
        self.usage_sample = None

    def _enter(self, module, args, kwargs) -> None:
        self.in_forward = self.enabled and module.training and torch.is_grad_enabled()
        if self.in_forward and not self.sampled:
            contexts = kwargs.get("seq_ctx", args[0] if args else None)
            self.sequence = contexts[0] if isinstance(contexts, list) else contexts

    def _leave(self, module, args, kwargs, output) -> None:
        self.in_forward = False
        self.sequence = None

    def _sample(self, value: torch.Tensor) -> torch.Tensor:
        # Select before casting and retain only detached sampled positions.
        return value.detach().flatten(0, 1)[self.positions].float()

    @torch.no_grad()
    def _begin(self, module, inputs) -> None:
        if not self.in_forward or self.sampled:
            return
        seq = self.sequence
        if not isinstance(seq, SequenceContext):
            raise ValueError("N-gram metrics need the model's input SequenceContext")
        base, ids = inputs
        valid = seq.mask.flatten().nonzero().flatten()
        count = min(self.sample_size, valid.numel())
        self.sampled = True
        if not count:
            return
        self.positions = valid[torch.arange(count, device=valid.device) * valid.numel() // count]
        self.collecting = True
        self.squares = [self._sample(base).square().sum()]

        # Preserve explicit packed-document boundaries, EOS resets and SP history.
        tokens = seq.raw_input_ids
        boundaries = torch.zeros_like(tokens, dtype=torch.bool)
        starts = seq.cu_seq_lens_q[:-1].long()
        boundaries[:, starts[starts < tokens.shape[1]]] = True
        boundaries[:, 1:] |= tokens[:, :-1] == module.eos_token_id
        segments = boundaries.long().cumsum(1)
        batch = self.positions // base.shape[1]
        current = self.positions % base.shape[1] + seq._shard_start
        history_positions = current[:, None] - torch.arange(self.order, device=tokens.device)
        previous = history_positions.clamp_min(0)
        same_document = segments[batch[:, None], previous] == segments[batch, current].unsqueeze(-1)
        history = tokens[batch[:, None], previous].masked_fill((history_positions < 0) | ~same_document, 0)
        self.usage_sample = torch.full(
            (self.sample_size, self.order + len(module.rows)), -1, dtype=torch.long, device=ids.device
        )
        self.usage_sample[:count] = torch.cat((history, ids.flatten(0, 1)[self.positions]), dim=1)

    @torch.no_grad()
    def _projection(self, index, module, inputs, output) -> None:
        if not self.in_forward or not self.collecting:
            return
        sample = self._sample(output)
        if index % self.split == 0:
            self.order_sum = sample
        else:
            assert self.order_sum is not None
            self.order_sum.add_(sample)
        if (index + 1) % self.split == 0:
            assert self.order_sum is not None
            self.squares.append(self.order_sum.square().sum())
            self.order_sum = None

    @torch.no_grad()
    def _fused(self, module, inputs, output) -> None:
        if self.in_forward and self.collecting:
            self.squares.append(self._sample(output).square().sum())
            self.collecting = False
            self.awaiting_attention = True

    @torch.no_grad()
    def _attention(self, module, inputs, output) -> None:
        if self.in_forward and self.awaiting_attention:
            # NCP may pack several microbatches into this first tower invocation.
            # The sampled first sequence starts at offset zero in that tensor.
            self.squares.append(self._sample(output["projected_output"]).square().sum())
            self.awaiting_attention = False

    @torch.no_grad()
    def finish(self) -> dict[str, float]:
        if not self.enabled:
            return {}
        if self.collecting or self.awaiting_attention:
            raise RuntimeError("N-gram metrics are missing a fusion or first-attention output")
        self.enabled = False
        squares = torch.zeros(self.order + 2, device=self.device, dtype=torch.float64)
        if self.squares:
            squares.copy_(torch.stack(self.squares))
        sample = self.usage_sample
        if sample is None:
            sample = torch.full(
                (self.sample_size, self.order + len(self.embedding.rows)),
                -1,
                dtype=torch.long,
                device=self.device,
            )
        samples = [sample]
        if dist.is_initialized():
            dist.all_reduce(squares)
            samples = [torch.empty_like(sample) for _ in range(dist.get_world_size())]
            dist.all_gather(samples, sample)
        values = {}
        if squares[0] > 0:
            values.update(
                {
                    f"ngram_{order}_rms_ratio": (squares[order - 1] / squares[0]).sqrt().item()
                    for order in range(2, self.order + 1)
                }
            )
        if squares[-2] > 0:
            values["first_attention_input_rms_ratio"] = (squares[-1] / squares[-2]).sqrt().item()
        if self.usage is not None:
            usage = self.usage.update(torch.cat(samples).cpu().numpy(), self.step)
            values.update({key.removeprefix("engram/"): value for key, value in usage.items()})
        self.squares = []
        self.usage_sample = None
        return values

    def save_checkpoint(self, directory: Path) -> None:
        if self.usage is not None:
            self.usage.save(directory / self.checkpoint_name, self.usage.snapshot())

    def restore_checkpoint(self, directory: Path | str | None, step: int) -> None:
        if self.usage is not None:
            self.usage = NgramUsage(self.embedding.architecture(), self.embedding.rows, start_step=step)
            path = Path(directory) / self.checkpoint_name if directory is not None else None
            if path is not None and path.exists():
                self.usage.restore(path)
                if self.usage.last_step > step:
                    raise ValueError("N-gram metrics are newer than the training checkpoint")

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.end_step()
