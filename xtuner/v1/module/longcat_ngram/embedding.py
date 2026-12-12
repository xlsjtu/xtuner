# LongCat polynomial hashing and fusion: Meituan, MIT license.
# Adapted from ByteFoundry; see docs/design/model/longcat_ngram.md.
"""Stateless LongCat hashing and input fusion shared by Dense and MoE."""

import hashlib
import json
import math
from functools import partial
from typing import Any, cast

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from xtuner.v1.module.linear import build_linear

from .config import LongCatNgramConfig
from .table import NgramTable


def ngram_ids(
    tokens: torch.Tensor,
    vocab_size: int,
    rows: tuple[int, ...],
    max_order: int,
    num_subtables: int,
    eos_token_id: int,
    document_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hash raw token IDs with EOS and explicit document-boundary resets.

    Args:
        tokens (Tensor): Batch-major token IDs, including any supplied history.
        vocab_size (int): Fixed base of the polynomial hash.
        rows (tuple): Logical table sizes, in order-major/subtable-minor order.
        max_order (int): Largest n-gram order.
        num_subtables (int): Tables per order.
        eos_token_id (int): EOS belongs to the preceding document.
        document_starts (Tensor | None): Boolean mask matching tokens.

    Returns:
        Tensor: Global packed-table row IDs, shaped [batch, sequence, tables].
    """
    if tokens.ndim != 2 or len(rows) != (max_order - 1) * num_subtables:
        raise ValueError("LongCat expects [batch, sequence] IDs and a consistent table layout.")
    boundary = torch.zeros_like(tokens, dtype=torch.bool)
    if document_starts is not None:
        if document_starts.shape != tokens.shape:
            raise ValueError("Document boundaries must match token shape.")
        boundary |= document_starts.to(device=tokens.device, dtype=torch.bool)
    boundary[:, 1:] |= tokens[:, :-1] == eos_token_id
    segments = boundary.long().cumsum(1)
    shifted = [tokens.long()]
    for lag in range(1, max_order):
        previous = torch.zeros_like(tokens, dtype=torch.long)
        if lag < tokens.shape[1]:
            previous[:, lag:] = tokens[:, :-lag] * (segments[:, lag:] == segments[:, :-lag])
        shifted.append(previous)
    indices, offset = [], 0
    for index, size in enumerate(rows):
        value = shifted[0].remainder(size)
        for lag in range(1, index // num_subtables + 2):
            value = (value + shifted[lag] * pow(vocab_size, lag, size)).remainder(size)
        indices.append(value + offset)
        offset += size
    return torch.stack(indices, dim=-1)


class LongCatNgramEmbedding(nn.Module):
    """Optional input module, leaving the base embedding and tied head intact.

    Args:
        config (LongCatNgramConfig): Architecture and table optimization settings.
        vocab_size (int): Target model's fixed hash vocabulary.
        hidden_size (int): Target hidden width.
        eos_token_id (int): Token that ends a document.
        pad_token_id (int | None): Optional frozen hash row in each logical table.
    """

    def __init__(
        self,
        config: LongCatNgramConfig,
        vocab_size: int,
        hidden_size: int,
        eos_token_id: int,
        pad_token_id: int | None = None,
    ) -> None:
        super().__init__()
        self.config, self.vocab_size, self.hidden_size = config, vocab_size, hidden_size
        self.eos_token_id, self.pad_token_id = eos_token_id, pad_token_id
        self.rows, self.width = config.table_shape(vocab_size, hidden_size)
        if not 0 <= eos_token_id < vocab_size:
            raise ValueError("LongCat requires an EOS ID within the hash vocabulary.")
        if pad_token_id is not None and not 0 <= pad_token_id < min(self.rows):
            raise ValueError("pad_token_id must fit every LongCat subtable.")
        self.table = NgramTable(sum(self.rows), self.width, config.seed, config.init_std)
        self.table.padding_rows = self._padding_rows()
        self.projections = nn.ModuleList(build_linear(self.width, hidden_size, bias=False) for _ in self.rows)
        self.output_norm = (
            _LayerNorm(hidden_size, eps=config.norm_epsilon) if config.amplification == "layernorm" else nn.Identity()
        )
        self.scale = math.sqrt(hidden_size) if config.amplification == "sqrt_hidden" else 1.0
        self.register_buffer("architecture_fingerprint", self._fingerprint(), persistent=True)

    def architecture(self) -> dict[str, Any]:
        """Return the forward contract, independent of storage and optimizer
        settings."""
        return {
            "hash": "longcat-polynomial-packed-v1",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "max_order": self.config.max_order,
            "num_subtables": self.config.num_subtables,
            "rows": list(self.rows),
            "width": self.width,
            "amplification": self.config.amplification,
            "norm_epsilon": self.config.norm_epsilon,
            "fusion": "sequential",
        }

    def initialize(self) -> None:
        """Initialize owner-local rows and small projections after
        materialization."""
        self.table.initialize(self.config.seed, self.config.init_std, self._padding_rows())
        with torch.no_grad():
            for projection in self.projections:
                nn.init.normal_(projection.weight, std=self.config.init_std)
            if isinstance(self.output_norm, nn.LayerNorm):
                self.output_norm.reset_parameters()

    def init_extra_weights(self) -> set[str]:
        """Initialize small projections through XTuner's DTensor-aware
        protocol."""
        from xtuner.v1.utils.init_weight import init_params

        initialized = set()
        with torch.no_grad():
            for index, projection in enumerate(self.projections):
                init_params(projection.weight, partial(nn.init.normal_, std=self.config.init_std))
                initialized.add(f"projections.{index}.weight")
            if isinstance(self.output_norm, nn.LayerNorm):
                init_params(self.output_norm.weight, nn.init.ones_)
                init_params(self.output_norm.bias, nn.init.zeros_)
                initialized.update(("output_norm.weight", "output_norm.bias"))
        return initialized

    def hash(self, tokens: torch.Tensor, document_starts: torch.Tensor | None = None) -> torch.Tensor:
        """Compute globally addressed n-gram row IDs."""
        return ngram_ids(
            tokens,
            self.vocab_size,
            self.rows,
            self.config.max_order,
            self.config.num_subtables,
            self.eos_token_id,
            document_starts,
        )

    def fuse(self, base: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Project and add in the released HF order, then apply explicit
        amplification."""
        result = base
        for index, projection in enumerate(self.projections):
            result = result + projection(rows[..., index, :].to(projection.weight.dtype))
        return self.output_norm(result / (1 + len(self.rows))) * self.scale

    def forward(self, base: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Fuse already-hashed token rows with unmodified base embeddings."""
        rows = self.table(ids, base.dtype)
        if self.pad_token_id is not None:
            offsets = ids.new_tensor(self._padding_rows())
            rows = rows.masked_fill((ids == offsets).unsqueeze(-1), 0)
        return self.fuse(base, rows)

    def _padding_rows(self) -> tuple[int, ...]:
        if self.pad_token_id is None:
            return ()
        offset, result = 0, []
        for rows in self.rows:
            result.append(offset + self.pad_token_id)
            offset += rows
        return tuple(result)

    def _fingerprint(self) -> torch.Tensor:
        digest = hashlib.sha256(json.dumps(self.architecture(), sort_keys=True).encode()).digest()
        return torch.tensor(list(digest), dtype=torch.uint8, device="cpu")

    def _apply(self, fn: Any, recurse: bool = True) -> "LongCatNgramEmbedding":
        super()._apply(fn, recurse=recurse)
        # Like rotary constants, this buffer must survive meta -> empty materialization.
        self.architecture_fingerprint = self._fingerprint().to(cast(torch.Tensor, self.projections[0].weight).device)
        return self

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any) -> None:
        fingerprint = state_dict.get(prefix + "architecture_fingerprint")
        if fingerprint is not None and not torch.equal(fingerprint.cpu(), self._fingerprint()):
            raise ValueError("LongCat checkpoint architecture differs from the configured hash/fusion contract.")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class _LayerNorm(nn.LayerNorm):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Normalize local activations using parameters replicated across EP
        ranks.

        Returns:
            Tensor: Normalized local activations with autograd linked to the DTensors.
        """
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        bias = self.bias.to_local() if isinstance(self.bias, DTensor) else self.bias
        return F.layer_norm(input, self.normalized_shape, weight, bias, self.eps)
