"""Configuration for optional LongCat input n-gram embeddings."""

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self


class LongCatNgramConfig(BaseModel):
    """LongCat architecture and owner-table optimization settings.

    Args:
        max_order (int): Largest n-gram order, including the current token.
        num_subtables (int): Independent tables per n-gram order.
        vocab_size_ratio (float | None): Table rows relative to the hash vocabulary.
        table_parameter_budget (int | None): Alternative capacity in table parameters.
        embedding_dim (int | None): Explicit row width; None uses the official floor-width rule.
        amplification (str): Scaling applied after the official averaged fusion.
        table_lr_multiplier (float): Table learning rate relative to the backbone.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_order: int = Field(default=4, ge=2)
    num_subtables: int = Field(default=4, ge=1)
    vocab_size_ratio: float | None = Field(default=78.0, gt=0, allow_inf_nan=False)
    table_parameter_budget: int | None = Field(default=None, gt=0)
    embedding_dim: int | None = Field(default=None, ge=1)
    amplification: Literal["none", "sqrt_hidden", "layernorm"] = "sqrt_hidden"
    norm_epsilon: float = Field(default=1e-5, gt=0, allow_inf_nan=False)
    table_lr_multiplier: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    table_weight_decay: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    table_grad_clip_mode: Literal["separate", "joint"] = "separate"
    init_std: float = Field(default=0.02, gt=0, allow_inf_nan=False)
    seed: int = Field(default=1234, ge=0)
    warm_start_from_vanilla: bool = False

    @model_validator(mode="after")
    def validate_capacity(self) -> Self:
        """Select exactly one capacity mode after resolving the default
        ratio."""
        if (self.vocab_size_ratio is None) == (self.table_parameter_budget is None):
            raise ValueError("Specify exactly one of vocab_size_ratio and table_parameter_budget.")
        return self

    @property
    def table_count(self) -> int:
        """Number of logical tables."""
        return (self.max_order - 1) * self.num_subtables

    def table_shape(self, vocab_size: int, hidden_size: int) -> tuple[tuple[int, ...], int]:
        """Resolve the selected row width and budgeted odd-offset row counts.

        Args:
            vocab_size (int): Fixed hash vocabulary, independent of parallel padding.
            hidden_size (int): Backbone embedding width.

        Returns:
            tuple: Logical table row counts and their common embedding width.
        """
        count = self.table_count
        width = hidden_size // count if self.embedding_dim is None else self.embedding_dim
        if vocab_size < 2 or hidden_size < 1 or width < 1:
            raise ValueError("LongCat requires vocabulary >= 2 and positive hidden/table widths.")
        if self.table_parameter_budget is not None:
            base = (self.table_parameter_budget // width - count * count) // count
        else:
            assert self.vocab_size_ratio is not None
            base = math.floor(self.vocab_size_ratio * vocab_size)
        if base < 1:
            raise ValueError("The LongCat table parameter budget is too small.")
        rows = tuple(base + 2 * i + 1 for i in range(count))
        if max(rows) * vocab_size * 2 >= 2**63:
            raise ValueError("LongCat hash multiplication must fit int64.")
        return rows, width

    @model_validator(mode="before")
    @classmethod
    def _resolve_capacity(cls, value: Any) -> Any:
        # A budget-only constructor selects budget mode. An explicitly supplied
        # ratio and budget still conflict, even when the ratio equals 78.
        if isinstance(value, dict) and value.get("table_parameter_budget") is not None:
            if "vocab_size_ratio" not in value:
                return {**value, "vocab_size_ratio": None}
        return value
