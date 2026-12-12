# Copyright (c) OpenMMLab. All rights reserved.
"""FSDP-aware FLA ``FusedRMSNormGated`` shared by GatedDeltaNet and KDA."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


_fused_rms_norm_gated_import_error: BaseException | None = None
has_fused_rms_norm_gated = False


def gated_rms_norm_gain_to_gamma(gain: torch.Tensor) -> torch.Tensor:
    """Explicitly convert a selected direct-gain weight to stored gamma.

    The caller must select the matching zero-centered config and checkpoint key. This returns a new tensor without
    changing the input or any optimizer state; changing weight-decay semantics is not an exact training resume.
    """
    if not gain.is_floating_point():
        raise TypeError("gated RMSNorm gain must be floating point")
    return gain - 1.0


class FusedRMSNormGated(nn.Module):
    """Typed stand-in used when ``fla`` is not installed.

    The ``try`` block below replaces this class with the FLA subclass. Keeping a
    real class here lets mypy treat the name as callable and as an ``isinstance``
    target; assigning ``None`` made every later attribute in ``__init__`` untyped.
    """

    weight: nn.Parameter | None
    bias: nn.Parameter | None
    eps: float
    activation: str

    def __init__(
        self,
        hidden_size: int,
        elementwise_affine: bool = True,
        eps: float = 1e-5,
        activation: str = "swish",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        *,
        type: Literal["default", "zero_centered"] = "default",
    ) -> None:
        super().__init__()
        if type not in ("default", "zero_centered"):
            raise ValueError(f"Unsupported RMSNorm type: {type}")
        del hidden_size, elementwise_affine, device, dtype
        self.eps = eps
        self.activation = activation
        self._type = type
        self.zero_centered = type == "zero_centered"

    def forward(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del x, g, residual, prenorm, residual_in_fp32
        raise RuntimeError("Please install fla (`pip install -U fla-core`)")


try:
    from fla.modules import FusedRMSNormGated as FLA_FusedRMSNormGated

    from .dtensor import dtensor_to_local
    from .rms_norm_gated import rms_norm_gated

    class FusedRMSNormGated(FLA_FusedRMSNormGated):  # type: ignore[no-redef]
        """Gated RMSNorm with optional stored gamma and effective gain ``1 +
        gamma``.

        The default retains direct-gain weights and existing state keys. Loading a direct-gain checkpoint in gamma mode
        requires explicit conversion.
        """

        def __init__(
            self,
            hidden_size: int,
            elementwise_affine: bool = True,
            eps: float = 1e-5,
            activation: str = "swish",
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
            *,
            type: Literal["default", "zero_centered"] = "default",
        ) -> None:
            if type not in ("default", "zero_centered"):
                raise ValueError(f"Unsupported RMSNorm type: {type}")
            super().__init__(
                hidden_size,
                elementwise_affine=elementwise_affine,
                eps=eps,
                activation=activation,
                device=device,
                dtype=dtype,
            )
            self._type = type
            self.zero_centered = type == "zero_centered"
            if self.zero_centered and self.weight is not None:
                nn.init.zeros_(self.weight)

        def reset_parameters(self) -> None:
            super().reset_parameters()
            if getattr(self, "zero_centered", False) and self.weight is not None:
                nn.init.zeros_(self.weight)

        def forward(
            self,
            x: torch.Tensor,
            g: torch.Tensor,
            residual: torch.Tensor | None = None,
            prenorm: bool = False,
            residual_in_fp32: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            weight = None if self.weight is None else dtensor_to_local(self.weight)
            if self.zero_centered and weight is not None:
                weight = weight.float() + 1.0
            return rms_norm_gated(
                x,
                g,
                weight,
                self.bias,
                self.activation,
                residual=residual,
                eps=self.eps,
                prenorm=prenorm,
                residual_in_fp32=residual_in_fp32,
            )

    has_fused_rms_norm_gated = True
except (ImportError, ModuleNotFoundError) as e:
    _fused_rms_norm_gated_import_error = e
