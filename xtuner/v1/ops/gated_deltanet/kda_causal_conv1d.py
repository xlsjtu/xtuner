# Copyright (c) OpenMMLab. All rights reserved.
"""Optional graph boundary for FLA's stateless training convolution.

FLA prepares data-dependent packed-document chunk indices in Python. Keep that preparation inside opaque
forward/backward ops so fullgraph callers can retain symbolic boundary-tensor lengths. The kernels and their gradient
reductions are FLA 0.4.2's existing Triton implementation; no compiler options are changed globally.
"""

from typing import Any

import torch


def _fla_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    activation: str,
) -> torch.Tensor:
    from fla.modules.conv.triton import causal_conv1d_fwd

    output, _ = causal_conv1d_fwd(
        x=x, weight=weight, bias=bias, residual=None, activation=activation, cu_seqlens=cu_seqlens
    )
    return output


def _fla_backward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    activation: str,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from fla.modules.conv.triton import causal_conv1d_bwd

    dx, dw, db, _, _ = causal_conv1d_bwd(
        x=x, dy=dy, dht=None, weight=weight, bias=bias, activation=activation, cu_seqlens=cu_seqlens
    )
    return dx, dw, db


@torch.library.custom_op("xtuner::kda_causal_conv1d_fwd", mutates_args=())
def _forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    activation: str,
) -> torch.Tensor:
    return _fla_forward(x, weight, bias, cu_seqlens, activation)


@_forward.register_fake
def _forward_fake(x, weight, bias, cu_seqlens, activation):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op(
    "xtuner::kda_causal_conv1d_bwd",
    mutates_args=(),
    schema="(Tensor x, Tensor weight, Tensor? bias, Tensor? cu_seqlens, str activation, Tensor dy) -> (Tensor, Tensor, Tensor?)",
)
def _backward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    activation: str,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _fla_backward(x, weight, bias, cu_seqlens, activation, dy)


@_backward.register_fake
def _backward_fake(x, weight, bias, cu_seqlens, activation, dy):
    return torch.empty_like(x), torch.empty_like(weight), None if bias is None else torch.empty_like(bias)


def _setup_context(ctx: Any, inputs: tuple, output: torch.Tensor) -> None:
    x, weight, bias, cu_seqlens, activation = inputs
    ctx.save_for_backward(x, weight, bias, cu_seqlens)
    ctx.activation = activation


def _autograd_backward(ctx: Any, dy: torch.Tensor) -> tuple:
    x, weight, bias, cu_seqlens = ctx.saved_tensors
    dx, dw, db = _backward(x, weight, bias, cu_seqlens, ctx.activation, dy.contiguous())
    return dx, dw, db, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)


def causal_conv1d_training(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    activation: str,
) -> torch.Tensor:
    """FLA Triton convolution without cache, residual or returned final state.

    This matches KDA's training path, including SP's materialized weight slice. Inference/cache and alternate FLA
    backends retain the default entrypoint.
    """
    return _forward(x, weight.contiguous(), None if bias is None else bias.contiguous(), cu_seqlens, activation)
