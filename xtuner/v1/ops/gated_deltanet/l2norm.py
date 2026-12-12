"""Stable length buckets for FLA 0.5.1 Q/K L2 normalization.

Only the autotune/JIT key changes. The original FLA kernels receive the real flattened row count for their launch grid,
block pointers and boundary checks. Set XTUNER_GDN_L2NORM_STABLE_BUCKET=0 before model compilation for upstream A/B.
"""

import os

import torch
import triton
from fla.modules.l2norm import l2norm_bwd as _upstream_bwd
from fla.modules.l2norm import l2norm_bwd_kernel, l2norm_fwd_kernel
from fla.modules.l2norm import l2norm_fwd as _upstream_fwd


_BUCKET_ROWS = 2048 * 32
_STABLE_KEY_VERSION = 1 << 30
_FALSE_VALUES = {"0", "false", "no", "off"}


def _stable_nb(rows: int) -> int:
    """Versioned tuning identity; never use this value as a tensor boundary.

    Floor keeps an aligned length and its small positive padding together. Bucket 1 includes [1, 131071]; subsequent
    buckets have width 65536. Negative, versioned keys cannot collide with upstream positive ceil keys, including when
    an A/B test calls both implementations in one process. FLA 0.5.1 uses NB only as an autotune key and unused
    constexpr argument.
    """
    return -(_STABLE_KEY_VERSION + max(1, rows // _BUCKET_ROWS))


def _enabled() -> bool:
    return os.environ.get("XTUNER_GDN_L2NORM_STABLE_BUCKET", "1").strip().lower() not in _FALSE_VALUES


def l2norm_fwd(
    x: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize rows with stable tuning keys and unchanged tensor boundaries.

    Args:
        x (torch.Tensor): Input with contiguous feature dimension.
        eps (float): Added squared-norm epsilon.
        output_dtype (torch.dtype | None): Optional output dtype.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Normalized output and inverse row norms.
    """
    # Preserve the upstream large-feature and empty-input paths, too.
    if not _enabled() or x.shape[-1] > 512 or x.numel() == 0:
        return _upstream_fwd(x, eps, output_dtype)
    x_shape_og = x.shape
    x = x.view(-1, x.shape[-1])
    y = torch.empty_like(x) if output_dtype is None else torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    max_fused_size = 65536 // x.element_size()
    BD = min(max_fused_size, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")
    rstd = torch.empty((T,), dtype=torch.float32, device=x.device)

    def grid(meta: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(T, meta["BT"]),)

    l2norm_fwd_kernel[grid](x=x, y=y, rstd=rstd, eps=eps, T=T, D=D, BD=BD, NB=_stable_nb(T))
    return y.view(x_shape_og), rstd.view(x_shape_og[:-1])


def l2norm_bwd(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute input gradients using the matching stable tuning key.

    Args:
        y (torch.Tensor): Saved normalized output.
        rstd (torch.Tensor): Saved inverse row norms.
        dy (torch.Tensor): Output gradient.
        eps (float): Epsilon forwarded to the upstream fallback.

    Returns:
        torch.Tensor: Input gradient with the original shape.
    """
    if not _enabled() or dy.shape[-1] > 512 or y.numel() == 0:
        return _upstream_bwd(y, rstd, dy, eps)
    y_shape_og = y.shape
    y = y.view(-1, dy.shape[-1])
    dy = dy.view(-1, dy.shape[-1])
    assert dy.shape == y.shape
    dx = torch.empty_like(y)
    T, D = y.shape[0], y.shape[-1]
    max_fused_size = 65536 // y.element_size()
    BD = min(max_fused_size, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")

    def grid(meta: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(T, meta["BT"]),)

    l2norm_bwd_kernel[grid](y=y, rstd=rstd, dy=dy, dx=dx, eps=eps, T=T, D=D, BD=BD, NB=_stable_nb(T))
    return dx.view(y_shape_og)
