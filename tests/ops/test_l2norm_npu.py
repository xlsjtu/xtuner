"""Regression tests for the runtime-length NPU l2norm."""

import pytest
import torch

from xtuner.v1.ops.gated_deltanet.l2norm_npu import (
    l2norm,
    l2norm_bwd_kernel,
    l2norm_fwd,
    l2norm_fwd_kernel,
)


try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except ImportError:
    _NPU_AVAILABLE = False


requires_npu = pytest.mark.skipif(not _NPU_AVAILABLE, reason="NPU is required")


def _reference(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The inline fp32 decomposition the GDN path falls back to."""
    return _fp32_reference(x, eps, x.dtype)


def _fp32_reference(x: torch.Tensor, eps: float = 1e-6, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Torch fp32 l2norm reference; ``dtype`` rounds the output like the op."""
    xf = x.float()
    inv_norm = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)
    y = xf * inv_norm
    return y if dtype is None else y.to(dtype)


def _fp32_bwd_reference(x: torch.Tensor, dy: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form fp32 l2norm gradient and its addend scale.

    Args:
        x (torch.Tensor): Forward input of shape ``(..., D)``.
        dy (torch.Tensor): Gradient w.r.t. the normalized output.
        eps (float): Epsilon used in the forward pass. Defaults to ``1e-6``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The fp32 gradient and, per element,
        the combined magnitude of the two subtracted terms — the scale the
        subtraction cancels against, which bounds fp32 evaluation noise.
    """
    xf = x.float()
    dyf = dy.float()
    r = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)
    y = xf * r
    s = (dyf * y).sum(dim=-1, keepdim=True)
    t1 = dyf * r
    t2 = s * y * r
    return t1 - t2, t1.abs() + t2.abs()


def _ordered_bf16_keys(t: torch.Tensor) -> torch.Tensor:
    """Map bf16 bit patterns to keys that order floats linearly by ulp."""
    t = torch.where(t == 0, torch.zeros_like(t), t)
    bits = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where(bits < 0x8000, bits + 0x8000, 0xFFFF - bits)


def _bf16_ulp_distance(got: torch.Tensor, ref: torch.Tensor) -> int:
    """Max distance in bf16 ulps between two bf16 tensors (0 = bit-identical)."""
    g = got.detach().cpu()
    r = ref.detach().cpu()
    assert torch.isfinite(g.float()).all() and torch.isfinite(r.float()).all()
    return int((_ordered_bf16_keys(g) - _ordered_bf16_keys(r)).abs().max())


def _ordered_fp32_keys(t: torch.Tensor) -> torch.Tensor:
    """Map fp32 bit patterns to keys that order floats linearly by ulp."""
    t = torch.where(t == 0, torch.zeros_like(t), t)
    bits = t.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits < 0x80000000, bits + 0x80000000, 0xFFFFFFFF - bits)


def _fp32_ulp_distance(got: torch.Tensor, ref: torch.Tensor) -> int:
    """Max distance in fp32 ulps between two fp32 tensors (0 = bit-identical)."""
    g = got.detach().cpu()
    r = ref.detach().cpu()
    assert torch.isfinite(g).all() and torch.isfinite(r).all()
    return int((_ordered_fp32_keys(g) - _ordered_fp32_keys(r)).abs().max())


def _exact_fraction(got: torch.Tensor, ref: torch.Tensor) -> float:
    """Fraction of elements that are bit-identical between two tensors."""
    return float((got.detach().cpu() == ref.detach().cpu()).float().mean())


def _triton_cache_size(kernel) -> int:
    return sum(len(entries) for entries in kernel.cache.values())


@requires_npu
class TestL2NormRuntimeLength:
    def test_forward_matches_reference(self):
        # 131072 / 131104 rows are the exact training-time row counts of the
        # k-branch l2norm (32768 / 32776 padded tokens x 4 k-heads); 2100 rows
        # crosses the BT=16 block boundary.
        shapes = [(1, 32768, 4, 128), (1, 32776, 4, 128), (3, 100, 16, 128)]
        for shape in shapes:
            x = (torch.randn(shape, device="npu") * 0.5).bfloat16()
            out = l2norm(x)
            expected = _reference(x)
            assert torch.allclose(out.float(), expected.float(), rtol=1e-3, atol=1e-3), f"shape {shape}"

    def test_backward_matches_reference(self):
        # Every shape here has a flattened row count that is a multiple of
        # BT=16; the any-T domain (trailing partial block) is pinned by
        # TestL2NormBackwardTailRows.
        shapes = [(1, 32768, 4, 128), (1, 32776, 4, 128), (3, 100, 16, 128)]
        for shape in shapes:
            x = (torch.randn(shape, device="npu") * 0.5).bfloat16().requires_grad_(True)
            out = l2norm(x)
            grad = torch.randn(shape, device="npu").bfloat16()
            (dx,) = torch.autograd.grad(out, x, grad)
            (expected,) = torch.autograd.grad(_reference(x), x, grad.float())
            assert torch.allclose(dx.float(), expected.float(), rtol=1e-2, atol=1e-2), f"shape {shape}"

    def test_backward_bitwise_vs_inline_face(self):
        # The kernel's dx mirrors the inline autograd face bitwise: the
        # correction term arrives twice through the mul-backward edges and
        # AccumulateGrad folds them in arrival order (two rounded adds).
        # Reverting the kernel to a one-round closed form must fail here.
        shapes = [(1, 32768, 4, 128), (1, 32776, 4, 128)]
        for shape in shapes:
            x = (torch.randn(shape, device="npu") * 0.5).bfloat16().requires_grad_(True)
            out = l2norm(x)
            grad = torch.randn(shape, device="npu").bfloat16()
            (dx,) = torch.autograd.grad(out, x, grad)
            x2 = x.detach().clone().requires_grad_(True)
            (expected,) = torch.autograd.grad(_reference(x2), x2, grad)
            assert torch.equal(dx, expected), shape

    def test_single_binary_across_row_counts(self):
        # The tgs-spike root cause: fla_npu's kernels inline the row count as
        # tl.constexpr, so the +8-token megabatch variant recompiled mid-run
        # (2-3s bisheng stall per kernel). A runtime-length T alone is not
        # enough — triton still specializes runtime ints by divisibility
        # class, and the variant family flips NB=cdiv(rows, 2048) from
        # 256/64 (div-16) to 257/65 (odd), which recompiled a second binary
        # With T do_not_specialize'd (and the dead NB dropped),
        # every row count must share exactly one binary per kernel. The row
        # counts must include a non-div-16 value or the divisibility class
        # never changes and the assertion cannot detect a dropped
        # do_not_specialize: 5001 tokens x 4 heads = 20004 rows.
        l2norm(torch.randn(1, 32768, 4, 128, device="npu").bfloat16())
        fwd_before = _triton_cache_size(l2norm_fwd_kernel)
        bwd_before = _triton_cache_size(l2norm_bwd_kernel)
        for tokens in (32776, 32780, 32772):
            l2norm(torch.randn(1, tokens, 4, 128, device="npu").bfloat16())
        x = torch.randn(1, 5001, 4, 128, device="npu").bfloat16().requires_grad_(True)
        # The backward runs on a T % BT != 0 row count purely to pin the
        # compile behavior — dx correctness for trailing partial blocks is
        # asserted by TestL2NormBackwardTailRows, not here.
        torch.autograd.grad(l2norm(x), x, torch.randn(1, 5001, 4, 128, device="npu").bfloat16())
        # Before/after deltas, not absolute counts: the fp32-parity tests
        # compile further dtype signatures into the same cache, and only
        # "row-count variation compiles nothing new" is the incident guard.
        assert _triton_cache_size(l2norm_fwd_kernel) == fwd_before
        assert _triton_cache_size(l2norm_bwd_kernel) == bwd_before


@requires_npu
class TestL2NormBackwardTailRows:
    """The backward must write every row, including a trailing partial block.

    The bwd task split used ``T // BT``, so a flattened row count that is
    not a multiple of BT=16 left the last ``T % BT`` rows of ``dx`` as
    stale ``empty_like`` memory — the same defect fla_npu's blocked
    backward carries (upstream fla_npu issue #958). Production row counts
    (B*T*32 heads) always satisfy the multiple, so the bug was latent
    there; these cases pin the fixed any-T domain.
    """

    def test_partial_tail_block_rows_are_written(self):
        # 15 rows: the old floor split wrote nothing at all; 20 rows: it
        # wrote only the first 16. NaN-poisoning the allocator first makes
        # any unwritten row surface as NaN instead of recycled garbage.
        for rows in (15, 20):
            junk = [torch.full((rows, 128), float("nan"), device="npu", dtype=torch.bfloat16) for _ in range(4)]
            del junk
            x = (torch.randn(rows, 128, device="npu") * 0.5).bfloat16().requires_grad_(True)
            dy = torch.randn(rows, 128, device="npu").bfloat16()
            (dx,) = torch.autograd.grad(l2norm(x), x, dy)
            ref, scale = _fp32_bwd_reference(x.detach(), dy)
            ref = ref.to(torch.bfloat16)
            assert torch.isfinite(dx.float()).all(), rows
            assert _exact_fraction(dx, ref) >= 0.999, rows
            bound = 2.0**-6 * ref.float().abs() + 2.0**-12 * scale
            assert ((dx.float() - ref.float()).abs() <= bound).all(), rows


@requires_npu
class TestL2NormFp32Parity:
    """fp32-reference parity of the l2norm op against torch fp32 math.

    The forward carries the whole normalization in float32 and rounds once
    at the store, so it must land within one output-dtype ulp of the fp32
    reference.  The backward is likewise evaluated entirely in float32 on
    the unrounded rows.  Near cancellation its two subtracted terms nearly
    cancel while their scale stays large, which makes plain ulp and
    relative checks meaningless there, so backward parity is asserted with
    a tolerance that scales with the addend magnitudes plus a
    bit-identical-fraction floor that the previous bf16 backward — which
    reused the rounded forward output and sat 1-2 ulp low on ~8% of
    elements (exact fraction 0.92) — cannot meet.
    """

    # Training row counts of the GDN q/k l2norm, plus small shapes whose
    # flattened row counts are and are not multiples of BT=16 — the latter
    # push a trailing partial block through the full fp32 parity bounds
    # (see TestL2NormBackwardTailRows).
    SHAPES = [(1, 32768, 4, 128), (1, 32776, 4, 128), (3, 100, 16, 128), (5, 3, 1, 128), (7, 1, 2, 64)]

    def test_forward_bf16_within_one_ulp_of_fp32_reference(self):
        for shape in self.SHAPES:
            x = (torch.randn(shape, device="npu") * 0.5).bfloat16()
            got = l2norm(x)
            ref = _fp32_reference(x, dtype=torch.bfloat16)
            assert _bf16_ulp_distance(got, ref) <= 1, f"shape {shape}"
            assert _exact_fraction(got, ref) >= 0.99, f"shape {shape}"

    def test_forward_fp32_output_within_fp32_noise_of_reference(self):
        for shape in self.SHAPES:
            x = (torch.randn(shape, device="npu") * 0.5).bfloat16()
            got = l2norm(x, output_dtype=torch.float32)
            ref = _fp32_reference(x)
            assert _fp32_ulp_distance(got, ref) <= 8, f"shape {shape}"

    def test_backward_bf16_matches_closed_form_rounded_once(self):
        # torch autograd on a bf16 leaf casts the gradient back to bf16 and
        # evaluates the chain rule op-by-op, so it cannot serve as a tight
        # fp32 reference; the closed form can. Its formula is cross-checked
        # against autograd by test_backward_matches_reference at loose
        # tolerance.
        for shape in self.SHAPES:
            x = (torch.randn(shape, device="npu") * 0.5).bfloat16().requires_grad_(True)
            dy = torch.randn(shape, device="npu").bfloat16()
            (dx,) = torch.autograd.grad(l2norm(x), x, dy)
            ref, scale = _fp32_bwd_reference(x, dy)
            ref = ref.to(torch.bfloat16)
            assert _exact_fraction(dx, ref) >= 0.999, f"shape {shape}"
            bound = 2.0**-6 * ref.float().abs() + 2.0**-12 * scale
            assert ((dx.float() - ref.float()).abs() <= bound).all(), f"shape {shape}"

    def test_fp32_end_to_end_within_fp32_noise_of_reference(self):
        # Full-fp32 path (fp32 input, output and gradient). Autograd casts
        # leaf gradients back to the leaf dtype, so the fp32 gradient
        # requires an fp32 leaf.
        for shape in self.SHAPES:
            x = (torch.randn(shape, device="npu") * 0.5).float().requires_grad_(True)
            dy = torch.randn(shape, device="npu").float()
            (dx,) = torch.autograd.grad(l2norm(x), x, dy)
            ref, scale = _fp32_bwd_reference(x, dy)
            bound = 2.0**-12 * ref.abs() + 2.0**-11 * scale
            assert ((dx - ref).abs() <= bound).all(), f"shape {shape}"
            assert _fp32_ulp_distance(l2norm(x), _fp32_reference(x)) <= 8, f"shape {shape}"


@requires_npu
class TestL2NormDelegateLargeD:
    """D > 512 coverage for the fla_npu per-row delegate branch.

    The delegate's backward contract takes the forward output, so the
    branch recomputes it from the saved input and rstd; the recompute must
    be bit-exact against the forward output for the swap to be transparent
    (the delegate gradient itself is the wheel's kernel).
    """

    def test_delegate_recompute_bit_exact_and_gradient(self):
        shape = (1, 16, 1, 1024)
        for dtype in (torch.bfloat16, torch.float32):
            x = (torch.randn(shape, device="npu") * 0.5).to(dtype).requires_grad_(True)
            y, rstd = l2norm_fwd(x)
            recomputed = (x.view(-1, x.shape[-1]).float() * rstd.reshape(-1, 1)).to(dtype)
            assert torch.equal(y, recomputed.view(shape))
            dy = torch.randn(shape, device="npu").to(dtype)
            (dx,) = torch.autograd.grad(l2norm(x), x, dy)
            ref, _ = _fp32_bwd_reference(x.detach(), dy)
            assert torch.allclose(dx.float(), ref.float(), rtol=1e-2, atol=1e-2)
