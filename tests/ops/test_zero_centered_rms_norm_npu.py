"""Parity and routing tests for the NPU zero-centered RMSNorm route.

The route under test is the fused triton kernel pair in
``xtuner/v1/ops/rms_norm/npu_zero_centered.py``: ``rsqrt(mean(x^2) + eps)``
in fp32, the ``(weight + 1)`` gamma add rounded in the weight's dtype
before the fp32 upcast (the eager ``effective_weight`` order), and a single
round at the output. The backward has two faces selected verbatim by the
``two_round`` flag: the default 1-round face (both grad branches in fp32,
one round on their sum; bitwise-equal to the ATen ``F.rms_norm`` composite
behind ``rms_norm_native_backward`` at every admitted width) and the
legacy 2-round face (each branch rounded to bf16 before the add;
bitwise-equal to ``eager_zero_rms_norm`` at every width). It
serves the ``ZeroCenteredRMSNorm`` (out_norm), ``MuddRMSNorm`` and GDN
input-norm faces through the ``XTUNER_NPU_FUSED_ZC_NORM`` knob (default
on). An fp32 weight, a non-admitted width or an fp32 input disengages into
an eager expression that mirrors the effective face.
A last-dim slice view at an admitted width (the MLA ``kv_norm`` input
split out of a fused kv projection, row stride wider than the norm width)
engages the fused arm through a runtime row stride; transposed layouts
still disengage.

Characterization (NPU, bf16 activations, seed 44):
- The kernel path engages only for bf16 x/w at admitted widths
  {512, 1024, 1536, 2048, 4096}. On those shapes the forward is
  bitwise-equal to the eager reference face -- production shapes, masked
  tails, the nprogs clamp, sigma sweeps and adversarial gammas probed
  (the D=4096 ``tl.sum`` reduction tree matches the aclnn mean
  tree exactly). Width 1536 carries its own reduction face: aclnnMean
  scales every squared element by fp32(1/D) *before* reducing, and the
  1536-wide aclnn reduce lane-accumulates three 512-wide vector chunks
  left-assoc before one 512-lane tree, so the kernel replicates that
  order instead of the padded 2048-lane tree (which fails bitwise at
  8192 rows); ``1/D`` is passed in as a runtime fp32 argument so the
  constant carries torch's double-rounded value.
- dx matches the selected face bitwise: the default 1-round face equals
  the ``F.rms_norm`` composite at every admitted width, and the 2-round
  face (via ``two_round=True``) equals the eager two-upcast face
  (two-branch
  rewrite: the kernel evaluates the
  product-path and mean/square-path grads separately; the square
  backward's ``x.pow(1)`` is exp(log(|x|)) with the sign re-applied). The
  cancellation-aware bound
  ``|got-ref| <= 2^-6|ref| + 2^-7(|dy*gamma*rstd| + |x*r^3*b/D|)`` is
  kept as a weaker structural check for the non-admitted fallbacks. dw
  is a deterministic fp32 per-program-partials reduction that differs
  from the eager autograd chain only by reduction order (per-program
  partials + ``sum(0)`` vs a single aclnn reduce), so the dw bounds are
  reduction-order grades, not bitwise pins.
- The fallback path mirrors the effective face, so the disengaged arm IS
  the OFF face; at fp32 weights its gamma add is value-identical to the
  native fp32-add chain (``native_zero_centered_rms_norm``).
- The gamma connection is the production bf16-first add: with a bf16
  weight the route is bitwise-equal to the eager face and differs from the
  fp32-add native chain (a 2^-10 weight shows the separation:
  bf16(1 + 2^-10) == 1.0 while fp32 keeps the correction).
- Module faces (ZeroCenteredRMSNorm, MuddRMSNorm, GatedDeltaNetInputRMSNorm
  in both its default torch and fused-env dispatch) route through
  ``npu_zero_centered_rms_norm`` and stay bitwise-equal to the reference
  face on fp32 weights.
- Double backward is supported: under ``create_graph=True`` the backward
  switches to an autograd-trackable eager fp32 formulation with the same
  op order, which the engine differentiates again.
- The self-test probes every admitted width (forward, backward and
  single-sided pruned tiles) under ``torch.enable_grad``, so a compile
  regression on one tile shape
  downgrades the arm instead of failing at the first production call, and
  a first call under a global no_grad context no longer downgrades the
  fused route (the old vendor-arm weakness, pinned as fixed below); a
  failing probe downgrades and caches the verdict for the process
  lifetime, and the dispatcher follows the cached downgrade.
- Known gaps, characterized rather than fixed: the dispatcher binding uses
  an exact == "1" check while the module faces accept the truthy set
  {"1", "true", "yes", "on"}, so "true"/"on"/"yes" fuse the module faces
  but select the native chain for the dispatcher (pinned below).

Test index:
- TestZcRmsNormForwardParity: forward parity on production/boundary/strided
  shapes, fp64 anchors, no-grad forward, determinism, bf16-weight kernel
  bitwise parity at production shapes and admitted widths, fp32-input and
  empty-batch faces, transposed-input parity, the DTensor placement-error
  failure mode and the gamma-numel mismatch failure mode.
- TestZcRmsNormBackwardParity: dx/dw parity with the cancellation-aware
  bound, fp64 anchors, partial grad requests, strided operands, backward
  determinism, bf16-weight kernel grads against the reduction-order
  bounds.
- TestZcRmsNormGammaConnection: the bf16-first gamma add of the production
  face (and the fp32-add native divergence it implies).
- TestZcRmsNormModuleFaces: ZeroCenteredRMSNorm / MuddRMSNorm /
  GatedDeltaNetInputRMSNorm against the reference face, plus env-knob
  routing with call spies: knob-on engagement, knob-off bypass, the mudd
  torch-rms-norm fallback, and the GDN default/fused/torch-norm-off
  routes.
- TestZcRmsNormDispatcher: get_zero_centered_rms_norm_fn selection under
  the env knob; the import-time binding on a healthy stack (skipped when
  the knob is explicitly exported); the exact-"1" vs truthy-set split
  between the dispatcher and the module faces.
- TestZcRmsNormDoubleBackward: the reference chain and the npu route both
  support second-order differentiation with matching magnitudes.
- TestZcRmsNormSelfTest: rmsnorm_fused_ok() verdict on this stack; a forced
  selftest failure downgrades and caches the verdict and the dispatcher
  follows; a first call under no_grad stays engaged (the enable_grad fix).

Requires an NPU device; runs under the repo conftest's
XTUNER_DETERMINISTIC=true default.
"""

import importlib
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from xtuner.v1.module.rms_norm import concept_qwen35 as _zc_module_mod
from xtuner.v1.module.rms_norm.concept_qwen35 import (
    GatedDeltaNetInputRMSNorm,
    MuddRMSNorm,
    ZeroCenteredRMSNorm,
    eager_zero_rms_norm,
    zero_rms_norm,
)
from xtuner.v1.ops.rms_norm import (
    get_zero_centered_rms_norm_fn,
    native_zero_centered_rms_norm,
    zero_centered_rms_norm,
)
from xtuner.v1.ops.rms_norm.native_backward import rms_norm_native_backward
from xtuner.v1.ops.rms_norm.npu_zero_centered import (
    npu_zero_centered_rms_norm,
    rmsnorm_fused_ok,
)
from xtuner.v1.utils.device import get_device


# importlib, not "import ... as": xtuner.v1.ops re-exports the *function*
# rms_norm (npu_rms_norm on NPU), which shadows the submodule attribute the
# dotted-import binding would walk.
_zc_mod = importlib.import_module("xtuner.v1.ops.rms_norm.npu_zero_centered")


DEVICE = get_device()
requires_npu = pytest.mark.skipif(DEVICE != "npu", reason="the npu_rms_norm route is NPU-only")

_EPS = 1e-6


def _ordered_bf16_keys(t: torch.Tensor) -> torch.Tensor:
    """Monotone-ordered integer keys for bf16 values.

    Args:
        t (torch.Tensor): bf16 tensor.

    Returns:
        torch.Tensor: int32 keys ordering bf16 values by magnitude and sign.
    """
    bits = t.view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where(bits < 0x8000, bits + 0x8000, 0xFFFF - bits)


def _bf16_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max per-element ordered-key distance between two bf16 tensors.

    Args:
        a (torch.Tensor): bf16 tensor.
        b (torch.Tensor): bf16 tensor with the same shape.

    Returns:
        int: maximum ulp distance (0 when bitwise-equal).
    """
    return int((_ordered_bf16_keys(a) - _ordered_bf16_keys(b)).abs().max().item())


def _zc_pair(
    shape: tuple[int, ...], seed: int = 44, weight_dtype: torch.dtype = torch.float32
) -> dict[str, torch.Tensor]:
    """Run the npu route and the reference chain on identical inputs.

    Args:
        shape (tuple[int, ...]): Activation shape; the last dimension is the
            normalized width.
        seed (int): PRNG seed for activations, weight and upstream gradient.
        weight_dtype (torch.dtype): fp32 keeps the historical fallback
            comparison against the native fp32-add chain; bf16 exercises the
            fused kernel path against the production eager face (the gamma
            add rounds in the weight dtype).

    Returns:
        dict[str, torch.Tensor]: keys ``y``/``ref`` (forward outputs),
        ``gx``/``rgx``, ``gw``/``rgw`` (grads w.r.t. x and the zero-centered
        weight; r-prefixed = reference chain), and ``x``/``w``/``dy``
        (detached operands).
    """
    torch.manual_seed(seed)
    d = shape[-1]
    x = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
    w = (torch.randn(d, device=DEVICE, dtype=torch.float32) * 0.1).to(weight_dtype).requires_grad_()
    dy = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
    y = npu_zero_centered_rms_norm(x, w, _EPS)
    gx, gw = torch.autograd.grad(y, (x, w), dy)
    xr = x.detach().clone().requires_grad_()
    wr = w.detach().clone().requires_grad_()
    if weight_dtype == torch.bfloat16:
        # The production reference face: the gamma add rounds in the weight
        # dtype before the fp32 upcast. The native chain adds in fp32 and
        # is only value-identical to this face at fp32 weights.
        ref = eager_zero_rms_norm(xr, wr, _EPS)
    else:
        ref = native_zero_centered_rms_norm(xr, wr, _EPS)
    rgx, rgw = torch.autograd.grad(ref, (xr, wr), dy)
    return {
        "y": y,
        "ref": ref,
        "gx": gx,
        "rgx": rgx,
        "gw": gw,
        "rgw": rgw,
        "x": x.detach(),
        "w": w.detach(),
        "dy": dy,
    }


def _fp64_truth(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """CPU float64 reference output rounded once to bf16.

    Args:
        x (torch.Tensor): bf16 activations (any shape, last dim normalized).
        weight (torch.Tensor): fp32 zero-centered weight.
        eps (float): RMSNorm epsilon.

    Returns:
        torch.Tensor: bf16 tensor, the float64 truth with one final round
        (NPU silently downgrades double, so the truth is computed on CPU).
    """
    x64 = x.detach().cpu().double()
    gamma = weight.detach().cpu().double() + 1.0
    rstd = torch.rsqrt(x64.square().mean(-1, keepdim=True) + eps)
    return (x64 * rstd * gamma).to(torch.bfloat16)


def _fp64_grads(case: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU float64 reference gradients for a ``_zc_pair`` case.

    Args:
        case (dict[str, torch.Tensor]): needs keys ``x``, ``w``, ``dy``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: (dx, dw) in float64; dw reduces
        over all leading dimensions.
    """
    x64 = case["x"].cpu().double()
    dy64 = case["dy"].cpu().double()
    gamma = case["w"].cpu().double() + 1.0
    d = x64.shape[-1]
    rstd = torch.rsqrt(x64.square().mean(-1, keepdim=True) + _EPS)
    b_dot = (dy64 * gamma * x64).sum(-1, keepdim=True)
    dx64 = dy64 * gamma * rstd - x64 * rstd**3 * (b_dot / d)
    dw64 = (dy64 * (x64 * rstd)).reshape(-1, d).sum(0)
    return dx64, dw64


def _dx_bound_violations(case: dict[str, torch.Tensor]) -> int:
    """Count dx elements outside the cancellation-aware bound.

    Args:
        case (dict[str, torch.Tensor]): needs keys ``gx``, ``rgx``, ``x``,
        ``w``, ``dy``.

    Returns:
        int: number of elements with |got - ref| above
        2^-6|ref| + 2^-7(|dy*gamma*rstd| + |x*r^3*b/D|).
    """
    d = case["x"].shape[-1]
    x = case["x"].float()
    dy = case["dy"].float()
    # The add lands in the weight dtype (bf16 rounds, fp32 is a no-op), so
    # the bound matches whichever gamma rounding the route used.
    gamma = (case["w"] + 1.0).float()
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS)
    t1 = dy * gamma * rstd
    t2 = x * rstd**3 * ((dy * gamma * x).sum(-1, keepdim=True) / d)
    # The bound absorbs two dx rounding structures: a closed-form backward
    # rounds the bf16 dx once, while the autograd composite accumulates the
    # two ``x.float()`` branch grads into the bf16 leaf -- each branch
    # rounds once (2^-9 relative, plus the bf16 add), a 2^-8 structural
    # term; pinned at 2^-7 with alignment slack (0 violations measured at
    # 2^-8 on seed 44).
    bound = 2.0**-6 * case["rgx"].float().abs() + 2.0**-7 * (t1.abs() + t2.abs())
    return int(((case["gx"].float() - case["rgx"].float()).abs() > bound).sum().item())


def _spy_calls(monkeypatch: pytest.MonkeyPatch, name: str) -> list[int]:
    """Patch a module-level function of the npu route module with a spy.

    The production callers import these names from the module at call time,
    so patching the module attribute intercepts their route.

    Args:
        monkeypatch (pytest.MonkeyPatch): patcher owning the restoration.
        name (str): attribute name on ``_zc_mod`` to wrap.

    Returns:
        list[int]: append-only call log, one entry per call.
    """
    calls: list[int] = []
    real = getattr(_zc_mod, name)

    def spy(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_zc_mod, name, spy)
    return calls


@requires_npu
class TestZcRmsNormForwardParity:
    def test_production_shapes_match_fp32_chain(self) -> None:
        for shape in [(8192, 4096), (1, 8192, 4096)]:
            case = _zc_pair(shape)
            mismatch = (case["y"] != case["ref"]).float().mean().item()
            assert _bf16_ulp_distance(case["y"], case["ref"]) <= 1
            assert mismatch <= 1e-4
            truth = _fp64_truth(case["x"], case["w"], _EPS).to(DEVICE)
            assert _bf16_ulp_distance(case["y"], truth) <= 2

    def test_small_shapes_bitwise_vs_chain(self) -> None:
        case = _zc_pair((256, 128))
        assert torch.equal(case["y"], case["ref"])
        truth = _fp64_truth(case["x"], case["w"], _EPS).to(DEVICE)
        assert _bf16_ulp_distance(case["y"], truth) <= 2
        case = _zc_pair((100, 4096))
        assert _bf16_ulp_distance(case["y"], case["ref"]) <= 1

    def test_forward_under_no_grad(self) -> None:
        case = _zc_pair((512, 128))
        with torch.no_grad():
            y = npu_zero_centered_rms_norm(case["x"], case["w"], _EPS)
        assert torch.equal(y, case["y"])

    def test_forward_deterministic_repeat(self) -> None:
        first = _zc_pair((2048, 4096))
        second = _zc_pair((2048, 4096))
        assert torch.equal(first["y"], second["y"])

    def test_admitted_widths_bitwise_vs_production_face(self) -> None:
        # The kernel compiles one forward tile per admitted width; a
        # compile regression on any of them must fail here rather than at
        # the first production call (the self-test probes the same set).
        # M=101 leaves a masked tail at every admitted BR, M=512 is
        # tail-free, M=8192 is the production row count -- the first 1536
        # tile passed M=101 while failing at 8192 rows, so the suite pins
        # that scale too.
        for d in (512, 1024, 1536, 2048, 4096):
            for m in (101, 512, 8192):
                torch.manual_seed(44)
                x = torch.randn(m, d, device=DEVICE, dtype=torch.bfloat16)
                w = (torch.randn(d, device=DEVICE, dtype=torch.float32) * 0.1).to(torch.bfloat16)
                y = npu_zero_centered_rms_norm(x, w, _EPS)
                ref = eager_zero_rms_norm(x, w, _EPS)
                assert torch.equal(y, ref), f"width {d}, rows {m}"

    def test_last_dim_slice_view_bitwise_vs_production_face(self) -> None:
        # The MLA kv_norm input is a last-dim slice of the fused kv
        # projection (row stride 576 for a 512-wide norm). The kernels
        # address rows through a runtime stride, so the slice engages the
        # fused arm without a contiguity copy: the forward stays bitwise vs
        # the eager face on the same view, the default-face dx stays
        # bitwise vs the composite on the same view, and the dx of the
        # legacy ``two_round=True`` face stays bitwise vs the eager face
        # (dw is order-grade for both faces).
        for m in (101, 8192):
            torch.manual_seed(44 + m)
            base = torch.randn(m, 512 + 64, device=DEVICE, dtype=torch.bfloat16)
            x = base[..., :512].requires_grad_()
            w = (torch.randn(512, device=DEVICE, dtype=torch.float32) * 0.1).to(torch.bfloat16).requires_grad_()
            dy = torch.randn(m, 512, device=DEVICE, dtype=torch.bfloat16)
            y = npu_zero_centered_rms_norm(x, w, _EPS)
            gx, gw = torch.autograd.grad(y, (x, w), dy)
            xr = base[..., :512].requires_grad_()
            wr = w.detach().clone().requires_grad_()
            ref = eager_zero_rms_norm(xr, wr, _EPS)
            rgx, rgw = torch.autograd.grad(ref, (xr, wr), dy)
            assert torch.equal(y, ref), f"rows {m}"
            xr_c = base[..., :512].requires_grad_()
            wr_c = w.detach().clone().requires_grad_()
            ref_c = rms_norm_native_backward(xr_c, wr_c + 1.0, _EPS)
            rgx_c = torch.autograd.grad(ref_c, xr_c, dy)[0]
            assert torch.equal(gx, rgx_c), f"rows {m}"
            assert torch.allclose(gw, rgw, rtol=1e-1, atol=1e-1), f"rows {m}"
            y2 = npu_zero_centered_rms_norm(x, w, _EPS, two_round=True)
            gx2, gw2 = torch.autograd.grad(y2, (x, w), dy)
            assert torch.equal(y2, ref), f"two_round rows {m}"
            assert torch.equal(gx2, rgx), f"two_round rows {m}"
            assert torch.allclose(gw2, rgw, rtol=1e-1, atol=1e-1), f"two_round rows {m}"

    def test_bf16_weight_kernel_bitwise_vs_production_face(self) -> None:
        # The engaged kernel path must reproduce the production eager face
        # bit-for-bit: production shapes (the last one exercises the
        # nprogs==128 clamp), the one-row and three-row tails, sigma scales
        # that move the rstd exponent range, and gamma values at the bf16
        # (w + 1) rounding edges.
        for shape in [(8192, 4096), (16384, 4096), (1, 8192, 4096), (3, 4096), (100, 4096)]:
            case = _zc_pair(shape, weight_dtype=torch.bfloat16)
            assert torch.equal(case["y"], case["ref"]), f"shape {shape}"
        torch.manual_seed(44)
        base = torch.randn(256, 4096, device=DEVICE, dtype=torch.bfloat16)
        w = (torch.randn(4096, device=DEVICE, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        for scale in (2.0**-12, 2.0**-6, 1.0, 2.0**6, 2.0**12):
            x = base * scale
            y = npu_zero_centered_rms_norm(x, w, _EPS)
            assert torch.equal(y, eager_zero_rms_norm(x, w, _EPS)), f"sigma scale {scale}"
        for g in (-1.0, 1.0, 2.0**15, -(2.0**15)):
            w = torch.full((4096,), g, device=DEVICE, dtype=torch.bfloat16)
            y = npu_zero_centered_rms_norm(x, w, _EPS)
            assert torch.equal(y, eager_zero_rms_norm(x, w, _EPS)), f"gamma {g}"

    def test_strided_and_view_inputs(self) -> None:
        torch.manual_seed(44)
        # A last-dim slice at an admitted width engages the fused strided-row
        # face (see the kv_norm slice test); a non-admitted width still falls
        # out of the kernel gate into the eager fallback, which handles any
        # layout. Comparisons use the native chain the eager face is
        # value-identical to at fp32 weights.
        big128 = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        w128 = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        col_sliced = big128[:, :128]
        y = npu_zero_centered_rms_norm(col_sliced, w128, _EPS)
        assert torch.equal(y, native_zero_centered_rms_norm(col_sliced, w128, _EPS))
        big = torch.randn(512, 4096, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(4096, device=DEVICE, dtype=torch.float32) * 0.1
        row_sliced = big[::2]
        y = npu_zero_centered_rms_norm(row_sliced, w, _EPS)
        assert _bf16_ulp_distance(y, native_zero_centered_rms_norm(row_sliced, w, _EPS)) <= 2
        view3d = big.view(8, 64, 4096)
        y = npu_zero_centered_rms_norm(view3d, w, _EPS)
        assert _bf16_ulp_distance(y, native_zero_centered_rms_norm(view3d, w, _EPS)) <= 2

    def test_fp32_input_face(self) -> None:
        torch.manual_seed(44)
        x = torch.randn(64, 4096, device=DEVICE, dtype=torch.float32)
        w = torch.randn(4096, device=DEVICE, dtype=torch.float32) * 0.1
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        ref = native_zero_centered_rms_norm(x, w, _EPS)
        assert y.dtype == torch.float32
        assert ((y - ref).abs() / ref.abs().clamp_min(1e-6)).max().item() <= 1e-6

    def test_empty_batch(self) -> None:
        x = torch.randn(0, 128, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        assert y.shape == (0, 128)
        assert y.dtype == torch.bfloat16

    def test_transposed_input_matches_chain(self) -> None:
        # Non-unit last-dim strides are handled, not rejected: the eager
        # fallback runs the transposed layout and matches the native chain
        # it is value-identical to at fp32 weights.
        torch.manual_seed(44)
        x = torch.randn(128, 4096, device=DEVICE, dtype=torch.bfloat16).t()
        w = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        assert torch.equal(y, native_zero_centered_rms_norm(x, w, _EPS))
        x = torch.randn(4096, 128, device=DEVICE, dtype=torch.bfloat16).t()
        w = torch.randn(4096, device=DEVICE, dtype=torch.float32) * 0.1
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        ref = native_zero_centered_rms_norm(x, w, _EPS)
        assert _bf16_ulp_distance(y, ref) <= 1

    def test_gamma_numel_mismatch_raises_loud(self) -> None:
        # The loud failure mode on bad shapes: a gamma numel that differs
        # from the last dim falls out of the kernel gate into the eager
        # fallback, whose broadcast rejects the mismatch with a
        # RuntimeError instead of returning wrong numbers. A transposed
        # input with a consistent gamma does NOT raise (see above).
        torch.manual_seed(44)
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(256, device=DEVICE, dtype=torch.float32) * 0.1
        with pytest.raises(RuntimeError):
            npu_zero_centered_rms_norm(x, w, _EPS)

    def test_dtensor_input_falls_out_with_clear_error(self, tmp_path: Path) -> None:
        # The stride-based admission probe would carry a DTensor straight
        # into the triton launch (NPU device error 507057); the gate must
        # reject it so the eager expression raises the clear mixed-placement
        # dispatch error instead -- the pre-stride-gate failure mode.
        dist.init_process_group("hccl", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1)
        try:
            mesh = DeviceMesh(DEVICE, [0])
            x = torch.randn(8, 512, device=DEVICE, dtype=torch.bfloat16)
            x_dt = DTensor.from_local(x, mesh, [Shard(0)])
            w = torch.zeros(512, device=DEVICE, dtype=torch.bfloat16)
            assert not _zc_mod._zc_rms_norm_ok(x_dt, w)
            with pytest.raises(RuntimeError, match="mixed torch.Tensor and DTensor"):
                npu_zero_centered_rms_norm(x_dt, w, _EPS)
        finally:
            dist.destroy_process_group()


@requires_npu
class TestZcRmsNormBackwardParity:
    def test_dx_bitwise_vs_eager_face(self) -> None:
        # The fused backward evaluates the two independent grad branches
        # separately -- the product path (dy*gamma)*rstd and the
        # mean/square path (2*(dot*rstd^3*-0.5)/D)*x.pow(1). The default
        # 1-round face keeps both branches in fp32 and rounds their sum
        # once: at every admitted width that sum is bitwise-equal to the
        # ATen ``F.rms_norm`` composite behind ``rms_norm_native_backward``.
        # ``two_round=True`` pins the legacy eager-face equality at every
        # width. Covers masked tails (M=101), all admitted widths, value
        # scales spanning bf16 exponents (the pow(1) face exp(log(|x|))
        # with the sign re-applied), and bf16 weights; one production-size
        # case pins the large-M tile loop.
        for d in (512, 1024, 1536, 2048, 4096):
            for m, scale in [(101, 1.0), (128, 1e-3), (1024, 1e3), (1024, 1.0), (8192, 1.0)]:
                torch.manual_seed(44 + m)
                x = (torch.randn(m, d, device=DEVICE, dtype=torch.float32) * scale).to(torch.bfloat16).requires_grad_()
                w = (torch.randn(d, device=DEVICE, dtype=torch.float32) * 0.1).to(torch.bfloat16).requires_grad_()
                dy = (torch.randn(m, d, device=DEVICE, dtype=torch.float32) * scale).to(torch.bfloat16)
                y = npu_zero_centered_rms_norm(x, w, _EPS)
                gx, _ = torch.autograd.grad(y, (x, w), dy)
                xr = x.detach().clone().requires_grad_()
                wr = w.detach().clone().requires_grad_()
                ref = rms_norm_native_backward(xr, wr + 1.0, _EPS)
                rgx, _ = torch.autograd.grad(ref, (xr, wr), dy)
                assert torch.equal(gx, rgx), f"shape ({m},{d}) scale {scale:g}"
                y2 = npu_zero_centered_rms_norm(x, w, _EPS, two_round=True)
                gx2, _ = torch.autograd.grad(y2, (x, w), dy)
                xr2 = x.detach().clone().requires_grad_()
                wr2 = w.detach().clone().requires_grad_()
                ref2 = eager_zero_rms_norm(xr2, wr2, _EPS)
                rgx2, _ = torch.autograd.grad(ref2, (xr2, wr2), dy)
                assert torch.equal(gx2, rgx2), f"two_round shape ({m},{d}) scale {scale:g}"

    def test_double_backward_eager_path(self) -> None:
        # create_graph=True routes to the eager two-branch formulation
        # (rstd recomputed in-graph) mirroring the selected face's rounding.
        # The 2-round face keeps its first-order grads bitwise vs the eager
        # face; the 1-round face differs from it only by the branch-rounding
        # grade, pinned at a Frobenius tolerance. The engine differentiates
        # both again without error; the second-order grads share the ~3e-3
        # Frobenius grade of the two-branch vs composite formulation
        # difference.
        torch.manual_seed(44)
        for two_round in (False, True):
            for d in (1024, 4096):
                x = torch.randn(256, d, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
                w = (torch.randn(d, device=DEVICE, dtype=torch.float32) * 0.1).to(torch.bfloat16).requires_grad_()
                dy = torch.randn(256, d, device=DEVICE, dtype=torch.bfloat16)
                y = npu_zero_centered_rms_norm(x, w, _EPS, two_round=two_round)
                gx, gw = torch.autograd.grad(y, (x, w), dy, create_graph=True)
                xr = x.detach().clone().requires_grad_()
                wr = w.detach().clone().requires_grad_()
                ref = eager_zero_rms_norm(xr, wr, _EPS)
                rgx, _ = torch.autograd.grad(ref, (xr, wr), dy, create_graph=True)
                if two_round:
                    assert torch.equal(gx, rgx), f"two_round width {d}"
                else:
                    rel1 = ((gx - rgx).float().norm() / rgx.float().norm()).item()
                    assert rel1 <= 1e-2, f"width {d}: dx rel {rel1:.3e}"
                ggx = torch.autograd.grad(gx.float().sum(), x, retain_graph=True)[0]
                rggx = torch.autograd.grad(rgx.float().sum(), xr, retain_graph=True)[0]
                assert torch.isfinite(ggx.float()).all(), f"width {d}"
                rel = ((ggx.float() - rggx.float()).norm() / rggx.float().norm()).item()
                assert rel <= 1e-2, f"width {d}: d2x rel {rel:.3e}"

    def test_production_grads_match_fp32_chain(self) -> None:
        for shape in [(8192, 4096), (1, 8192, 4096)]:
            case = _zc_pair(shape)
            assert _dx_bound_violations(case) == 0
            dx_fro = (case["gx"].float() - case["rgx"].float()).norm() / case["rgx"].float().norm()
            # The fallback's autograd accumulates its two ``x.float()`` branch
            # grads into the bf16 leaf (one bf16 round each) while the native
            # chain rounds once -- a structural Frobenius grade of ~2.7e-3
            # (measured on seed 44), not a bitwise pin.
            assert dx_fro.item() <= 5e-3
            dw_fro = (case["gw"] - case["rgw"]).norm() / case["rgw"].norm()
            assert dw_fro.item() <= 1e-5
            dw_med = (case["gw"] - case["rgw"]).abs().max() / case["rgw"].abs().median()
            assert dw_med.item() <= 1e-4

    def test_small_shape_grads_fp64_anchor(self) -> None:
        case = _zc_pair((256, 128))
        dx64, dw64 = _fp64_grads(case)
        gx_rel = (case["gx"].cpu().double() - dx64).norm() / dx64.norm()
        rgx_rel = (case["rgx"].cpu().double() - dx64).norm() / dx64.norm()
        gw_rel = (case["gw"].cpu().double() - dw64).norm() / dw64.norm()
        rgw_rel = (case["rgw"].cpu().double() - dw64).norm() / dw64.norm()
        # Both routes round dx to bf16; the shared 1.7e-03 floor is that
        # rounding, and npu sits on the same floor as the reference chain.
        assert gx_rel.item() <= 5e-3
        assert rgx_rel.item() <= 5e-3
        assert gw_rel.item() <= 1e-5
        assert rgw_rel.item() <= 1e-5

    def test_partial_grad_requests(self) -> None:
        torch.manual_seed(44)
        x = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        w = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        (gx,) = torch.autograd.grad(y, (x,), torch.randn_like(x))
        assert gx.shape == x.shape
        assert gx.dtype == torch.bfloat16
        x = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        w = (torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        (gw,) = torch.autograd.grad(y, (w,), torch.randn_like(x))
        assert gw.shape == w.shape
        assert gw.dtype == torch.float32

    def test_strided_upstream_gradient(self) -> None:
        torch.manual_seed(44)
        big = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        x = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        w = (torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
        dy = big[:, :128]
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        gx, gw = torch.autograd.grad(y, (x, w), dy)
        xr = x.detach().clone().requires_grad_()
        wr = w.detach().clone().requires_grad_()
        ref = native_zero_centered_rms_norm(xr, wr, _EPS)
        rgx, rgw = torch.autograd.grad(ref, (xr, wr), dy)
        case = {"x": x.detach(), "w": w.detach(), "dy": dy, "gx": gx, "rgx": rgx}
        assert _dx_bound_violations(case) == 0
        assert ((gw - rgw).norm() / rgw.norm()).item() <= 1e-5

    def test_strided_input_backward(self) -> None:
        torch.manual_seed(44)
        big = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        x = big[:, :128].requires_grad_()
        w = (torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
        dy = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        gx, _ = torch.autograd.grad(y, (x, w), dy)
        xr = big[:, :128].requires_grad_()
        wr = w.detach().clone().requires_grad_()
        ref = native_zero_centered_rms_norm(xr, wr, _EPS)
        rgx, _ = torch.autograd.grad(ref, (xr, wr), dy)
        assert torch.equal(y, ref)
        case = {"x": x.detach(), "w": w.detach(), "dy": dy, "gx": gx, "rgx": rgx}
        assert _dx_bound_violations(case) == 0

    def test_backward_determinism(self) -> None:
        # y and dx are bitwise-stable across identical calls; the dw
        # reduction order shifts with the allocation history (measured
        # 1.8e-07 relative Frobenius; up to ~5e-05 per element on
        # cancellation-heavy columns where fp32 partial-sum ulps, not the
        # final value, set the drift) but stays fp32-grade.
        first = _zc_pair((2048, 4096))
        second = _zc_pair((2048, 4096))
        assert torch.equal(first["y"], second["y"])
        assert torch.equal(first["gx"], second["gx"])
        gw_fro = (first["gw"] - second["gw"]).norm() / second["gw"].norm()
        assert gw_fro.item() <= 1e-5

    def test_bf16_weight_kernel_grads(self) -> None:
        # The engaged kernel path: dx obeys the cancellation-aware bound
        # (with the bf16-rounded gamma) and sits at the structural
        # Frobenius grade of the eager chain -- the eager composite
        # accumulates its two ``x.float()`` branch grads into the bf16 leaf
        # (one bf16 round each) while the kernel rounds once; measured
        # ~2.7e-3 on seed 44. dw differs only by the deterministic fp32
        # partials reduction order (per-program partials + sum(0) vs the
        # autograd single aclnn reduce, measured at <= 5.4e-6
        # Frobenius / <= 5.3e-4 median-relative), so the dw bounds are
        # reduction-order grades. Both bwd tile widths (BR=4 at 1024, BR=1
        # at 4096) are covered and repeats are torch.equal-deterministic.
        for d in (1024, 4096):
            case = _zc_pair((8192, d), weight_dtype=torch.bfloat16)
            assert _dx_bound_violations(case) == 0, f"width {d}"
            dx_fro = (case["gx"].float() - case["rgx"].float()).norm() / case["rgx"].float().norm()
            assert dx_fro.item() <= 5e-3, f"width {d}"
            dw_fro = (case["gw"] - case["rgw"]).norm() / case["rgw"].norm()
            assert dw_fro.item() <= 1e-3, f"width {d}"
            dw_med = (case["gw"] - case["rgw"]).abs().max() / case["rgw"].abs().median()
            assert dw_med.item() <= 1e-2, f"width {d}"
            repeat = _zc_pair((8192, d), weight_dtype=torch.bfloat16)
            assert torch.equal(case["y"], repeat["y"]), f"width {d}"
            assert torch.equal(case["gx"], repeat["gx"]), f"width {d}"
            assert torch.equal(case["gw"], repeat["gw"]), f"width {d}"


@requires_npu
class TestZcRmsNormGammaConnection:
    def test_bf16_weight_kernel_matches_production_face_not_native(self) -> None:
        # The gamma add rounds in the weight dtype (the production face):
        # with a bf16 weight the engaged kernel is bitwise-equal to the
        # eager face and differs from the fp32-add native chain.
        torch.manual_seed(44)
        x = torch.randn(512, 4096, device=DEVICE, dtype=torch.bfloat16)
        w = (torch.randn(4096, device=DEVICE, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        ref = eager_zero_rms_norm(x, w, _EPS)
        native = native_zero_centered_rms_norm(x, w, _EPS)
        assert torch.equal(y, ref)
        fro = (y.float() - native.float()).norm() / native.float().norm()
        assert fro.item() >= 5e-4

    def test_gamma_distinguisher_small_weight(self) -> None:
        # 1 + 2^-10 rounds to 1.0 in bf16 but survives in fp32: the
        # parameter-dtype add drops the 2^-10 correction from the output,
        # the fp32-add native chain keeps it.
        torch.manual_seed(44)
        x = torch.randn(512, 4096, device=DEVICE, dtype=torch.bfloat16)
        w = torch.full((4096,), 2.0**-10, device=DEVICE, dtype=torch.bfloat16)
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + _EPS)
        bf16_add = (normalized * (w + 1.0).float()).to(x.dtype)
        fp32_add = native_zero_centered_rms_norm(x, w, _EPS)
        assert torch.equal(y, bf16_add)
        fro = (y.float() - fp32_add.float()).norm() / fp32_add.float().norm()
        assert fro.item() >= 5e-4

    def test_fp32_weight_route_matches_native_chain(self) -> None:
        # At an fp32 weight the route disengages into the eager fallback,
        # whose gamma add is value-identical to the native fp32-add chain.
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        assert torch.equal(y, native_zero_centered_rms_norm(x, w, _EPS))


@requires_npu
class TestZcRmsNormModuleFaces:
    def _rand_weight(self, weight: torch.Tensor, width: int) -> None:
        with torch.no_grad():
            weight.copy_(torch.randn(width) * 0.1)

    def test_zero_centered_module_bitwise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", True)
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        module = ZeroCenteredRMSNorm(128, _EPS).to(DEVICE)
        self._rand_weight(module.weight, 128)
        y = module(x)
        ref = native_zero_centered_rms_norm(x, module.weight, _EPS)
        assert torch.equal(y, ref)

    def test_knob_on_module_faces_route_to_npu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # eager_zero_rms_norm is bitwise-equal to the chain at width 128,
        # so the bitwise asserts above cannot see routing regressions: spy
        # the kernel to pin that the knob-on faces actually reach it.
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", True)
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        zc = ZeroCenteredRMSNorm(128, _EPS).to(DEVICE)
        mudd = MuddRMSNorm(128, _EPS).to(DEVICE)
        self._rand_weight(zc.weight, 128)
        self._rand_weight(mudd.weight, 128)
        calls = _spy_calls(monkeypatch, "npu_zero_centered_rms_norm")
        zc(x)
        mudd(x)
        assert calls == [1, 1]

    def test_mudd_module_bitwise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", True)
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        module = MuddRMSNorm(128, _EPS).to(DEVICE)
        self._rand_weight(module.weight, 128)
        assert torch.equal(module(x), native_zero_centered_rms_norm(x, module.weight, _EPS))

    def test_mudd_module_zc_knob_off_falls_back_to_torch_rms_norm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The fused knob off takes the F.rms_norm branch
        # (measured bitwise-equal to the chain at width 128 on this stack).
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", False)
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        module = MuddRMSNorm(128, _EPS).to(DEVICE)
        self._rand_weight(module.weight, 128)
        calls = _spy_calls(monkeypatch, "npu_zero_centered_rms_norm")
        y = module(x)
        ref = native_zero_centered_rms_norm(x, module.weight, _EPS)
        assert calls == []
        assert torch.equal(y, ref)

    def test_gdn_input_module_default_env_routes_to_npu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Default env: the unified fused knob defaults on, so the module
        # takes the npu route (all candidate paths are bitwise-equal at
        # width 128, so only the spy pins the branch).
        # Import-time default (env unset in the test process) is on.
        assert _zc_module_mod._ZC_FUSED_ON is True
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        module = GatedDeltaNetInputRMSNorm(128, _EPS).to(DEVICE)
        self._rand_weight(module.weight, 128)
        calls = _spy_calls(monkeypatch, "npu_zero_centered_rms_norm")
        y = module(x)
        ref = native_zero_centered_rms_norm(x, module.weight, _EPS)
        assert calls == [1]
        assert torch.equal(y, ref)

    def test_gdn_input_module_zc_knob_off_takes_torch_face(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The remaining GDN branch: the fused knob off takes the F.rms_norm
        # face (measured bitwise-equal to the chain at width 128 on this
        # stack) and must not touch the npu kernel.
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", False)
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        module = GatedDeltaNetInputRMSNorm(128, _EPS).to(DEVICE)
        self._rand_weight(module.weight, 128)
        calls = _spy_calls(monkeypatch, "npu_zero_centered_rms_norm")
        y = module(x)
        ref = native_zero_centered_rms_norm(x, module.weight, _EPS)
        assert calls == []
        assert torch.equal(y, ref)

    def test_gdn_input_module_fused_routes_to_npu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", True)
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        module = GatedDeltaNetInputRMSNorm(128, _EPS).to(DEVICE)
        self._rand_weight(module.weight, 128)
        calls = _spy_calls(monkeypatch, "npu_zero_centered_rms_norm")
        y = module(x)
        ref = native_zero_centered_rms_norm(x, module.weight, _EPS)
        assert calls == [1]
        assert torch.equal(y, ref)

    def test_gdn_input_module_fused_grads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Module-level backward for the GDN input-norm fused route (the
        # production bf16-weight face). The forward tests above pin routing
        # and values; this pins that dx/dweight flow through the engaged
        # kernel and sit at the same structural grades as the kernel-level
        # grad tests -- dx against the cancellation-aware bound with the
        # bf16-rounded gamma, dw against the reduction-order grades -- with
        # the spy proving the grads came from the npu route.
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", True)
        torch.manual_seed(44)
        x = torch.randn(8192, 4096, device=DEVICE, dtype=torch.bfloat16)
        module = GatedDeltaNetInputRMSNorm(4096, _EPS).to(DEVICE)
        self._rand_weight(module.weight, 4096)
        module.weight.data = module.weight.data.to(torch.bfloat16)
        dy = torch.randn_like(x)
        calls = _spy_calls(monkeypatch, "npu_zero_centered_rms_norm")
        y = module(x.requires_grad_())
        assert calls == [1]
        gx, gw = torch.autograd.grad(y, (x, module.weight), dy)
        xr = x.detach().clone().requires_grad_()
        wr = module.weight.detach().clone().requires_grad_()
        ref = eager_zero_rms_norm(xr, wr, _EPS)
        rgx, rgw = torch.autograd.grad(ref, (xr, wr), dy)
        case = {
            "gx": gx,
            "gw": gw,
            "rgx": rgx,
            "rgw": rgw,
            "x": x.detach(),
            "w": module.weight.detach(),
            "dy": dy,
        }
        assert _dx_bound_violations(case) == 0
        dx_fro = (gx.float() - rgx.float()).norm() / rgx.float().norm()
        assert dx_fro.item() <= 5e-3
        dw_fro = (gw - rgw).norm() / rgw.norm()
        assert dw_fro.item() <= 1e-3
        dw_med = (gw - rgw).abs().max() / rgw.abs().median()
        assert dw_med.item() <= 1e-2

    def test_module_bf16_weight_kernel_bitwise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The production face with a bf16 weight: the module routes into the
        # engaged kernel and matches the eager face bitwise (the fp32-weight
        # tests above pin the fallback; this pins the kernel route through
        # the module).
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", True)
        torch.manual_seed(44)
        x = torch.randn(512, 4096, device=DEVICE, dtype=torch.bfloat16)
        module = ZeroCenteredRMSNorm(4096, _EPS).to(DEVICE)
        self._rand_weight(module.weight, 4096)
        module.weight.data = module.weight.data.to(torch.bfloat16)
        y = module(x)
        ref = eager_zero_rms_norm(x, module.weight, _EPS)
        assert torch.equal(y, ref)

    def test_knob_off_bypasses_npu_route(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_zc_module_mod, "_ZC_FUSED_ON", False)
        monkeypatch.delenv("NCP_Q35V2_TORCH_RMS", raising=False)
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        w = (torch.randn(128) * 0.1).to(DEVICE)
        calls = _spy_calls(monkeypatch, "npu_zero_centered_rms_norm")
        y = zero_rms_norm(x, w, _EPS)
        assert calls == []
        assert torch.equal(y, eager_zero_rms_norm(x, w, _EPS))


@requires_npu
class TestZcRmsNormDispatcher:
    def test_dispatcher_selects_npu_route(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XTUNER_NPU_FUSED_ZC_NORM", "1")
        assert get_zero_centered_rms_norm_fn() is npu_zero_centered_rms_norm

    def test_dispatcher_knob_off_returns_native(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XTUNER_NPU_FUSED_ZC_NORM", "0")
        assert get_zero_centered_rms_norm_fn() is native_zero_centered_rms_norm

    def test_env_truthy_string_split_between_dispatcher_and_faces(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Characterized divergence: the dispatcher (an explicitly callable
        # selector) binds with an exact == "1" check against the ambient env,
        # while the module faces follow the import-time _ZC_FUSED_ON constant
        # (truthy set {"1", "true", "yes", "on"} at parse time) -- a runtime
        # "true" can flip the dispatcher to native but cannot unfuse the
        # faces (runtime env edits are inert for the import-time gate).
        monkeypatch.setenv("XTUNER_NPU_FUSED_ZC_NORM", "true")
        assert get_zero_centered_rms_norm_fn() is native_zero_centered_rms_norm
        torch.manual_seed(44)
        x = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        calls = _spy_calls(monkeypatch, "npu_zero_centered_rms_norm")
        y = zero_rms_norm(x, w, _EPS)
        ref = native_zero_centered_rms_norm(x, w, _EPS)
        assert calls == [1]
        assert torch.equal(y, ref)

    def test_import_bound_function_is_npu_route(self) -> None:
        # Bound at xtuner.v1.ops.rms_norm import; on a healthy stack (selftest
        # verdict true, knob default on) it must be the npu route. The
        # binding follows the ambient knob at first import and cannot be
        # rebound from inside a test, so an explicitly exported knob makes
        # the identity ambient-defined -- skip rather than assert a binding
        # this test did not arrange.
        if os.getenv("XTUNER_NPU_FUSED_ZC_NORM") is not None:
            pytest.skip("module-level binding follows the ambient knob at first import")
        assert rmsnorm_fused_ok() is True
        assert zero_centered_rms_norm is npu_zero_centered_rms_norm


@requires_npu
class TestZcRmsNormDoubleBackward:
    def test_reference_chain_supports_double_backward(self) -> None:
        torch.manual_seed(44)
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        w = (torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
        y = native_zero_centered_rms_norm(x, w, _EPS)
        dy = torch.randn_like(y)
        gx, gw = torch.autograd.grad(y, (x, w), dy, create_graph=True)
        ddx, ddw = torch.autograd.grad(gx.sum() + gw.sum(), (x, w))
        assert ddx.shape == x.shape
        assert ddw.shape == w.shape
        assert torch.isfinite(ddx).all().item()
        assert torch.isfinite(ddw).all().item()

    def test_npu_route_supports_double_backward(self) -> None:
        # Under create_graph=True the backward switches to an
        # autograd-trackable eager fp32 formulation with the kernel's op
        # order; the engine differentiates it again and the second order
        # tracks the reference chain's magnitudes.
        torch.manual_seed(44)
        x = torch.randn(64, 4096, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        w = ((torch.randn(4096, device=DEVICE, dtype=torch.float32) * 0.1).to(torch.bfloat16)).requires_grad_()
        y = npu_zero_centered_rms_norm(x, w, _EPS)
        dy = torch.randn_like(y)
        gx, gw = torch.autograd.grad(y, (x, w), dy, create_graph=True)
        ddx, ddw = torch.autograd.grad(gx.sum() + gw.sum(), (x, w))
        assert ddx.shape == x.shape
        assert ddw.shape == w.shape
        assert torch.isfinite(ddx).all().item()
        assert torch.isfinite(ddw).all().item()
        xr = x.detach().clone().requires_grad_()
        wr = w.detach().clone().requires_grad_()
        ref = eager_zero_rms_norm(xr, wr, _EPS)
        rgx, rgw = torch.autograd.grad(ref, (xr, wr), dy, create_graph=True)
        rddx, rddw = torch.autograd.grad(rgx.sum() + rgw.sum(), (xr, wr))
        ddx_fro = (ddx.float() - rddx.float()).norm() / rddx.float().norm()
        # Second-order dx sits at the same structural Frobenius grade as the
        # first order (the reference chain's double bf16 grad accumulation
        # vs the kernel's single round; measured 2.9e-3 on seed 44).
        assert ddx_fro.item() <= 1e-2
        ddw_fro = (ddw.float() - rddw.float()).norm() / rddw.float().norm().clamp_min(1e-12)
        assert ddw_fro.item() <= 1e-2


@requires_npu
class TestZcRmsNormSelfTest:
    def test_selftest_verdict_true_on_this_stack(self) -> None:
        assert rmsnorm_fused_ok() is True

    def test_selftest_failure_downgrades_and_caches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[int] = []

        def failing() -> bool:
            calls.append(1)
            return False

        monkeypatch.setattr(_zc_mod, "_zc_kernel_selftest", failing)
        monkeypatch.setattr(_zc_mod, "_selftest_done", False)
        monkeypatch.setattr(_zc_mod, "_selftest_ok", True)
        assert _zc_mod.rmsnorm_fused_ok() is False
        assert calls == [1]
        # The verdict is cached for the process lifetime: a second call must
        # not re-run the probe, and the dispatcher follows the cached
        # downgrade to the native chain.
        assert _zc_mod.rmsnorm_fused_ok() is False
        assert calls == [1]
        monkeypatch.setenv("XTUNER_NPU_FUSED_ZC_NORM", "1")
        assert get_zero_centered_rms_norm_fn() is native_zero_centered_rms_norm
        assert calls == [1]

    def test_selftest_first_call_under_no_grad_stays_engaged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The probe runs under torch.enable_grad, so a first fused call
        # under a global no_grad context still exercises the kernel
        # backward and keeps the fused route engaged (the old vendor-arm
        # selftest silently downgraded here for the process lifetime).
        monkeypatch.setattr(_zc_mod, "_selftest_done", False)
        monkeypatch.setattr(_zc_mod, "_selftest_ok", True)
        with torch.no_grad():
            assert _zc_mod.rmsnorm_fused_ok() is True
        # The healthy verdict is cached for the process lifetime.
        assert _zc_mod.rmsnorm_fused_ok() is True
