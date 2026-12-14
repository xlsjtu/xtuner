"""Parity and routing tests for the NPU fused gated RMSNorm (rms_norm_gated_npu).

Characterization (NPU, bf16 operands, fp32 internal compute, seed 44):
- Forward output is bitwise-equal to the eager fp32 fallback on every
  gate-passing shape: one fp32 chain, a single bf16 round at the store.
- dx is bitwise-equal to the fallback at production shapes: the eager chain
  feeds two independent fp32 casts of x, so each gradient branch rounds to
  bf16 at its own cast node and the leaves add with one bf16 round; the
  kernel mirrors that face branch by branch (the square backward's x factor
  is the aclnn pow(1) face, exp/log with the sign re-applied). The generic
  parity bound (fraction <= 2e-5, 4 ulp) still guards non-production
  shapes; dx subtracts two same-order terms, so the cancellation-aware
  bound |got-ref| <= 2^-6|ref| + 2^-12(|dn*rstd| + |x*r^3*b/D|) documents
  where legitimate 1-ulp differences would live if the faces diverged.
- dgate follows the vendor SiluGrad association (as in fused_swiglu) and
  matches within 1 ulp (mismatch fraction 2.95e-06 at (262144,128)); the
  old closed-form association sat at 6.14e-06 -- the bound below
  discriminates the two faces;
  dgamma (through gamma = zero_centered_weight + 1) stays within 1e-04
  relative (measured 2.40e-05).
- The fallback backward feeds two independent fp32 casts of x, one per
  gradient branch; a single shared cast would keep one branch unrounded,
  autograd would sum mismatched partials, and dx would collapse to exactly
  0 where its two terms cancel.
- Double backward (create_graph=True) runs the eager fp32 formulation: dgate
  is bitwise-equal, dx passes the same cancellation bound, dgamma is fp32
  reduction-order noise (rel <= 1e-04); second-order ddx/ddg are bf16 leaf
  grads matching within 0.05 relative with mismatch fraction <= 2e-03, ddz
  within 1e-03 relative (fp32 reduction-order noise amplified by
  second-order cancellation; measured 6.9e-04 worst).

Test index:
- TestGatedRmsNormGatePredicate: _gated_rms_norm_ok accept/reject contract,
  including CPU-resident operands.
- TestGatedRmsNormKernelParity: kernel-route parity on production and
  boundary shapes, route engagement (function and module faces), strided
  upstream gradient, partial grad requests, no-grad forward, allocator
  poisoning, activation validation.
- TestGatedRmsNormFallbackRoutes: operands the gate rejects and the env knob
  off must bypass the kernel and reproduce the eager fallback bitwise.
- TestGatedRmsNormDoubleBackward: create_graph first/second-order parity.
- TestGatedRmsNormSelfTest: gated_fused_ok() verdict on this stack (including
  under torch.no_grad()); a forced selftest failure downgrades to the
  fallback and caches the verdict.

Requires an NPU device; runs under the repo conftest's
XTUNER_DETERMINISTIC=true default.
"""

from collections.abc import Callable

import pytest
import torch

pytest.importorskip("torch_npu")

import xtuner.v1.ops.gated_deltanet.rms_norm_gated_npu as _gated_mod
from xtuner.v1.ops.gated_deltanet.rms_norm_gated_npu import (
    RMSNormGated,
    _gated_rms_norm_fallback,
    _gated_rms_norm_ok,
    gated_fused_ok,
    zero_centered_fused_rms_norm_gate,
)
from xtuner.v1.utils.device import get_device


DEVICE = get_device()
requires_npu = pytest.mark.skipif(DEVICE != "npu", reason="fused gated RMSNorm kernels are NPU-only")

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
    return (_ordered_bf16_keys(a) - _ordered_bf16_keys(b)).abs().max().item()


def _run_pair(shape: tuple[int, ...], seed: int) -> dict[str, torch.Tensor]:
    """Run the public fused path and the eager fallback on identical inputs.

    Args:
        shape (tuple[int, ...]): Operand shape; the last dimension is the
            normalized width.
        seed (int): PRNG seed for x, gate, zero-centered weight and dy.

    Returns:
        dict[str, torch.Tensor]: keys ``out``/``ref`` (forward outputs),
        ``gx``/``rgx``, ``gg``/``rgg``, ``gzc``/``rgzc`` (grads w.r.t. x,
        gate, zero-centered weight; r-prefixed = fallback reference), and
        ``x``, ``g``, ``dy``, ``gamma`` (detached operands, gamma = zc + 1).
    """
    torch.manual_seed(seed)
    d = shape[-1]
    x = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
    g = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
    zc = (torch.randn(d, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
    dy = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
    out = zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
    gx, gg, gzc = torch.autograd.grad(out, (x, g, zc), dy)
    xr = x.detach().clone().requires_grad_()
    gr = g.detach().clone().requires_grad_()
    zcr = zc.detach().clone().requires_grad_()
    ref = _gated_rms_norm_fallback(xr, gr, zcr.float() + 1.0, _EPS)
    rgx, rgg, rgzc = torch.autograd.grad(ref, (xr, gr, zcr), dy)
    return {
        "out": out,
        "ref": ref,
        "gx": gx,
        "rgx": rgx,
        "gg": gg,
        "rgg": rgg,
        "gzc": gzc,
        "rgzc": rgzc,
        "x": x.detach(),
        "g": g.detach(),
        "dy": dy,
        "gamma": zc.detach() + 1.0,
    }


def _dx_cancellation_violations(case: dict[str, torch.Tensor]) -> int:
    """Count dx elements outside the cancellation-aware bound.

    Args:
        case (dict[str, torch.Tensor]): needs keys ``gx``, ``rgx``, ``x``,
            ``g``, ``dy``, ``gamma``.

    Returns:
        int: number of elements with |got - ref| above
        2^-6|ref| + 2^-12(|dn*rstd| + |x*r^3*b/D|).
    """
    d = case["x"].shape[-1]
    dy = case["dy"].float().cpu()
    g = case["g"].float().cpu()
    x = case["x"].float().cpu()
    w = case["gamma"].float().cpu()
    rf = torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS)
    t1 = dy * (g * torch.sigmoid(g)) * w
    b = (t1 * x).sum(-1, keepdim=True)
    t2 = x * (rf * rf * rf) * (b / d)
    got = case["gx"].float().cpu()
    ref = case["rgx"].float().cpu()
    bound = 2**-6 * ref.abs() + 2**-12 * (t1 * rf).abs() + 2**-12 * t2.abs()
    return int(((got - ref).abs() > bound).sum().item())


def _assert_kernel_parity(case: dict[str, torch.Tensor]) -> None:
    """Assert the fused kernel route matches the fallback reference.

    Args:
        case (dict[str, torch.Tensor]): the ``_run_pair`` result.
    """
    out, ref = case["out"], case["ref"]
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert torch.equal(out, ref)
    n = out.numel()

    dg_mism = (case["gg"] != case["rgg"]).float().mean().item()
    assert dg_mism <= max(1e-4, 4 / n), f"dgate mismatch fraction {dg_mism:.3e}"
    assert _bf16_ulp_distance(case["gg"], case["rgg"]) <= 1
    assert torch.isfinite(case["gg"].float()).all()

    dx_mism = (case["gx"] != case["rgx"]).float().mean().item()
    assert dx_mism <= max(2e-5, 4 / n), f"dx mismatch fraction {dx_mism:.3e}"
    assert _bf16_ulp_distance(case["gx"], case["rgx"]) <= 4
    violations = _dx_cancellation_violations(case)
    assert violations == 0, f"dx cancellation bound violated at {violations} elements"
    assert torch.isfinite(case["gx"].float()).all()
    assert case["gx"].abs().sum() > 0

    dw_rel = ((case["gzc"] - case["rgzc"]).abs() / (case["rgzc"].abs() + 1e-3)).max().item()
    assert dw_rel <= 1e-4, f"dgamma relative error {dw_rel:.3e}"
    assert torch.isfinite(case["gzc"]).all()
    assert torch.isfinite(out.float()).all()


def _spy_apply(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count _GatedRmsNormFn.apply calls while the patch is active.

    Args:
        monkeypatch (pytest.MonkeyPatch): active monkeypatch fixture.

    Returns:
        list[int]: single-element mutable call counter.
    """
    calls = [0]
    # Warm the one-shot selftest before installing the spy: its own .apply
    # call (through gated_fused_ok) must not land in the counter when a spy
    # test is the first to trigger it in this process (pytest -k, single-test
    # run).
    _gated_mod.gated_fused_ok()
    orig = _gated_mod._GatedRmsNormFn.apply

    def _spy(*args: object, **kwargs: object) -> torch.Tensor:
        calls[0] += 1
        return orig(*args, **kwargs)  # type: ignore[arg-type,return-value]

    monkeypatch.setattr(_gated_mod._GatedRmsNormFn, "apply", _spy)
    return calls


def _run_double(
    forward: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    shape: tuple[int, ...],
    seed: int,
) -> dict[str, torch.Tensor]:
    """Run forward plus double backward on deterministic inputs.

    Args:
        forward (Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]):
            Function mapping (x, gate, zero_centered_weight) to the output.
        shape (tuple[int, ...]): Operand shape.
        seed (int): PRNG seed.

    Returns:
        dict[str, torch.Tensor]: keys ``out``, first-order ``dx``/``dg``/``dz``,
        second-order ``ddx``/``ddg``/``ddz``, plus ``x``, ``g``, ``dy``,
        ``gamma`` for the cancellation bound.
    """
    torch.manual_seed(seed)
    d = shape[-1]
    x = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
    g = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
    zc = (torch.randn(d, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
    dy = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
    out = forward(x, g, zc)
    dx, dg, dz = torch.autograd.grad(out, (x, g, zc), dy, create_graph=True)
    loss2 = (dx * 2).sum() + (dg * 3).sum() + (dz * 4).sum()
    ddx, ddg, ddz = torch.autograd.grad(loss2, (x, g, zc))
    return {
        "out": out,
        "dx": dx,
        "dg": dg,
        "dz": dz,
        "ddx": ddx,
        "ddg": ddg,
        "ddz": ddz,
        "x": x.detach(),
        "g": g.detach(),
        "dy": dy,
        "gamma": zc.detach() + 1.0,
    }


def _fused_forward(x: torch.Tensor, g: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
    return zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)


def _reference_forward(x: torch.Tensor, g: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
    return _gated_rms_norm_fallback(x, g, zc.float() + 1.0, _EPS)


@requires_npu
class TestGatedRmsNormGatePredicate:
    def test_accepts_production_operand_pair(self):
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
        g = torch.randn_like(x)
        w = torch.ones(128, device=DEVICE, dtype=torch.float32)
        assert _gated_rms_norm_ok(x, g, w)

    def test_rejects_out_of_contract_operands(self):
        w = torch.ones(128, device=DEVICE, dtype=torch.float32)
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
        g = torch.randn_like(x)
        base = torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16)
        cases = [
            ("fp32 x", x.float(), g, w),
            ("fp32 gate", x, g.float(), w),
            ("cpu x", x.cpu(), g, w),
            ("cpu gate", x, g.cpu(), w),
            ("cpu gamma", x, g, w.cpu()),
            ("gate shape mismatch", x, g[:, :64].contiguous(), w),
            ("non-contiguous x", base[:, :128], torch.randn_like(base)[:, :128], w),
            ("non-contiguous gamma", x, g, torch.randn(128, 2, device=DEVICE, dtype=torch.float32)[:, 0]),
            ("bf16 gamma", x, g, w.to(torch.bfloat16)),
            ("2d gamma", x, g, w.reshape(1, 128)),
            ("gamma numel mismatch", x, g, w[:64]),
            ("empty batch", x[:0], g[:0], w),
            (
                "non-pow2 width",
                torch.randn(64, 96, device=DEVICE, dtype=torch.bfloat16),
                torch.randn(64, 96, device=DEVICE, dtype=torch.bfloat16),
                torch.ones(96, device=DEVICE, dtype=torch.float32),
            ),
            (
                "width below 8",
                torch.randn(64, 4, device=DEVICE, dtype=torch.bfloat16),
                torch.randn(64, 4, device=DEVICE, dtype=torch.bfloat16),
                torch.ones(4, device=DEVICE, dtype=torch.float32),
            ),
            (
                "width above 128",
                torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16),
                torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16),
                torch.ones(256, device=DEVICE, dtype=torch.float32),
            ),
            (
                "0-dim x",
                torch.ones((), device=DEVICE, dtype=torch.bfloat16),
                torch.ones((), device=DEVICE, dtype=torch.bfloat16),
                w[:1],
            ),
        ]
        for tag, xx, gg, ww in cases:
            assert not _gated_rms_norm_ok(xx, gg, ww), f"gate unexpectedly accepted {tag}"


@requires_npu
class TestGatedRmsNormKernelParity:
    def test_production_shapes_match_eager_fp32_chain(self):
        for shape in [(262144, 128), (1, 8192, 32, 128)]:
            case = _run_pair(shape, 44)
            assert _gated_rms_norm_ok(case["x"], case["g"], case["gamma"]), shape
            _assert_kernel_parity(case)

    def test_production_shapes_dx_bitwise_vs_fallback(self):
        # The kernel's dx carries the reference two-cast autograd face.
        # Reverting the kernel (or the fallback) to a single-cast closed
        # form breaks this pin, which the generic parity bounds cannot see.
        for shape in [(262144, 128), (1, 8192, 32, 128)]:
            case = _run_pair(shape, 44)
            assert torch.equal(case["gx"], case["rgx"]), shape

    def test_dgate_vendor_face_grade_bound(self):
        # The vendor SiluGrad association halves the dg grade vs the old
        # closed-form association (6.14e-06); the bound sits between the
        # two faces so reverting the association fails here.
        case = _run_pair((262144, 128), 44)
        dg_mism = (case["gg"] != case["rgg"]).float().mean().item()
        assert dg_mism <= 4.5e-06, f"dgate mismatch fraction {dg_mism:.3e}"

    def test_small_and_boundary_shapes_match_eager_fp32_chain(self):
        # 33 < BR exercises the row mask; (7, 8) pins the minimum width and
        # the single-program launch.
        for shape in [(2048, 128), (777, 128), (33, 64), (7, 8)]:
            case = _run_pair(shape, 44)
            assert _gated_rms_norm_ok(case["x"], case["g"], case["gamma"]), shape
            _assert_kernel_parity(case)

    def test_kernel_route_is_engaged(self, monkeypatch):
        calls = _spy_apply(monkeypatch)
        torch.manual_seed(5)
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        g = torch.randn_like(x).requires_grad_()
        zc = (torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
        out = zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
        out.float().sum().backward()
        assert calls[0] == 1

    def test_partial_grad_requests_match_full(self):
        torch.manual_seed(3)
        x0 = torch.randn(77, 128, device=DEVICE, dtype=torch.bfloat16)
        g0 = torch.randn_like(x0)
        zc0 = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        dy = torch.randn_like(x0)
        x = x0.clone().requires_grad_()
        g = g0.clone().requires_grad_()
        zc = zc0.clone().requires_grad_()
        out = zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
        full = torch.autograd.grad(out, (x, g, zc), dy)
        leaves0 = (x0, g0, zc0)
        for which in range(3):
            leaves = list(leaves0)
            leaves[which] = leaves0[which].clone().requires_grad_()
            xl, gl, zl = leaves
            out_i = zero_centered_fused_rms_norm_gate(xl, gl, zl, _EPS)
            grad_i = torch.autograd.grad(out_i, leaves[which], dy)
            assert torch.equal(grad_i[0], full[which]), f"partial grad {which} diverged"

    def test_strided_upstream_gradient_matches_reference(self):
        # dy arrives from the autograd engine and may be non-contiguous; the
        # backward must normalize it before the kernel launch.
        torch.manual_seed(21)
        x = torch.randn(77, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        g = torch.randn_like(x).requires_grad_()
        zc = (torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
        dy = torch.randn(77, 256, device=DEVICE, dtype=torch.bfloat16)[:, :128]
        assert not dy.is_contiguous() and dy.stride(-1) == 1
        out = zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
        gx, gg, gzc = torch.autograd.grad(out, (x, g, zc), dy)
        xr = x.detach().clone().requires_grad_()
        gr = g.detach().clone().requires_grad_()
        zcr = zc.detach().clone().requires_grad_()
        ref = _gated_rms_norm_fallback(xr, gr, zcr.float() + 1.0, _EPS)
        rgx, rgg, rgzc = torch.autograd.grad(ref, (xr, gr, zcr), dy)
        case = {
            "out": out,
            "ref": ref,
            "gx": gx,
            "rgx": rgx,
            "gg": gg,
            "rgg": rgg,
            "gzc": gzc,
            "rgzc": rgzc,
            "x": x.detach(),
            "g": g.detach(),
            "dy": dy,
            "gamma": zc.detach() + 1.0,
        }
        _assert_kernel_parity(case)

    def test_no_grad_forward_matches_reference(self):
        torch.manual_seed(9)
        x = torch.randn(77, 128, device=DEVICE, dtype=torch.bfloat16)
        g = torch.randn_like(x)
        zc = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        with torch.no_grad():
            out = zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
            ref = _gated_rms_norm_fallback(x, g, zc.float() + 1.0, _EPS)
        assert torch.equal(out, ref)

    def test_allocator_poisoning_does_not_leak_nan(self):
        # NaN-fill the allocator, free, then run: an unwritten row of
        # out/dx/dg or of the dgamma partials would surface as NaN.
        for shape in [(2048, 128), (33, 64)]:
            junk = [torch.full(shape, float("nan"), device=DEVICE, dtype=torch.bfloat16) for _ in range(4)]
            del junk
            case = _run_pair(shape, 45)
            _assert_kernel_parity(case)

    def test_rms_norm_gated_module_matches_fallback(self, monkeypatch):
        calls = _spy_apply(monkeypatch)
        torch.manual_seed(11)
        mod = RMSNormGated(128).to(DEVICE)
        with torch.no_grad():
            mod.weight.copy_(torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1 + 1.0)
        x = torch.randn(77, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        g = torch.randn_like(x).requires_grad_()
        dy = torch.randn_like(x)
        out = mod(x, g)
        assert calls[0] == 1, "module face did not route through the fused kernel"
        gx, gg, gw = torch.autograd.grad(out, (x, g, mod.weight), dy)
        xr = x.detach().clone().requires_grad_()
        gr = g.detach().clone().requires_grad_()
        wr = mod.weight.detach().clone().requires_grad_()
        ref = _gated_rms_norm_fallback(xr, gr, wr, mod.eps)
        rgx, rgg, rgw = torch.autograd.grad(ref, (xr, gr, wr), dy)
        case = {
            "out": out,
            "ref": ref,
            "gx": gx,
            "rgx": rgx,
            "gg": gg,
            "rgg": rgg,
            "gzc": gw,
            "rgzc": rgw,
            "x": x.detach(),
            "g": g.detach(),
            "dy": dy,
            "gamma": wr.detach(),
        }
        _assert_kernel_parity(case)

    def test_activation_validation(self):
        RMSNormGated(64, activation="swish")
        with pytest.raises(ValueError):
            RMSNormGated(64, activation="gelu")


@requires_npu
class TestGatedRmsNormFallbackRoutes:
    def test_non_pow2_width_routes_to_fallback(self, monkeypatch):
        calls = _spy_apply(monkeypatch)
        case = _run_pair((262144, 96), 44)
        assert calls[0] == 0
        assert not _gated_rms_norm_ok(case["x"], case["g"], case["gamma"])
        assert torch.equal(case["out"], case["ref"])
        assert torch.equal(case["gx"], case["rgx"])
        assert torch.equal(case["gg"], case["rgg"])
        assert torch.equal(case["gzc"], case["rgzc"])

    def test_fp32_noncontiguous_and_empty_route_to_fallback(self, monkeypatch):
        calls = _spy_apply(monkeypatch)
        torch.manual_seed(13)
        zc = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        base_x = torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16)
        base_g = torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16)
        cases = [
            (
                "fp32",
                torch.randn(64, 128, device=DEVICE, dtype=torch.float32).requires_grad_(),
                torch.randn(64, 128, device=DEVICE, dtype=torch.float32).requires_grad_(),
            ),
            ("non-contiguous", base_x[:, :128].requires_grad_(), base_g[:, :128].requires_grad_()),
            (
                "empty",
                torch.randn(0, 128, device=DEVICE, dtype=torch.bfloat16),
                torch.randn(0, 128, device=DEVICE, dtype=torch.bfloat16),
            ),
        ]
        for tag, x, g in cases:
            out = zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
            assert calls[0] == 0, f"{tag} unexpectedly hit the kernel"
            ref = _gated_rms_norm_fallback(x, g, zc.float() + 1.0, _EPS)
            assert torch.equal(out, ref), tag
        for tag, x, g in cases[:2]:
            x.grad = None
            g.grad = None
            out = zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
            out.float().sum().backward()
            assert torch.isfinite(x.grad.float()).all(), tag

    def test_env_knob_off_routes_to_fallback(self, monkeypatch):
        monkeypatch.setattr(_gated_mod, "_FUSED_GATED_NORM", False)
        calls = _spy_apply(monkeypatch)
        torch.manual_seed(17)
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        g = torch.randn_like(x).requires_grad_()
        zc = torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1
        out = zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
        assert calls[0] == 0
        assert torch.equal(out, _gated_rms_norm_fallback(x, g, zc.float() + 1.0, _EPS))


@requires_npu
class TestGatedRmsNormDoubleBackward:
    def test_second_order_matches_eager_chain(self):
        for shape, seed in [((2048, 128), 7), ((1, 512, 32, 128), 8), ((33, 64), 9)]:
            fused = _run_double(_fused_forward, shape, seed)
            ref = _run_double(_reference_forward, shape, seed)
            assert torch.equal(fused["out"], ref["out"]), shape
            n = fused["out"].numel()
            # First order through the eager backward branch.
            dg_mism = (fused["dg"] != ref["dg"]).float().mean().item()
            assert dg_mism <= max(1e-4, 4 / n), f"dgate mismatch fraction {dg_mism:.3e}"
            assert _bf16_ulp_distance(fused["dg"], ref["dg"]) <= 1
            case = {
                "gx": fused["dx"],
                "rgx": ref["dx"],
                "x": fused["x"],
                "g": fused["g"],
                "dy": fused["dy"],
                "gamma": fused["gamma"],
            }
            assert _dx_cancellation_violations(case) == 0, shape
            assert torch.isfinite(fused["dx"].float()).all()
            assert fused["dx"].abs().sum() > 0
            dz_rel = ((fused["dz"] - ref["dz"]).abs() / ref["dz"].abs().clamp_min(1e-3)).max().item()
            assert dz_rel <= 1e-4, f"dgamma rel {dz_rel:.3e}"
            # Second order: bf16 leaf grads (ddx/ddg) and fp32 ddz.
            for tag in ("ddx", "ddg"):
                got, want = fused[tag], ref[tag]
                mism = (got != want).float().mean().item()
                assert mism <= max(2e-3, 4 / n), f"{tag} mismatch fraction {mism:.3e}"
                rel = ((got.float() - want.float()).abs() / want.float().abs().clamp_min(1e-6)).max().item()
                assert rel <= 0.05, f"{tag} rel {rel:.3e}"
                assert torch.isfinite(got.float()).all()
            # ddz is fp32 reduction-order noise amplified by second-order
            # cancellation; worst measured 6.9e-04 on the 33-row shape.
            ddz_rel = ((fused["ddz"] - ref["ddz"]).abs() / ref["ddz"].abs().clamp_min(1e-3)).max().item()
            assert ddz_rel <= 1e-3, f"ddz rel {ddz_rel:.3e}"
            assert torch.isfinite(fused["ddz"]).all()


@requires_npu
class TestGatedRmsNormSelfTest:
    def test_gated_fused_ok_is_true(self):
        assert gated_fused_ok() is True

    def test_selftest_passes_under_no_grad(self, monkeypatch):
        # The first fused call in a process can happen under torch.no_grad()
        # (e.g. an inference warmup); the probe must force grad on or the
        # class would permanently downgrade to the fallback.
        monkeypatch.setattr(_gated_mod, "_selftest_done", False)
        with torch.no_grad():
            assert _gated_mod._gated_kernel_selftest() is True
        assert _gated_mod.gated_fused_ok() is True

    def test_selftest_failure_downgrades_and_caches(self, monkeypatch):
        calls = _spy_apply(monkeypatch)  # also warms the real selftest first
        probes: list[int] = []

        def _fail() -> bool:
            probes.append(1)
            return False

        monkeypatch.setattr(_gated_mod, "_selftest_done", False)
        monkeypatch.setattr(_gated_mod, "_selftest_ok", False)
        monkeypatch.setattr(_gated_mod, "_gated_kernel_selftest", _fail)
        assert _gated_mod.gated_fused_ok() is False
        assert _gated_mod.gated_fused_ok() is False
        assert len(probes) == 1, "verdict not cached after the first probe"
        torch.manual_seed(23)
        x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        g = torch.randn_like(x).requires_grad_()
        zc = (torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.1).requires_grad_()
        out = _gated_mod.zero_centered_fused_rms_norm_gate(x, g, zc, _EPS)
        assert calls[0] == 0, "downgraded route unexpectedly hit the kernel"
        assert torch.equal(out, _gated_rms_norm_fallback(x, g, zc.float() + 1.0, _EPS))
        out.float().sum().backward()
        assert torch.isfinite(x.grad.float()).all()


class TestDirectLaunchIntSpec:
    """The direct-launch cache key must discriminate every triton
    specialization axis, including the i32/i64 value-range width class."""

    def test_int_spec_distinguishes_i32_i64_width_class(self) -> None:
        from xtuner.v1.ops.act_fn import _int_spec

        # Same ==1/%16 profile on opposite sides of the 2**31 boundary: with
        # only (v == 1, v % 16 == 0) these two collided on the cache key and
        # the i64-needing launch replayed the i32-signature binary.
        i32_side = 2_000_000_000
        i64_side = 2_200_000_000
        assert i32_side % 16 == 0 and i64_side % 16 == 0
        assert _int_spec(i32_side)[:2] == _int_spec(i64_side)[:2]
        assert _int_spec(i32_side) != _int_spec(i64_side)
        assert _int_spec(2**31 - 1)[2] is True
        assert _int_spec(2**31)[2] is False
        assert _int_spec(-(2**31))[2] is True
        assert _int_spec(-(2**31) - 1)[2] is False
