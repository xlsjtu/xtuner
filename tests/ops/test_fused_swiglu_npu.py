"""Parity and routing tests for the fused SwiGLU op (#2128, NPU/Triton).

The op under test (``xtuner/v1/ops/fused_swiglu.py``, behind the
``XTUNER_NPU_FUSED_SWIGLU`` knob -- default on, the production launch exports
``1``) replaces the two-pass ``silu(gate) * up`` forward and the two-pass
backward with one memory pass each. It serves two module faces:
``FusedSwiGLUMLP`` (the production decoder MLP; hidden 4096, intermediate
12288, 8192 tokens per micro-step -> gate/up (8192, 12288) bf16) and
``DenseMLP`` (the secondary consumer used when no mlp override is passed and
``hidden_act == "silu"``).

Characterization (NPU, bf16 operands, seed 45, deterministic mode):
- The route is fp32-grade on every production face: the kernels upcast each
  operand to fp32 at load and round once at the store -- the same rounding
  structure as the ``FusedSwiGLUMLP`` eager fallback
  ``(F.silu(gate.float()) * up.float()).to(bf16)``, which is the fp32
  reference chain used throughout this suite.
- Forward is bitwise-equal to that chain on every face measured: the
  production (8192, 12288) face (100.7M elements, bitwise-stable across
  calls), 2D/1D/3D/odd-size small faces, n == 1, the gate-is-up alias, the
  grid-stride kernels, and both module faces. Against a CPU float64 truth
  rounded once to bf16 both routes sit within 1 bf16 ulp (measured) at
  (512, 12288) and at 0 ulp at (256, 128) -- the same bf16 rounding floor.
- Backward: du (grad wrt up) is bitwise-equal to the chain everywhere; dg
  (grad wrt gate) is within 1 bf16 ulp on the production face (mismatch
  fraction 2.59e-06 -- the vendor SiluGrad association with BiSheng's fma
  uplift of mul(X, 1+Y), one rounding fewer than the eager chain; the old
  closed-form association sat at 5.45e-06) and bitwise at (256, 128).
  Both routes share the 1.66e-03 relative-Frobenius bf16-dout floor against
  fp64 analytic grads. A strided upstream grad is folded via
  ``contiguous()`` and produces bitwise-identical results.
- dtype faces: with an fp32 input the route deviates from the chain only by
  fp32 multiply-association noise (the kernel computes
  ``(u * g) * sigmoid(g)``, the chain ``(g * sigmoid(g)) * u``; forward
  rel-Fro 5.1e-08, dg 5.6e-08, du 0); an fp16 input stays within 1 ulp
  (measured) on forward and dg, with du bitwise.
- Grid dispatch: the production numel (100.7M) launches the single-shot
  kernels (12288 blocks, inside the 65535 coreDim cap); the grid-stride
  pair only engages above 536,862,720 elements (65535 x 8192, > 1 GiB bf16
  per operand), unreachable in production, so those kernels are pinned here
  by direct launches (48 programs over 123/245 blocks -- a multi-iteration
  loop).
- Module faces: ``FusedSwiGLUMLP`` routes knob-"1" to the fused kernel and
  its eager fallback IS the fp32 chain, so both branches agree bitwise.
  ``DenseMLP`` falls back to the plain bf16 two-pass ``F.silu(gate) * up``;
  enabling the knob moves its output onto the fp32-chain value (measured
  29119 ulp from the bf16 tail) -- a real single-rounding upgrade, not a
  bit-preserving swap. Non-silu activations keep the eager path even with
  the knob on.
- The knob is exact ``"1"`` (default on): ``"true"``/``"on"``/``"yes"`` do
  NOT enable it (unlike the ZC-norm knob's truthy set). It is read once at
  import into ``_FUSED_SWIGLU_ENABLED`` and returned by
  ``fused_swiglu_enabled()``; runtime env edits are inert, and built modules
  keep their construction-time route (pinned below).
- Known gaps, characterized rather than fixed: no double backward
  (create_graph first order succeeds but detaches; the second order raises
  RuntimeError, while the fp32 chain supports it fully -- no production
  create_graph consumer on this face); the entrypoint requires contiguous
  gate/up and raises ValueError otherwise (both module consumers
  pre-materialize contiguous operands -- FusedSwiGLUMLP via ``.contiguous()``
  on the chunk views, DenseMLP via fresh linear outputs); the entrypoint
  performs no dtype validation, so a mixed-dtype call runs the same fp32
  kernel math and returns gate's dtype (``empty_like(gate)``), matching the
  chain's ``.to(gate.dtype)`` rounding (pinned below; both module consumers
  pass same-dtype operands from the same linear layer); a 0-element input
  skips the launch and returns an empty tensor (a 0-block launch would fail).

Test index:
- TestSwigluForwardParity: forward parity on the production face and
  boundary shapes, fp64 anchors, fp32/fp16 dtype faces (forward and
  backward), the gate-is-up alias, no-grad forward, call determinism.
- TestSwigluBackwardParity: dg/du parity vs the chain and fp64 analytic
  grads, strided upstream grads, empty/tiny inputs, partial grad requests,
  and the double-backward limitation (with the chain as the working
  control).
- TestSwigluGridDispatch: the single-shot/grid-stride crossover at the
  65535-block cap (the production numel stays single-shot at 12288 blocks;
  including the backward's 4096 re-grid) and direct grid-stride kernel
  launches pinned against the single-shot route.
- TestSwigluEntryContract: shape-mismatch and per-operand non-contiguous
  ValueErrors, the exact-"1" knob semantics read live, and the mixed-dtype
  entry behavior.
- TestSwigluModuleFaces: FusedSwiGLUMLP and DenseMLP routing with call
  spies (knob-on engagement, default/``"true"`` eager branches,
  construction-time knob caching, the DenseMLP bf16-tail fallback and its
  fp32 upgrade under the knob, non-silu immunity).

Requires an NPU device; runs under the repo conftest's
XTUNER_DETERMINISTIC=true default.
"""

import importlib

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xtuner.v1.module.decoder_layer.dense_decoder_layer import DenseMLP
from xtuner.v1.module.decoder_layer.fused_swiglu import FusedSwiGLUMLP
from xtuner.v1.ops import fused_swiglu as fused_swiglu_ops
from xtuner.v1.ops.fused_swiglu import (
    _grid,
    _swiglu_bwd_kernel_gs,
    _swiglu_fwd_kernel_gs,
    fused_swiglu,
    fused_swiglu_enabled,
)
from xtuner.v1.utils.device import get_device


DEVICE = get_device()
requires_npu = pytest.mark.skipif(DEVICE != "npu", reason="the fused SwiGLU kernels are NPU-only")

_PRODUCTION_SHAPE = (8192, 12288)


def _chain(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """The fp32 reference chain (the FusedSwiGLUMLP eager fallback).

    Args:
        gate (torch.Tensor): Gate operand.
        up (torch.Tensor): Up operand, same shape as ``gate``.

    Returns:
        torch.Tensor: ``(F.silu(gate.float()) * up.float()).to(gate.dtype)``.
    """
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def _ulp_distance(a: torch.Tensor, b: torch.Tensor) -> int:
    """Distance in bf16/fp16 ulps between two same-shape fp16-family tensors.

    Args:
        a (torch.Tensor): First tensor (bfloat16 or float16).
        b (torch.Tensor): Second tensor, same shape and dtype.

    Returns:
        int: Max elementwise distance measured in representable ulps of the
        float bit-pattern order (0 == bitwise-equal).
    """
    ka = a.view(torch.int16).to(torch.int32) & 0xFFFF
    kb = b.view(torch.int16).to(torch.int32) & 0xFFFF
    ordered_a = torch.where(ka < 0x8000, ka + 0x8000, 0xFFFF - ka)
    ordered_b = torch.where(kb < 0x8000, kb + 0x8000, 0xFFFF - kb)
    return int((ordered_a - ordered_b).abs().max().item())


def _rel_fro(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative Frobenius distance of ``a`` against ``b`` (both promoted to
    float64 on the CPU).

    Args:
        a (torch.Tensor): Measured tensor.
        b (torch.Tensor): Reference tensor.

    Returns:
        float: ``||a - b||_F / ||b||_F``.
    """
    af = a.detach().cpu().double()
    bf = b.detach().cpu().double()
    return float(((af - bf).norm() / bf.norm()).item())


def _fp64_truth(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """CPU float64 silu(gate) * up rounded once to the operand dtype.

    Args:
        gate (torch.Tensor): Gate operand (bf16, NPU).
        up (torch.Tensor): Up operand (bf16, NPU).

    Returns:
        torch.Tensor: The once-rounded truth, back on the NPU device.
    """
    gd = gate.detach().cpu().double()
    ud = up.detach().cpu().double()
    return (gd * torch.sigmoid(gd) * ud).to(gate.dtype).to(gate.device)


def _fp64_grads(gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU float64 analytic (dg, du) for the silu(gate) * up backward.

    Args:
        gate (torch.Tensor): Gate operand (bf16, NPU).
        up (torch.Tensor): Up operand (bf16, NPU).
        dout (torch.Tensor): Upstream gradient (bf16, NPU).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(dg, du)`` in float64 on the CPU.
    """
    gd = gate.detach().cpu().double()
    ud = up.detach().cpu().double()
    dd = dout.detach().cpu().double()
    sig = torch.sigmoid(gd)
    dg = dd * ud * sig * (1.0 + gd * (1.0 - sig))
    du = dd * gd * sig
    return dg, du


def _spy_calls(monkeypatch: pytest.MonkeyPatch, target: str) -> list[int]:
    """Patch a module attribute path with a call-counting spy.

    Args:
        monkeypatch (pytest.MonkeyPatch): The active monkeypatch fixture.
        target (str): Dotted path ``"pkg.mod.attr"``; the attribute is
            resolved and rebound on its owning module, so production callers
            that imported the name at module load are intercepted.

    Returns:
        list[int]: List that records one entry per call while patched.
    """
    module_name, attr = target.rsplit(".", 1)
    module = importlib.import_module(module_name)
    real = getattr(module, attr)
    calls: list[int] = []

    def spy(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, attr, spy)
    return calls


@requires_npu
class TestSwigluForwardParity:
    def test_production_face_bitwise_vs_fp32_chain(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(*_PRODUCTION_SHAPE, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(*_PRODUCTION_SHAPE, device=DEVICE, dtype=torch.bfloat16)
        out = fused_swiglu(gate, up)
        assert torch.equal(out, _chain(gate, up))
        # Bitwise-stable across calls (elementwise op, no reduction order).
        assert torch.equal(out, fused_swiglu(gate, up))

    def test_forward_faces_bitwise_vs_chain(self) -> None:
        for shape in [(256, 128), (100, 4096), (4096,), (2, 3, 4096), (8195,), (1,)]:
            torch.manual_seed(45)
            gate = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
            up = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
            assert torch.equal(fused_swiglu(gate, up), _chain(gate, up)), shape

    def test_forward_within_fp64_truth(self) -> None:
        for shape in [(512, 12288), (256, 128)]:
            torch.manual_seed(45)
            gate = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
            up = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16)
            truth = _fp64_truth(gate, up)
            out = fused_swiglu(gate, up)
            ref = _chain(gate, up)
            # Both routes sit on the same once-rounded bf16 floor (measured: 1 ulp
            # at (512, 12288), 0 at (256, 128)).
            assert _ulp_distance(out, truth) <= 2, shape
            assert _ulp_distance(ref, truth) <= 2, shape
            assert _ulp_distance(out, ref) <= 2, shape

    def test_fp32_input_face_association_noise(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(256, 4096, device=DEVICE, dtype=torch.float32)
        up = torch.randn(256, 4096, device=DEVICE, dtype=torch.float32)
        out = fused_swiglu(gate, up)
        # The kernel computes (u * g) * sigmoid(g), the chain (g * sigmoid(g)) * u:
        # same fp32 grade, pure multiply-association noise (measured 5.1e-08).
        assert _rel_fro(out, _chain(gate, up)) <= 1e-07
        dout = torch.randn(256, 4096, device=DEVICE, dtype=torch.float32) * 0.05
        g1 = gate.clone().requires_grad_()
        u1 = up.clone().requires_grad_()
        fused_swiglu(g1, u1).backward(dout)
        g2 = gate.clone().requires_grad_()
        u2 = up.clone().requires_grad_()
        _chain(g2, u2).backward(dout)
        assert g1.grad is not None and g2.grad is not None
        assert u1.grad is not None and u2.grad is not None
        # Same association noise in dg (measured 5.6e-08); du is a pure product.
        assert _rel_fro(g1.grad, g2.grad) <= 1e-07
        assert torch.equal(u1.grad, u2.grad)

    def test_fp16_input_face_within_ulp(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(256, 4096, device=DEVICE, dtype=torch.float16)
        up = torch.randn(256, 4096, device=DEVICE, dtype=torch.float16)
        assert _ulp_distance(fused_swiglu(gate, up), _chain(gate, up)) <= 2
        dout = torch.randn(256, 4096, device=DEVICE, dtype=torch.float16) * 0.05
        g1 = gate.clone().requires_grad_()
        u1 = up.clone().requires_grad_()
        fused_swiglu(g1, u1).backward(dout)
        g2 = gate.clone().requires_grad_()
        u2 = up.clone().requires_grad_()
        _chain(g2, u2).backward(dout)
        assert g1.grad is not None and g2.grad is not None
        assert u1.grad is not None and u2.grad is not None
        # Measured: dg 1 ulp, du bitwise (same structure as the bf16 face).
        assert _ulp_distance(g1.grad, g2.grad) <= 2
        assert torch.equal(u1.grad, u2.grad)

    def test_gate_up_alias_matches_chain(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
        assert torch.equal(fused_swiglu(gate, gate), _chain(gate, gate))

    def test_no_grad_forward_matches_grad_mode(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        with torch.no_grad():
            out = fused_swiglu(gate, up)
        assert torch.equal(out, fused_swiglu(gate, up))


@requires_npu
class TestSwigluBackwardParity:
    def _route_grads(
        self, gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor, fused: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = gate.clone().requires_grad_()
        u = up.clone().requires_grad_()
        if fused:
            fused_swiglu(g, u).backward(dout)
        else:
            _chain(g, u).backward(dout)
        assert g.grad is not None and u.grad is not None
        return g.grad, u.grad

    def test_production_grads_match_chain(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(*_PRODUCTION_SHAPE, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(*_PRODUCTION_SHAPE, device=DEVICE, dtype=torch.bfloat16)
        dout = torch.randn(*_PRODUCTION_SHAPE, device=DEVICE, dtype=torch.bfloat16) * 0.05
        dg_fused, du_fused = self._route_grads(gate, up, dout, fused=True)
        dg_chain, du_chain = self._route_grads(gate, up, dout, fused=False)
        # du is structurally bitwise; dg follows the vendor SiluGrad
        # association (measured: 1 ulp, mismatch fraction 2.59e-06; the old
        # closed-form association sat at 5.45e-06 -- the bound below
        # discriminates the two faces).
        dg_mism = (dg_fused != dg_chain).float().mean().item()
        assert dg_mism <= 4.0e-06, f"dgate mismatch fraction {dg_mism:.3e}"
        assert _ulp_distance(dg_fused, dg_chain) <= 1
        assert torch.equal(du_fused, du_chain)

    def test_small_face_grads_bitwise_vs_chain(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        dout = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16) * 0.05
        dg_fused, du_fused = self._route_grads(gate, up, dout, fused=True)
        dg_chain, du_chain = self._route_grads(gate, up, dout, fused=False)
        assert torch.equal(dg_fused, dg_chain)
        assert torch.equal(du_fused, du_chain)

    def test_grads_share_fp64_floor(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(512, 12288, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(512, 12288, device=DEVICE, dtype=torch.bfloat16)
        dout = torch.randn(512, 12288, device=DEVICE, dtype=torch.bfloat16) * 0.05
        dg_fused, du_fused = self._route_grads(gate, up, dout, fused=True)
        dg_chain, du_chain = self._route_grads(gate, up, dout, fused=False)
        dg_truth, du_truth = _fp64_grads(gate, up, dout)
        # Both routes sit on the same bf16-dout rounding floor vs fp64 (measured
        # 1.66e-03) and agree with each other far below it.
        assert _rel_fro(dg_fused, dg_truth) <= 2.5e-03
        assert _rel_fro(dg_chain, dg_truth) <= 2.5e-03
        assert _rel_fro(du_fused, du_truth) <= 2.5e-03
        assert _rel_fro(du_chain, du_truth) <= 2.5e-03
        assert _rel_fro(dg_fused, dg_chain) <= 1e-05
        assert _rel_fro(du_fused, du_chain) <= 1e-05

    def test_strided_upstream_grad_bitwise(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        wide = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
        dout = wide[:, :128]
        assert not dout.is_contiguous()
        dg_fused, du_fused = self._route_grads(gate, up, dout, fused=True)
        dg_chain, du_chain = self._route_grads(gate, up, dout, fused=False)
        # backward() folds the strided grad via contiguous(); results are bitwise
        # against the chain and against the same grad passed contiguously.
        assert torch.equal(dg_fused, dg_chain)
        assert torch.equal(du_fused, du_chain)
        dg_contig, du_contig = self._route_grads(gate, up, dout.contiguous(), fused=True)
        assert torch.equal(dg_fused, dg_contig)
        assert torch.equal(du_fused, du_contig)

    def test_empty_input_skips_launch(self) -> None:
        gate = torch.empty(0, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        up = torch.empty(0, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        out = fused_swiglu(gate, up)
        assert out.numel() == 0
        out.backward(torch.empty(0, device=DEVICE, dtype=torch.bfloat16))
        assert gate.grad is not None and gate.grad.numel() == 0
        assert up.grad is not None and up.grad.numel() == 0

    def test_single_element_grads_match_chain(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(1, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(1, device=DEVICE, dtype=torch.bfloat16)
        dout = torch.randn(1, device=DEVICE, dtype=torch.bfloat16) * 0.05
        dg_fused, du_fused = self._route_grads(gate, up, dout, fused=True)
        dg_chain, du_chain = self._route_grads(gate, up, dout, fused=False)
        assert _ulp_distance(dg_fused, dg_chain) <= 1
        # du is structurally a single fp32 product rounded once: bitwise, like
        # every other face.
        assert torch.equal(du_fused, du_chain)

    def test_partial_grad_request(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16)
        dout = torch.randn(256, 128, device=DEVICE, dtype=torch.bfloat16) * 0.05
        dg_both, _ = self._route_grads(gate, up, dout, fused=True)
        g = gate.clone().requires_grad_()
        fused_swiglu(g, up.clone()).backward(dout)
        assert g.grad is not None
        # The kernel always computes both grads; the engine drops the one for the
        # non-requiring operand and the kept grad is unchanged.
        assert torch.equal(g.grad, dg_both)

    def test_double_backward_unsupported_fused(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        up = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        out = fused_swiglu(gate, up)
        out.sum().backward(create_graph=True)
        assert gate.grad is not None
        # The triton backward is not autograd-tracked, so the second order fails
        # loud instead of silently differentiating a detached graph.
        with pytest.raises(RuntimeError, match="does not require grad"):
            gate.grad.sum().backward()

    def test_double_backward_supported_chain_control(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        up = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16).requires_grad_()
        _chain(gate, up).sum().backward(create_graph=True)
        assert gate.grad is not None
        gate.grad.sum().backward()  # the fp32 chain differentiates fully


@requires_npu
class TestSwigluGridDispatch:
    def test_grid_single_shot_at_production_and_boundary(self) -> None:
        # Production: 100.7M elements -> 12288 blocks, single-shot.
        assert _grid(8192 * 12288, 8192) == (8192, 12288, 12288, True)
        # Exactly at the 65535 coreDim cap: still single-shot.
        assert _grid(65535 * 8192, 8192) == (8192, 65535, 65535, True)
        # One element past: grid-stride with a full 65535 grid.
        assert _grid(65535 * 8192 + 1, 8192) == (8192, 65536, 65535, False)
        # The backward re-grids its grid-stride variant at BLOCK 4096 (UB budget).
        assert _grid(65535 * 8192 + 1, 4096) == (4096, 131071, 65535, False)

    def test_grid_stride_kernels_match_single_shot(self) -> None:
        torch.manual_seed(45)
        n = 1_000_000
        gate = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
        dout = torch.randn(n, device=DEVICE, dtype=torch.bfloat16) * 0.05
        # 48 programs over 123/245 blocks: every program runs the tile loop
        # multiple times, exercising the grid-stride addressing.
        out = torch.empty_like(gate)
        n_blocks = (n + 8192 - 1) // 8192
        assert n_blocks > 48
        _swiglu_fwd_kernel_gs[(48,)](gate, up, out, n, n_blocks, BLOCK=8192)
        assert torch.equal(out, _chain(gate, up))
        dgate = torch.empty_like(gate)
        dup = torch.empty_like(up)
        n_blocks_bwd = (n + 4096 - 1) // 4096
        assert n_blocks_bwd > 48
        _swiglu_bwd_kernel_gs[(48,)](gate, up, dout, dgate, dup, n, n_blocks_bwd, BLOCK=4096)
        g = gate.clone().requires_grad_()
        u = up.clone().requires_grad_()
        fused_swiglu(g, u).backward(dout)
        assert g.grad is not None and u.grad is not None
        assert torch.equal(dgate, g.grad)
        assert torch.equal(dup, u.grad)


@requires_npu
class TestSwigluEntryContract:
    def test_shape_mismatch_raises(self) -> None:
        gate = torch.randn(4, 8, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(4, 9, device=DEVICE, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="shape mismatch"):
            fused_swiglu(gate, up)

    def test_non_contiguous_raises(self) -> None:
        gate = torch.randn(8, 4, device=DEVICE, dtype=torch.bfloat16).t()
        up = torch.randn(4, 8, device=DEVICE, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="contiguous"):
            fused_swiglu(gate, up)
        # The guard is per-operand: a strided up with a contiguous gate raises too.
        gate_c = torch.randn(4, 8, device=DEVICE, dtype=torch.bfloat16)
        up_strided = torch.randn(8, 4, device=DEVICE, dtype=torch.bfloat16).t()
        with pytest.raises(ValueError, match="contiguous"):
            fused_swiglu(gate_c, up_strided)

    def test_enabled_flag_semantics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The knob parses once at import into _FUSED_SWIGLU_ENABLED (exact "1"
        # only, unlike the ZC-norm knob's truthy set); the entry contract is
        # that fused_swiglu_enabled() mirrors that module flag and runtime env
        # edits are inert.
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", True)
        assert fused_swiglu_enabled() is True
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", False)
        assert fused_swiglu_enabled() is False
        monkeypatch.setenv("XTUNER_NPU_FUSED_SWIGLU", "1")
        assert fused_swiglu_enabled() is False

    def test_mixed_dtype_returns_gate_dtype_matching_chain(self) -> None:
        torch.manual_seed(45)
        gate = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
        up = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        out = fused_swiglu(gate, up)
        # No dtype validation at the entry: out is allocated empty_like(gate) and
        # the kernel upcasts both operands, so the mixed call lands on the chain's
        # .to(gate.dtype) value. Both module consumers pass same-dtype operands.
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, _chain(gate, up))


@requires_npu
class TestSwigluModuleFaces:
    def _build_mlp(self) -> FusedSwiGLUMLP:
        torch.manual_seed(45)
        mlp = FusedSwiGLUMLP(64, 96).to(device=DEVICE, dtype=torch.bfloat16)
        # build_linear() is declared as nn.Module; narrow for .weight access.
        assert isinstance(mlp.fc1, nn.Linear) and isinstance(mlp.fc2, nn.Linear)
        with torch.no_grad():
            mlp.fc1.weight.copy_(torch.randn(192, 64) * 0.05)
            mlp.fc2.weight.copy_(torch.randn(64, 96) * 0.05)
        return mlp

    def test_mlp_knob_on_routes_fused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", True)
        mlp = self._build_mlp()
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.fused_swiglu.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = mlp(x)
        assert calls == [1]
        gate, up = mlp.fc1(x).chunk(2, dim=-1)
        assert torch.equal(y, mlp.fc2(_chain(gate.contiguous(), up.contiguous())))

    def test_mlp_knob_off_routes_eager_chain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", False)
        mlp = self._build_mlp()
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.fused_swiglu.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = mlp(x)
        assert calls == []
        # The fallback IS the fp32 chain, so both branches agree bitwise.
        gate, up = mlp.fc1(x).chunk(2, dim=-1)
        assert torch.equal(y, mlp.fc2(_chain(gate.contiguous(), up.contiguous())))

    def test_mlp_default_routes_fused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Import-time default (env unset in the test process) is on.
        assert fused_swiglu_ops._FUSED_SWIGLU_ENABLED is True
        mlp = self._build_mlp()
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.fused_swiglu.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = mlp(x)
        assert calls != []
        # The fused face is aligned with the reference chain, so the default
        # route still matches the eager chain bitwise.
        gate, up = mlp.fc1(x).chunk(2, dim=-1)
        assert torch.equal(y, mlp.fc2(_chain(gate.contiguous(), up.contiguous())))

    def test_mlp_truthy_string_stays_eager(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", False)
        # Runtime env edits are inert: a truthy string cannot unfreeze the flag.
        monkeypatch.setenv("XTUNER_NPU_FUSED_SWIGLU", "true")
        mlp = self._build_mlp()
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.fused_swiglu.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = mlp(x)
        assert mlp.use_fused_swiglu is False
        assert calls == []
        gate, up = mlp.fc1(x).chunk(2, dim=-1)
        assert torch.equal(y, mlp.fc2(_chain(gate.contiguous(), up.contiguous())))

    def test_mlp_caches_knob_at_construction(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", True)
        mlp = self._build_mlp()
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", False)
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.fused_swiglu.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        mlp(x)
        # The route is frozen at construction; a later flag flip does not rebuild.
        assert calls == [1]

    def _build_dense(self) -> DenseMLP:
        torch.manual_seed(45)
        dense = DenseMLP(hidden_size=64, intermediate_size=96, hidden_act="silu").to(
            device=DEVICE, dtype=torch.bfloat16
        )
        assert (
            isinstance(dense.gate_proj, nn.Linear)
            and isinstance(dense.up_proj, nn.Linear)
            and isinstance(dense.down_proj, nn.Linear)
        )
        with torch.no_grad():
            dense.gate_proj.weight.copy_(torch.randn(96, 64) * 0.05)
            dense.up_proj.weight.copy_(torch.randn(96, 64) * 0.05)
            dense.down_proj.weight.copy_(torch.randn(64, 96) * 0.05)
        return dense

    def test_dense_mlp_fused_upgrades_to_fp32_chain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", True)
        dense = self._build_dense()
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.dense_decoder_layer.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = dense(x)
        assert calls == [1]
        gate, up = dense.gate_proj(x), dense.up_proj(x)
        # The fused route lands on the fp32-chain value, away from the bf16 tail
        # this consumer would otherwise compute (measured: 29119 ulp) -- a real
        # single-rounding upgrade, pinned as a routing-level numerical change.
        assert torch.equal(y, dense.down_proj(_chain(gate, up)))
        assert _ulp_distance(y, dense.down_proj(F.silu(gate) * up)) >= 1

    def test_dense_mlp_knob_off_is_bf16_tail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", False)
        dense = self._build_dense()
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.dense_decoder_layer.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = dense(x)
        assert calls == []
        gate, up = dense.gate_proj(x), dense.up_proj(x)
        assert torch.equal(y, dense.down_proj(F.silu(gate) * up))

    def test_dense_mlp_default_routes_fused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Import-time default (env unset in the test process) is on.
        assert fused_swiglu_ops._FUSED_SWIGLU_ENABLED is True
        dense = self._build_dense()
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.dense_decoder_layer.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = dense(x)
        assert calls != []
        # DenseMLP's fused path is a real single-rounding upgrade, not a
        # bit-preserving swap of the bf16 tail: the default output equals
        # the fp32-chain fused value.
        gate, up = dense.gate_proj(x), dense.up_proj(x)
        assert torch.equal(y, dense.down_proj(fused_swiglu(gate.contiguous(), up.contiguous())))

    def test_dense_mlp_non_silu_act_ignores_knob(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(fused_swiglu_ops, "_FUSED_SWIGLU_ENABLED", True)
        dense = DenseMLP(hidden_size=64, intermediate_size=96, hidden_act="gelu").to(
            device=DEVICE, dtype=torch.bfloat16
        )
        assert dense.use_fused_swiglu is False
        calls = _spy_calls(monkeypatch, "xtuner.v1.module.decoder_layer.dense_decoder_layer.fused_swiglu")
        torch.manual_seed(45)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        y = dense(x)
        # The silu-only condition keeps gelu on the eager unary path even with the
        # knob on, and the output stays the module's own act_fn combine.
        assert calls == []
        gate, up = dense.gate_proj(x), dense.up_proj(x)
        assert torch.equal(y, dense.down_proj(dense.act_fn(gate, up)))
