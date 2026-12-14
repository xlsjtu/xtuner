"""Cross-die operand-dispatch regression tests for the NPU fused gated RMSNorm.

Triton on this platform picks the launch device from
``torch.npu.current_device()``, never from the operands, while plain torch and
the aclnn ops dispatch on the tensor's device. The shared launcher
``_direct_launch`` (``xtuner/v1/ops/act_fn.py``) must therefore follow the
operands' device: with a fresh process whose current device is die 0 and
operands resident on die 2 (the first die of the second chip), a launcher that
dispatches on the current device executes the kernel on the wrong die with
pointers into another chip. The pre-fix bug returned garbage or faulted on
every call, and the self-test ``gated_fused_ok()`` with ``LOCAL_RANK=2``
printed ``[rms_norm_gated] fused kernel self-test failed (...)`` and returned
False, permanently pinning the fp32 python fallback. Dies 0 and 1 share chip 0,
so a wrong-device launch between them silently computes correct results; the
operand die here is 2 to stay inside the cross-chip failure regime.

Test index:
- TestGatedRmsNormCrossDieDispatch: ``zero_centered_fused_rms_norm_gate``
    forward output and all three input gradients (x, gate, zero-centered
    weight) on operands resident on a non-current cross-chip die match the
    module's documented fp32 fallback, on the first call (kernel-compile
    path) and again on the second call (compiled-kernel replay from the
    process-level ``_DIRECT_LAUNCH_CACHE``); the fused kernel branch must
    engage, and the caller's current device must be unchanged afterwards.
- TestGatedFusedSelfTestCrossDie: ``gated_fused_ok()`` returns True when
    ``LOCAL_RANK`` points at a non-current cross-chip die, with the cached
    verdict (``_selftest_done``/``_selftest_ok``) reset first so a stale
    verdict from another die cannot mask a failure.

Requires at least 3 NPU dies. Never calls ``torch.npu.set_device``; the
process keeps its fresh-process current device (die 0) throughout. The fused
branch's numerics are checked against the module's own fp32 fallback
(``_gated_rms_norm_fallback``) at the module self-test's tolerances; no bare
triton launch is used as an oracle (bare triton dispatches on the current
device by design -- the contract under test is xtuner's op surface only).
"""

import pytest
import torch

pytest.importorskip("torch_npu")

import xtuner.v1.ops.act_fn as _act_fn_mod
import xtuner.v1.ops.gated_deltanet.rms_norm_gated_npu as _gated_mod
from xtuner.v1.ops.gated_deltanet.rms_norm_gated_npu import (
    _gated_rms_norm_fallback,
    gated_fused_ok,
    zero_centered_fused_rms_norm_gate,
)
from xtuner.v1.utils.device import get_device


DEVICE = get_device()
_NPU_DIE_COUNT = torch.npu.device_count() if DEVICE == "npu" else 0
requires_npu_dies = pytest.mark.skipif(
    DEVICE != "npu" or _NPU_DIE_COUNT < 3,
    reason="cross-die dispatch needs an NPU machine with at least 3 dies",
)

_EPS = 1e-6
# Die 2 is the first die on the second chip: a launch dispatched on the
# fresh-process current device (die 0) crosses a chip boundary and faults or
# returns garbage. Dies 0/1 share chip 0 and would silently "work" -- they
# cannot reproduce the bug.
_OPERAND_DIE = 2
_DIE = f"npu:{_OPERAND_DIE}"
# 777 % BR(=32) != 0 leaves a masked row tail; 128 is the production width.
_SHAPE = (777, 128)


def _run_cross_die_round(seed: int) -> dict[str, torch.Tensor]:
    """Run the fused op and its fp32 fallback reference on the operand die.

    Args:
        seed (int): PRNG seed for x, gate, zero-centered weight and dy.

    Returns:
        dict[str, torch.Tensor]: keys ``out``/``ref`` (forward outputs) and
        ``gx``/``rgx``, ``gg``/``rgg``, ``gzc``/``rgzc`` (input gradients
        w.r.t. x, gate and zero-centered weight; r-prefixed = fallback
        reference).
    """
    torch.manual_seed(seed)
    d = _SHAPE[-1]
    x = torch.randn(*_SHAPE, device=_DIE, dtype=torch.bfloat16).requires_grad_()
    g = torch.randn(*_SHAPE, device=_DIE, dtype=torch.bfloat16).requires_grad_()
    zc = (torch.randn(d, device=_DIE, dtype=torch.float32) * 0.1).requires_grad_()
    dy = torch.randn(*_SHAPE, device=_DIE, dtype=torch.bfloat16)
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
    }


def _assert_cross_die_parity(case: dict[str, torch.Tensor]) -> None:
    """Assert one fused round matches the fallback reference on the operand die.

    Tolerances mirror the module's own kernel self-test: rtol=atol=2e-2 on the
    forward output and the gate/weight gradients, 1e-1 on the x gradient (dx
    subtracts same-order terms, so cancellation legitimately widens that
    face).

    Args:
        case (dict[str, torch.Tensor]): the ``_run_cross_die_round`` result.
    """
    assert torch.isfinite(case["out"].float()).all(), "fused output is not finite"
    assert torch.allclose(case["out"], case["ref"], rtol=2e-2, atol=2e-2), "forward diverged"
    assert torch.allclose(case["gg"], case["rgg"], rtol=2e-2, atol=2e-2), "gate gradient diverged"
    assert torch.allclose(case["gzc"], case["rgzc"], rtol=2e-2, atol=2e-2), "weight gradient diverged"
    assert torch.allclose(case["gx"], case["rgx"], rtol=1e-1, atol=1e-1), "x gradient diverged"
    assert torch.isfinite(case["gx"].float()).all(), "x gradient is not finite"
    assert torch.isfinite(case["gg"].float()).all(), "gate gradient is not finite"
    assert torch.isfinite(case["gzc"]).all(), "weight gradient is not finite"


def _spy_fused_apply(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count ``_GatedRmsNormFn.apply`` calls while the patch is active.

    Warms the one-shot self-test before installing the spy so the probe's own
    ``.apply`` call is not counted.

    Args:
        monkeypatch (pytest.MonkeyPatch): active monkeypatch fixture.

    Returns:
        list[int]: single-element mutable call counter.
    """
    calls = [0]
    _gated_mod.gated_fused_ok()
    orig = _gated_mod._GatedRmsNormFn.apply

    def _spy(*args: object, **kwargs: object) -> torch.Tensor:
        calls[0] += 1
        return orig(*args, **kwargs)  # type: ignore[arg-type,return-value]

    monkeypatch.setattr(_gated_mod._GatedRmsNormFn, "apply", _spy)
    return calls


@requires_npu_dies
class TestGatedRmsNormCrossDieDispatch:
    def test_compile_and_replay_calls_match_reference_on_noncurrent_die(self, monkeypatch):
        cur = torch.npu.current_device()
        # Failure-regime preconditions: the operands must live on a die that
        # is neither the current die nor on the current die's chip, and the
        # process must never have pinned its device.
        assert cur != _OPERAND_DIE, "operand die must differ from the current die"
        assert cur // 2 != _OPERAND_DIE // 2, "operand die must sit on another chip"
        # The env knob must allow the fused branch regardless of ambient env.
        monkeypatch.setattr(_gated_mod, "_FUSED_GATED_NORM", True)
        # Pin the warm-up probe to the current die; the cross-die probe has
        # its own test below.
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        calls = _spy_fused_apply(monkeypatch)
        cache = _act_fn_mod._DIRECT_LAUNCH_CACHE
        n_before = len(cache)
        # First call: kernel-compile path (no cached runner for this
        # specialization yet).
        _assert_cross_die_parity(_run_cross_die_round(44))
        n_compiled = len(cache)
        assert n_compiled == n_before + 2, "first call must compile the fwd+bwd kernel pair"
        # Second call with fresh tensors: compiled-kernel replay from the
        # process-level direct-launch cache.
        _assert_cross_die_parity(_run_cross_die_round(45))
        assert len(cache) == n_compiled, "second call must replay the cached kernels, not recompile"
        assert calls[0] == 2, "both calls must route through the fused kernel, not the fallback"
        assert _gated_mod._zero_gate_engaged is True, "fused gate never engaged"
        assert torch.npu.current_device() == cur, "op changed the caller's current device"


@requires_npu_dies
class TestGatedFusedSelfTestCrossDie:
    def test_gated_fused_ok_true_with_local_rank_on_noncurrent_die(self, monkeypatch):
        cur = torch.npu.current_device()
        assert cur != _OPERAND_DIE, "probe die must differ from the current die"
        assert cur // 2 != _OPERAND_DIE // 2, "probe die must sit on another chip"
        # The self-test builds its probe tensors on npu:LOCAL_RANK; point it
        # at the cross-chip die.
        monkeypatch.setenv("LOCAL_RANK", str(_OPERAND_DIE))
        # Reset the cached verdict: a True pinned by an earlier probe on the
        # current die must not mask a die-2 failure. monkeypatch restores the
        # original values afterwards.
        monkeypatch.setattr(_gated_mod, "_selftest_done", False)
        monkeypatch.setattr(_gated_mod, "_selftest_ok", False)
        assert gated_fused_ok() is True
        assert torch.npu.current_device() == cur, "self-test changed the caller's current device"
