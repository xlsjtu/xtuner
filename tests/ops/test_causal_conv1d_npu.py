"""Parity tests for the wheel-hosted AscendC causal conv1d NPU path.

Covers the causal depthwise convolution face of the per-operator fp32 audit:
the fla_npu AscendC kernels reached through the production entry
(``get_causal_conv1d_fn`` with XTUNER_NPU_GDN_CONV=1), which the Qwen3.5 linear
attention layers run ahead of the gated-deltanet kernel on the packed varlen
tokens. The wheel is not modifiable in-tree, so this suite characterizes
precision against the per-document torch fp32 ideal and pins the varlen
semantics (document reset, tap order) and determinism.
"""

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

import xtuner.v1.ops.gated_deltanet.causal_conv1d_npu as cc_npu
from xtuner.v1.ops.gated_deltanet import get_causal_conv1d_fn
from xtuner.v1.ops.gated_deltanet.gen_seq_idx import gen_seq_idx


_conv_fn = None


def _entry() -> Callable:
    # resolve lazily so collecting the module on a CPU-only box never probes
    # the NPU/wheel chain
    global _conv_fn
    if _conv_fn is None:
        _conv_fn = get_causal_conv1d_fn()
    return _conv_fn


try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except ImportError:
    _NPU_AVAILABLE = False


requires_npu = pytest.mark.skipif(not _NPU_AVAILABLE, reason="NPU is required")


def _rel_fro(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return ((af - bf).norm() / bf.norm().clamp(min=1e-30)).item()


def _seq_idx_for(docs: list[int]) -> tuple[torch.Tensor, torch.Tensor, int]:
    total = sum(docs)
    cu = torch.tensor([0] + list(torch.tensor(docs).cumsum(0)), dtype=torch.int64)
    return gen_seq_idx(total, cu), cu, total


def _conv_ref(x: torch.Tensor, w: torch.Tensor, docs: list[int]) -> torch.Tensor:
    """Per-document depthwise causal conv + silu; dtype-agnostic."""
    width = w.shape[-1]
    outs, lo = [], 0
    for length in docs:
        y = F.conv1d(
            x[:, lo : lo + length].transpose(1, 2),
            w.unsqueeze(1),
            None,
            padding=width - 1,
            groups=w.shape[0],
        )[..., :length]
        outs.append(y.transpose(1, 2))
        lo += length
    return F.silu(torch.cat(outs, 1))


# (name, channels, docs, seed). C=8192 is the production face: the job pins
# sp_size=1 (software/mixed_config.py), so the conv runs over the full
# concatenated qkv (conv_dim = 2*key_dim + value_dim). 4096/2048 are the
# per-rank conv widths the layer builds at sp=2/sp=4 (the conv weight is
# chunked per rank before the call) -- same kernel path at lower width.
# [1, 2, 3, 5, 501] exercises documents shorter than the 4-tap kernel.
FACES = [
    ("small", 128, [512], 1),
    ("varlen", 128, [200, 312], 2),
    ("production-qkv", 8192, [3000, 197, 4995], 3),
    ("sp2-rank-split", 4096, [3000, 197, 1099], 4),
    ("sp4-rank-split", 2048, [3000, 197, 1099], 5),
    ("short-docs", 128, [1, 2, 3, 5, 501], 6),
]


def _make_conv_face(
    channels: int, docs: list[int], seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    torch.manual_seed(seed)
    seq_idx, cu, total = _seq_idx_for(docs)
    x = (torch.randn(1, total, channels, device="npu") * 0.5).bfloat16()
    w = (torch.randn(channels, 4, device="npu") * 0.5).bfloat16()
    return x, w, seq_idx, cu, total


@requires_npu
class TestCausalConv1dParityNPU:
    def test_forward_matches_fp32_ideal(self):
        # Probe measured fwd rel_fro 2.564e-3 to 2.604e-3 across all
        # six faces: the bf16 storage grade of an fp32-accumulated conv whose
        # output is rounded once (maxabs <= 1 bf16 ulp of the output scale on
        # every face). Bound: 2x headroom.
        for name, channels, docs, seed in FACES:
            x, w, seq_idx, _, _ = _make_conv_face(channels, docs, seed)
            y = _entry()(x=x, weight=w, bias=None, activation="silu", seq_idx=seq_idx)
            yf = _conv_ref(x.float(), w.float(), docs)
            assert _rel_fro(y, yf) <= 6e-3, f"face {name}"

    def test_forward_matches_bf16_reference_tightly(self):
        # The same probe measured the fused forward BITWISE-equal to the
        # per-document bf16 F.conv1d + bf16 silu decomposition on all six
        # faces: the kernel accumulates the 4 taps in fp32 and rounds once,
        # exactly like torch's depthwise conv. Pin tight (not bitwise) so a
        # future wheel that only reorders fp32 accumulation still passes.
        for name, channels, docs, seed in FACES:
            x, w, seq_idx, _, _ = _make_conv_face(channels, docs, seed)
            y = _entry()(x=x, weight=w, bias=None, activation="silu", seq_idx=seq_idx)
            yb = _conv_ref(x, w, docs)
            assert _rel_fro(y, yb) <= 1e-3, f"face {name}"

    def test_gradients_match_fp32_ideal(self):
        # Probe measured dx 1.744e-3 to 1.823e-3 and dw 1.718e-3 to
        # 1.823e-3 rel_fro vs the fp32 ideal (dw is returned in the weight's
        # bf16 dtype, accumulated in fp32 and rounded once). The wheel's
        # bwd applies silu_backward internally. Bound: ~2.5x headroom. All six
        # faces are gradient-checked: the sp=2/sp=4 per-rank widths (4096/2048)
        # run the same kernel path as the production C=8192 face at lower
        # width, so their dx/dw must clear the same bound.
        for name, channels, docs, seed in FACES:
            x, w, seq_idx, _, total = _make_conv_face(channels, docs, seed)
            do = torch.randn(1, total, channels, device="npu").bfloat16()
            x1 = x.detach().requires_grad_(True)
            w1 = w.detach().requires_grad_(True)
            y = _entry()(x=x1, weight=w1, bias=None, activation="silu", seq_idx=seq_idx)
            dx, dw = torch.autograd.grad(y, (x1, w1), do)

            xf = x.detach().float().requires_grad_(True)
            wf = w.detach().float().requires_grad_(True)
            yf = _conv_ref(xf, wf, docs)
            yf.backward(do.float())
            assert _rel_fro(dx, xf.grad) <= 5e-3, f"face {name} dx"
            assert _rel_fro(dw, wf.grad) <= 5e-3, f"face {name} dw"

    def test_document_start_tap_identity(self):
        # The first row of every document sees only the current token through
        # the LAST tap: y[t0] == silu(x[t0] * w[:, -1]). Comparing the bf16
        # kernel output against the fp32 evaluation of that identity pins both
        # the tap order and the per-document state reset; the residual is one
        # output rounding (probe measured maxabs <= 0.0073 = 1 bf16 ulp at the
        # output scale).
        for name, channels, docs, seed in FACES:
            x, w, seq_idx, _, _ = _make_conv_face(channels, docs, seed)
            y = _entry()(x=x, weight=w, bias=None, activation="silu", seq_idx=seq_idx)
            lo, worst = 0, 0.0
            for length in docs:
                expect = F.silu(x[:, lo].float() * w[:, -1].float())
                worst = max(worst, (y[:, lo].float() - expect).abs().max().item())
                lo += length
            assert worst <= 0.016, f"face {name}"

    def test_empty_document_boundaries_are_a_noop(self):
        # The layer derives the conv's seq_idx from the raw cu BEFORE the GDN
        # entry filters empty documents, so the conv can see a pack whose
        # seq_idx carries a value gap but no extra rows: gen_seq_idx gives the
        # zero-length document no tokens, and the host bounds derive boundaries
        # from seq_idx transitions only, so the empty document contributes no
        # segment. The duplicated-boundary pack must equal the deduplicated
        # pack bitwise.
        torch.manual_seed(7)
        x = (torch.randn(1, 512, 128, device="npu") * 0.5).bfloat16()
        w = (torch.randn(128, 4, device="npu") * 0.5).bfloat16()
        seq_dup = gen_seq_idx(512, torch.tensor([0, 200, 200, 512], dtype=torch.int64))
        seq_flat = gen_seq_idx(512, torch.tensor([0, 200, 512], dtype=torch.int64))
        y_dup = _entry()(x=x, weight=w, bias=None, activation="silu", seq_idx=seq_dup)
        y_flat = _entry()(x=x, weight=w, bias=None, activation="silu", seq_idx=seq_flat)
        assert torch.equal(y_dup, y_flat)

    def test_forward_deterministic(self):
        # Two forwards on identical inputs are bitwise-equal (probe: True on
        # all faces); the AscendC kernel picks no runtime variants.
        for name, channels, docs, seed in FACES:
            x, w, seq_idx, _, _ = _make_conv_face(channels, docs, seed)
            y1 = _entry()(x=x, weight=w, bias=None, activation="silu", seq_idx=seq_idx)
            y2 = _entry()(x=x, weight=w, bias=None, activation="silu", seq_idx=seq_idx)
            assert torch.equal(y1, y2), f"face {name}"

    def test_fused_varlen_arm_engaged(self):
        # The varlen fused arm (one AscendC call for the whole pack) must
        # engage on the 26.10 wheel: the auto-detected "stable" backend drives
        # the same embedded-OPP kernels as legacy but fixes the multi-document
        # dw corruption observed on the 26.6 wheel (which per-document splits
        # as a shock absorber there). The parity tests above are the value
        # checks; this pins that the tested arm is the production one.
        x, w, seq_idx, _, _ = _make_conv_face(128, [512], 1)
        _entry()(x=x, weight=w, bias=None, activation="silu", seq_idx=seq_idx)
        assert cc_npu._CONV_BACKEND["name"] == "stable"
        assert cc_npu._fused_state["ok"]
