"""Compiler-crash guard and production-shape MUDD gradient regressions."""

import copy
from types import SimpleNamespace

import pytest
import torch
import triton
from torch._inductor.runtime import triton_heuristics

from xtuner.v1.patch import inductor_qwen35_reduction as guard


@pytest.fixture
def tuner(monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, triton.Config, triton.Config]:
    signature = {f"in_ptr{i}": "*fp32" if i == 5 else "*bf16" for i in range(9)}
    signature.update({f"out_ptr{i}": "*bf16" for i in range(10)})
    bad = triton.Config({"XBLOCK": 2, "R0_BLOCK": 64}, num_warps=2)
    good = triton.Config({"XBLOCK": 1, "R0_BLOCK": 2048}, num_warps=16)
    obj = SimpleNamespace(
        configs=[good, bad],
        size_hints={"x": 256, "r0_": 4096},
        triton_meta={"signature": signature},
        device_props=SimpleNamespace(type="cuda", cc=90),
        inductor_meta={"kernel_name": "triton_red_fused__to_copy_add_mul_rms_norm_native_backward_select_slice_sum_1"},
        save_cache_hook=object(),
        _precompile_config=lambda c: c,
    )
    monkeypatch.setattr(guard, "_supported_versions", lambda: True)
    monkeypatch.setattr(triton_heuristics, "reduction", lambda *a, **kw: lambda fn: obj)
    return obj, good, bad


class TestInductorQwen35Reduction:
    @pytest.mark.parametrize("prefix", ["red", "unk"])
    def test_excludes_only_crashing_candidate(
        self, tuner: tuple[SimpleNamespace, triton.Config, triton.Config], prefix: str
    ) -> None:
        obj, good, bad = tuner
        obj.inductor_meta["kernel_name"] = obj.inductor_meta["kernel_name"].replace("_red_", f"_{prefix}_")
        assert guard.reduction()(lambda: None) is obj
        assert obj.configs == [good]
        # Dynamic tuning must not reintroduce the crashing candidate.
        assert guard._safe_config(obj, bad) is good

    def test_stale_single_candidate_cache(
        self, tuner: tuple[SimpleNamespace, triton.Config, triton.Config], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        obj, good, bad = tuner
        obj.configs = [bad]
        monkeypatch.setattr(triton_heuristics, "_reduction_configs", lambda **kw: [bad, good])
        guard.reduction()(lambda: None)
        assert obj.configs == [good]
        assert obj.save_cache_hook is None

    @pytest.mark.parametrize("different", ["version", "device", "shape", "kernel", "dtype"])
    def test_unrelated_kernels_are_unchanged(
        self,
        tuner: tuple[SimpleNamespace, triton.Config, triton.Config],
        monkeypatch: pytest.MonkeyPatch,
        different: str,
    ) -> None:
        obj, good, bad = tuner
        if different == "version":
            monkeypatch.setattr(guard, "_supported_versions", lambda: False)
        elif different == "device":
            obj.device_props.cc = 80
        elif different == "shape":
            obj.size_hints["x"] = 2048
        elif different == "kernel":
            obj.inductor_meta["kernel_name"] = "triton_red_fused_sum_1"
        else:
            obj.triton_meta["signature"]["in_ptr0"] = "*fp32"
        guard.reduction()(lambda: None)
        assert obj.configs == [good, bad]
        assert guard._safe_config(obj, bad) is bad

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_sp8_self_mudd_safe_tilings_forward_backward(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from xtuner.v1.model.dense.conceptlm_qwen35_9b import SelfMUDDRoute

        monkeypatch.setenv("NCP_Q35V2_NATIVE_RMS_BACKWARD", "1")
        monkeypatch.setenv("NCP_Q35V2_MUDD_RMS", "1")
        torch.manual_seed(17)
        # 8K/SP8 concept stream: 256 local concepts, hidden width 4096.
        eager = SelfMUDDRoute(4096, 1, 4, 2, 1e-6).cuda().bfloat16()
        compiled_model = copy.deepcopy(eager)
        x = torch.randn(1, 256, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        h = torch.randn_like(x, requires_grad=True)
        xc, hc = (v.detach().clone().requires_grad_() for v in (x, h))
        # Compare two compilations of the same graph: a known-valid fixed tiling
        # and the filtered autotuner. This isolates the workaround from the existing
        # eager-vs-Inductor BF16 gradient-reduction differences at width 4096.
        import torch._inductor.config as inductor_config

        with inductor_config.patch(force_disable_caches=True):
            with monkeypatch.context() as reference_patch:
                original = guard._safe_config
                reference_patch.setattr(
                    guard,
                    "_safe_config",
                    lambda tuner, config: getattr(tuner, "_qwen35_safe_config", original(tuner, config)),
                )
                reference = torch.compile(eager, fullgraph=True, dynamic=True)
                expected = reference(x, (h,))
                gradients = tuple(torch.randn_like(v) for v in expected)
                torch.autograd.backward(expected, gradients)
            torch.compiler.reset()
            compiled = torch.compile(compiled_model, fullgraph=True, dynamic=True)
            actual = compiled(xc, (hc,))
            torch.autograd.backward(actual, gradients)
        # Same BF16 tolerance used by the route/stack parity tests.
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, atol=0.03, rtol=0.05)
        for a, b in zip((xc, hc, *compiled_model.parameters()), (x, h, *eager.parameters()), strict=True):
            torch.testing.assert_close(a.grad, b.grad, atol=0.03, rtol=0.05)
