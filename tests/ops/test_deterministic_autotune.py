"""CPU checks for kernel pinning before the model/FLA import chain runs."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


@pytest.mark.parametrize("factory", ["decorator", "subclass"])
@pytest.mark.parametrize("kda_warps", ["", "4"])
def test_determinism_pins_direct_autotuner_subclasses(factory: str, kda_warps: str) -> None:
    # A fresh interpreter verifies initialization order without inheriting the
    # test parent's already-patched Triton/FLA modules. No CUDA launch is needed.
    patch_path = Path(__file__).resolve().parents[2] / "xtuner/v1/__init__.py"
    script = textwrap.dedent(
        """
        import importlib.util
        import os
        import sys
        from types import ModuleType, SimpleNamespace

        import triton
        import triton.runtime.autotuner as autotuner
        from triton.runtime.autotuner import Autotuner

        # Triton 3.2's decorator drops do_bench. Stub only the benchmark
        # provider so constructing a tuner remains a CPU-only operation.
        autotuner.driver = SimpleNamespace(
            active=SimpleNamespace(get_benchmarker=lambda: lambda *a, **k: 0)
        )
        configs = [triton.Config({}, num_warps=value) for value in (1, 2, 4)]

        def kernel(H):
            pass

        kernel.arg_names = ["H"]
        os.environ.pop("XTUNER_KDA_WY_NUM_WARPS", None)
        os.environ.pop("XTUNER_TRITON_CONFIG_POLICY", None)
        expected_warps = 1
        if sys.argv[3]:
            kernel.__module__ = "fla.ops.kda.chunk_bwd"
            kernel.__name__ = "chunk_kda_bwd_kernel_wy_dqkg_fused"
            os.environ["XTUNER_KDA_WY_NUM_WARPS"] = sys.argv[3]
            expected_warps = int(sys.argv[3])

        class CachedAutotuner(Autotuner):
            # FLA 0.5 invokes this path instead of triton.autotune.
            pass

        def construct():
            if sys.argv[2] == "decorator":
                return triton.autotune(configs, key=["H"], do_bench=lambda *a, **k: 0)(kernel)
            return CachedAutotuner(kernel, kernel.arg_names, configs, ["H"], None, None,
                                   do_bench=lambda *a, **k: 0)

        assert len(construct().configs) == 3
        os.environ["FLA_CACHE_MODE"] = "full"
        os.environ["XTUNER_DETERMINISTIC"] = "true"
        # Exercise the actual package initializer while isolating unrelated
        # CUDA/distributed patches from this CPU regression.
        sys.modules["xtuner"] = ModuleType("xtuner")
        sys.modules["xtuner.v1.patch"] = ModuleType("xtuner.v1.patch")
        spec = importlib.util.spec_from_file_location("xtuner.v1", sys.argv[1])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        patch = module._patch_triton_autotune_for_determinism
        assert os.environ["FLA_CACHE_MODE"] == "disabled"
        tuner = construct()
        assert len(tuner.configs) == 1
        assert tuner.configs[0].num_warps == expected_warps
        assert len(configs) == 3

        # FLA 0.4 lists a larger H200-incompatible DHU pipeline first; the
        # same smaller candidate is listed first by FLA 0.5.
        def chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64(H):
            pass
        target = chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64
        target.__module__ = "fla.ops.common.chunk_delta_h"
        target.arg_names = ["H"]
        candidates = [
            triton.Config({"BV": 64}, num_warps=2, num_stages=4),
            triton.Config({"BV": 32}, num_warps=2, num_stages=2),
        ]
        if sys.argv[2] == "decorator":
            stable = triton.autotune(candidates, key=["H"], do_bench=lambda *a, **k: 0)(target)
        else:
            stable = CachedAutotuner(target, target.arg_names, candidates, ["H"], None, None,
                                     do_bench=lambda *a, **k: 0)
        assert len(stable.configs) == 1
        assert stable.configs[0].kwargs["BV"] == 32
        assert stable.configs[0].num_stages == 2
        assert len(candidates) == 2

        initializer, decorator = Autotuner.__init__, triton.autotune
        patch()
        assert Autotuner.__init__ is initializer
        assert triton.autotune is decorator
        assert len(construct().configs) == 1
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(patch_path), factory, kda_warps], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_deterministic_can_skip_diagnostic_nan_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from xtuner.v1.utils.misc import set_deterministic

    monkeypatch.setenv("XTUNER_DETERMINISTIC_FILL_UNINITIALIZED_MEMORY", "0")
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", True)
    set_deterministic()
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.utils.deterministic.fill_uninitialized_memory
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        torch.empty(16, device="cpu")
    assert not any(event.name == "aten::fill_" for event in profile.events())


def _run_triton_policy(policy: str, deterministic: str = "false") -> subprocess.CompletedProcess:
    patch_path = Path(__file__).resolve().parents[2] / "xtuner/v1/__init__.py"
    script = textwrap.dedent(
        """
        import importlib.util
        import os
        import sys
        from types import ModuleType, SimpleNamespace

        import torch
        import triton
        import triton.runtime.autotuner as autotuner
        from triton.runtime.autotuner import Autotuner

        autotuner.driver = SimpleNamespace(
            active=SimpleNamespace(get_benchmarker=lambda: lambda *a, **k: 0)
        )
        configs = [triton.Config({}, num_warps=value) for value in (1, 2, 4)]

        def kernel(H):
            pass

        kernel.arg_names = ["H"]
        torch.use_deterministic_algorithms(False)
        os.environ["XTUNER_DETERMINISTIC"] = sys.argv[2]
        os.environ.pop("XTUNER_FLA_CONV_BWD_BD", None)
        os.environ.pop("XTUNER_KDA_WY_NUM_WARPS", None)
        os.environ["XTUNER_TRITON_CONFIG_POLICY"] = sys.argv[3]
        sys.modules["xtuner"] = ModuleType("xtuner")
        sys.modules["xtuner.v1.patch"] = ModuleType("xtuner.v1.patch")
        spec = importlib.util.spec_from_file_location("xtuner.v1", sys.argv[1])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        class CachedAutotuner(Autotuner):
            pass

        tuner = CachedAutotuner(kernel, kernel.arg_names, configs, ["H"], None, None,
                                do_bench=lambda *a, **k: 0)
        assert not torch.are_deterministic_algorithms_enabled()
        print(len(tuner.configs))
        """
    )
    return subprocess.run(
        [sys.executable, "-c", script, str(patch_path), deterministic, policy],
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("policy,expected_configs", [("pinned", 1), ("auto", 3)])
def test_triton_policy_is_independent_of_deterministic_algorithms(policy: str, expected_configs: int) -> None:
    result = _run_triton_policy(policy)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith(str(expected_configs))


def test_deterministic_rejects_auto_triton_policy() -> None:
    result = _run_triton_policy("auto", deterministic="true")
    assert result.returncode != 0
    assert "XTUNER_TRITON_CONFIG_POLICY must be 'pinned'" in result.stderr


@pytest.mark.parametrize("policy", ["pinned", "auto"])
def test_inductor_policy_is_independent_of_deterministic_algorithms(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    import torch
    from torch._inductor import config as inductor_config
    from torch._inductor.runtime import triton_heuristics

    from xtuner.v1.utils import misc

    def reduction_configs(*args, **kwargs):
        return ["first", "second"]

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setattr(misc, "XTUNER_DETERMINISTIC", False)
    monkeypatch.setattr(inductor_config, "dynamic_scale_rblock", True)
    monkeypatch.setattr(triton_heuristics, "_reduction_configs", reduction_configs)
    monkeypatch.setenv("XTUNER_INDUCTOR_REDUCTION_POLICY", policy)
    try:
        torch.use_deterministic_algorithms(False)
        misc.configure_inductor_reduction_policy()
        assert not torch.are_deterministic_algorithms_enabled()
        if policy == "pinned":
            assert not inductor_config.dynamic_scale_rblock
            assert triton_heuristics._reduction_configs() == ["first"]
        else:
            assert inductor_config.dynamic_scale_rblock
            assert triton_heuristics._reduction_configs is reduction_configs
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_deterministic_rejects_auto_inductor_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from xtuner.v1.utils import misc

    monkeypatch.setattr(misc, "XTUNER_DETERMINISTIC", True)
    monkeypatch.setenv("XTUNER_INDUCTOR_REDUCTION_POLICY", "auto")
    with pytest.raises(ValueError, match="XTUNER_INDUCTOR_REDUCTION_POLICY must be 'pinned'"):
        misc.configure_inductor_reduction_policy()
