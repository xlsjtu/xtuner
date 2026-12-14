"""GDN and MUDD slow-step kernel regressions. CUDA cases are marked gpu."""

import importlib.util
import os
import sys
import types
import unittest
from contextlib import contextmanager
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

import pytest


def repository_source(relative):
    """Resolve the same top-level package selected by normal Python imports."""
    package = PathFinder.find_spec("xtuner", sys.path)
    if package is None or not package.submodule_search_locations:
        raise RuntimeError("Run from the repository root, install XTuner, or set PYTHONPATH to the repository")
    for root in package.submodule_search_locations:
        candidate = Path(root) / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Current imported XTuner has no {relative}")


def load_l2_wrapper(*, enabled="0", forward_kernel=None, backward_kernel=None):
    """Load the real wrapper with dependency spies, without executing a kernel."""
    torch = types.ModuleType("torch")
    torch.Tensor, torch.dtype, torch.float32 = object, object, "float32"
    triton = types.ModuleType("triton")
    upstream = types.ModuleType("fla.modules.l2norm")
    upstream.l2norm_fwd, upstream.l2norm_bwd = mock.Mock(), mock.Mock()
    upstream.l2norm_fwd_kernel = forward_kernel if forward_kernel is not None else object()
    upstream.l2norm_bwd_kernel = backward_kernel if backward_kernel is not None else object()
    modules = {
        "torch": torch,
        "triton": triton,
        "fla": types.ModuleType("fla"),
        "fla.modules": types.ModuleType("fla.modules"),
        "fla.modules.l2norm": upstream,
    }
    path = repository_source("v1/ops/gated_deltanet/l2norm.py")
    spec = importlib.util.spec_from_file_location("_portable_l2_contract", path)
    module = importlib.util.module_from_spec(spec)
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.dict(os.environ, {"XTUNER_GDN_L2NORM_STABLE_BUCKET": enabled}),
    ):
        spec.loader.exec_module(module)
    return module, upstream


class TestStableL2NormContracts(unittest.TestCase):
    def setUp(self):
        self.wrapper, self.upstream = load_l2_wrapper()

    def test_real_deployed_padding_pairs_share_key(self):
        # These pairs come from observed Q/K flattening and short-document
        # padding. They are cases, not a duplicate of the implementation formula.
        for normal, padded in (
            (16384, 16416),
            (32768, 32800),
            (65536, 65568),
            (65536, 65664),
            (131072, 131104),
            (131072, 131200),
            (262144, 262176),
            (262144, 262272),
            (524288, 524416),
            (1048576, 1048704),
        ):
            with self.subTest(normal=normal, padded=padded):
                self.assertEqual(self.wrapper._stable_nb(normal), self.wrapper._stable_nb(padded))

    def test_tuning_identity_is_disjoint_from_upstream_positive_keys(self):
        for rows in (1, 31, 65535, 65536, 65537, 131071, 131072, 131073, 2097280):
            self.assertIsInstance(self.wrapper._stable_nb(rows), int)
            self.assertLess(self.wrapper._stable_nb(rows), 0)
        self.assertNotEqual(self.wrapper._stable_nb(131071), self.wrapper._stable_nb(131072))

    def test_disabled_path_preserves_objects_epsilon_and_output_dtype(self):
        x, rstd, grad, dtype = object(), object(), object(), object()
        for value in ("0", "false", "OFF", " no "):
            with mock.patch.dict(os.environ, {"XTUNER_GDN_L2NORM_STABLE_BUCKET": value}):
                self.assertIs(self.wrapper.l2norm_fwd(x, 0.125, dtype), self.upstream.l2norm_fwd.return_value)
                self.upstream.l2norm_fwd.assert_called_with(x, 0.125, dtype)
                self.assertIs(self.wrapper.l2norm_bwd(x, rstd, grad, 0.25), self.upstream.l2norm_bwd.return_value)
                self.upstream.l2norm_bwd.assert_called_with(x, rstd, grad, 0.25)

    def test_empty_and_large_feature_delegate_without_launching_wrapper(self):
        for shape, numel in (((0, 128), 0), ((2, 768), 1536)):
            x = types.SimpleNamespace(shape=shape, numel=lambda: numel)
            rstd = object()
            with mock.patch.dict(os.environ, {"XTUNER_GDN_L2NORM_STABLE_BUCKET": "1"}):
                self.assertIs(self.wrapper.l2norm_fwd(x), self.upstream.l2norm_fwd.return_value)
                self.assertIs(self.wrapper.l2norm_bwd(x, rstd, x), self.upstream.l2norm_bwd.return_value)

    def test_default_and_explicit_enable_switch(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(self.wrapper._enabled())
        with mock.patch.dict(os.environ, {"XTUNER_GDN_L2NORM_STABLE_BUCKET": "1"}):
            self.assertTrue(self.wrapper._enabled())


@contextmanager
def environment(monkeypatch: pytest.MonkeyPatch, **values: str) -> Iterator[None]:
    with monkeypatch.context() as context:
        for name, value in values.items():
            context.setenv(name, value)
        yield


@pytest.fixture
def kernels() -> tuple[Any, Any, Any, Any]:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from fla.modules import l2norm as upstream

    from xtuner.v1.ops.gated_deltanet import l2norm as stable
    from xtuner.v1.ops.mudd import source_scale

    torch.manual_seed(20261106)
    return torch, upstream, stable, source_scale


@pytest.mark.gpu
class TestSlowStepCUDA:
    @pytest.mark.parametrize("normal,padded", [(262144, 262272), (524288, 524416)])
    def test_padding_reuses_forward_backward_keys(
        self, kernels: tuple[Any, Any, Any, Any], monkeypatch: pytest.MonkeyPatch, normal: int, padded: int
    ) -> None:
        torch, upstream, stable, _ = kernels
        monkeypatch.setenv("XTUNER_GDN_L2NORM_STABLE_BUCKET", "1")
        previous = None
        for rows in (normal, padded):
            x = torch.randn((rows, 128), device="cuda", dtype=torch.bfloat16)
            dy = torch.randn_like(x)
            y, rstd = stable.l2norm_fwd(x)
            stable.l2norm_bwd(y, rstd, dy)
            torch.cuda.synchronize()
            caches = (upstream.l2norm_fwd_kernel, upstream.l2norm_bwd_kernel)
            current = tuple(
                (set(kernel.cache), set(kernel.fn.device_caches[torch.cuda.current_device()][0])) for kernel in caches
            )
            if previous is not None:
                assert current == previous, "padding created another autotune key or JIT specialization"
            previous = current

    @pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
    @pytest.mark.parametrize("rows,width", [(33, 17), (65536, 128), (65568, 128), (33, 768)])
    def test_l2norm_outputs_and_gradients_match_upstream(
        self,
        kernels: tuple[Any, Any, Any, Any],
        monkeypatch: pytest.MonkeyPatch,
        dtype_name: str,
        rows: int,
        width: int,
    ) -> None:
        torch, upstream, stable, _ = kernels
        dtype = getattr(torch, dtype_name)
        x = torch.randn((rows, width), device="cuda", dtype=dtype)
        x[0] = 0
        x[-1] = 0.25
        dy = torch.randn_like(x)
        monkeypatch.setenv("XTUNER_GDN_L2NORM_STABLE_BUCKET", "1")
        y, rstd = stable.l2norm_fwd(x)
        dx = stable.l2norm_bwd(y, rstd, dy)
        expected_y, expected_rstd = upstream.l2norm_fwd(x)
        expected_dx = upstream.l2norm_bwd(expected_y, expected_rstd, dy)
        rtol, atol = {torch.float32: (4e-6, 4e-7), torch.float16: (2e-3, 3e-5), torch.bfloat16: (2e-2, 2e-4)}[dtype]
        torch.testing.assert_close(y, expected_y, rtol=rtol, atol=atol)
        torch.testing.assert_close(rstd, expected_rstd, rtol=4e-6, atol=4e-7)
        torch.testing.assert_close(dx, expected_dx, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
    @pytest.mark.parametrize("rows,width", [(31, 128), (32, 128), (33, 129), (8192, 3072), (8196, 3072)])
    def test_source_scale_matches_legacy_kernel(
        self,
        kernels: tuple[Any, Any, Any, Any],
        monkeypatch: pytest.MonkeyPatch,
        dtype_name: str,
        rows: int,
        width: int,
    ) -> None:
        torch, _, _, source_scale = kernels
        dtype = getattr(torch, dtype_name)
        x = torch.randn((rows, width * 2), device="cuda", dtype=dtype)[:, ::2].detach().requires_grad_(True)
        scale = torch.randn((width,), device="cuda", dtype=dtype, requires_grad=True)
        grad = torch.randn_like(x)
        monkeypatch.setenv("NCP_Q35V2_TRITON_SOURCE_SCALE", "1")
        with environment(monkeypatch, XTUNER_MUDD_SOURCE_SCALE_DYNAMIC_ROWS="0"):
            expected_y = source_scale.scale_source(x, scale)
            expected_dx, expected_dw = torch.autograd.grad(expected_y, (x, scale), grad)
        with environment(monkeypatch, XTUNER_MUDD_SOURCE_SCALE_DYNAMIC_ROWS="1"):
            y = source_scale.scale_source(x, scale)
            dx, dw = torch.autograd.grad(y, (x, scale), grad)
        assert torch.equal(y, expected_y)
        assert torch.equal(dx, expected_dx)
        assert torch.equal(dw, expected_dw)
