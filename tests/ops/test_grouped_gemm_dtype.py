# Copyright (c) OpenMMLab. All rights reserved.
"""TMA grouped GEMM validates storage types before interpreting pointers."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize("variant", ["m_grouped_gemm_TMA", "m_grouped_gemm_TMA_triton3_4"])
def test_unsupported_dtype_fails_before_cuda_work(variant):
    pytest.importorskip("triton")
    # Both variants register the same operator name. Isolate their registrations,
    # and hide CUDA to prove rejection happens before device work or a kernel launch.
    script = r"""
import importlib
import torch
import sys
module = importlib.import_module("xtuner.v1.ops.moe.cuda.triton_kernels." + sys.argv[1])
for invalid in (torch.float32, torch.float64, torch.int32):
    for side in ("A", "B"):
        for transpose in (False, True):
            a = torch.zeros(4, 16, dtype=invalid if side == "A" else torch.bfloat16)
            b = torch.zeros(2, 16, 16, dtype=invalid if side == "B" else torch.bfloat16)
            try:
                module.m_grouped_gemm(a, b, torch.tensor([2, 2]), transpose)
            except TypeError as error:
                assert "supports only bfloat16/float16 inputs" in str(error), str(error)
                assert str(invalid) in str(error), str(error)
            else:
                raise AssertionError((invalid, side, transpose))
"""
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, "-c", script, variant],
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TMA grouped GEMM requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_supported_storage_matches_independent_outputs_and_gradients(dtype):
    from xtuner.v1.ops.moe.cuda.group_gemm import triton_group_gemm

    torch.manual_seed(73)
    x = (torch.randn(32, 64, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    weights = (torch.randn(3, 64, 64, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    other_x = x.detach().clone().requires_grad_()
    other_weights = weights.detach().clone().requires_grad_()
    counts = torch.tensor([7, 0, 25], device="cuda", dtype=torch.int64)
    actual = triton_group_gemm(x, weights, counts)
    expected = torch.cat([F.linear(part, weight) for part, weight in zip(other_x.split([7, 0, 25]), other_weights)])
    tolerance = dict(rtol=0.04, atol=0.003) if dtype == torch.bfloat16 else dict(rtol=0.005, atol=0.0003)
    torch.testing.assert_close(actual, expected, **tolerance)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, other_x.grad, **tolerance)
    torch.testing.assert_close(weights.grad, other_weights.grad, **tolerance)
