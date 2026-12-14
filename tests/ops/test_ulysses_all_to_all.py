"""Ulysses collectives, local layout and large-shape compiled backward regressions.

Run large CUDA cases on an allocated worker with XTUNER_RUN_LARGE_COMM_CUDA=1
and pytest tests/ops/test_ulysses_all_to_all.py::TestUlyssesReassembly -m gpu.
"""

import itertools
import math
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.ops.comm.all_to_all import _reassemble_ulysses_output, ulysses_all_to_all


def _check_all_to_all(rank: int, rendezvous: str, device: str, compiled: bool) -> None:
    if device == "cuda":
        torch.cuda.set_device(rank)
    target = torch.device(device, rank) if device == "cuda" else torch.device("cpu")
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        mesh = init_device_mesh(device, (2,))
        for scatter, gather in ((0, 1), (1, 2), (2, 1)):
            x = torch.arange(4 * 6 * 16, device=target, dtype=torch.float32).reshape(4, 6, 16) + rank * 1000
            x = x[..., ::2].detach().requires_grad_()
            assert not x.is_contiguous()

            def exchange(value: torch.Tensor) -> torch.Tensor:
                return ulysses_all_to_all(value, scatter, gather, mesh)

            function = (
                torch.compile(exchange, fullgraph=True, backend="inductor" if device == "cuda" else "aot_eager")
                if compiled
                else exchange
            )
            output = function(x)
            peers = [torch.empty_like(x) for _ in range(2)]
            dist.all_gather(peers, x.detach().contiguous())
            expected = torch.cat([peer.chunk(2, dim=scatter)[rank] for peer in peers], dim=gather)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

            upstream = torch.arange(output.numel(), device=target, dtype=x.dtype).reshape(output.shape) + rank * 100
            (gradient,) = torch.autograd.grad(output, x, upstream)
            peer_gradients = [torch.empty_like(upstream) for _ in range(2)]
            dist.all_gather(peer_gradients, upstream)
            expected_gradient = torch.cat([grad.chunk(2, dim=gather)[rank] for grad in peer_gradients], dim=scatter)
            torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class TestUlyssesAllToAll:
    @pytest.mark.parametrize("compiled", [False, True])
    def test_cpu_noncontiguous_forward_backward(self, tmp_path: Path, compiled: bool) -> None:
        mp.spawn(_check_all_to_all, args=((tmp_path / "rendezvous").as_uri(), "cpu", compiled), nprocs=2, join=True)

    @pytest.mark.gpu
    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
    @pytest.mark.parametrize("compiled", [False, True])
    def test_cuda_noncontiguous_forward_backward(self, tmp_path: Path, compiled: bool) -> None:
        mp.spawn(_check_all_to_all, args=((tmp_path / "rendezvous").as_uri(), "cuda", compiled), nprocs=2, join=True)


def _legacy_reassembly(
    value: torch.Tensor, scatter: int, gather: int, world: int
) -> torch.Tensor:
    return torch.cat(torch.tensor_split(value, world, scatter), dim=gather).contiguous()


def _mla_head_trim(value: torch.Tensor) -> torch.Tensor:
    # Actual MLA: source-rank axis32, then trim padded heads32 to real heads24.
    output = _reassemble_ulysses_output(value, 1, 2, 32)
    return output[:, :, :24, :].reshape(1, value.shape[1] // 32, 6144)


class TestUlyssesReassembly:
    @pytest.mark.parametrize("shape", [(4, 6), (2, 4, 6), (2, 4, 6, 4)])
    @pytest.mark.parametrize("world", [1, 2])
    @pytest.mark.parametrize("noncontiguous", [False, True])
    def test_cpu_layout_gradient_and_storage(
        self, shape: tuple[int, ...], world: int, noncontiguous: bool
    ) -> None:
        value = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)
        if noncontiguous:
            value = value.transpose(0, -1)
            assert not value.is_contiguous()
        value = value.detach().requires_grad_(True)
        for scatter, gather in itertools.product(range(value.ndim), repeat=2):
            expected = _legacy_reassembly(value, scatter, gather, world)
            actual = _reassemble_ulysses_output(value, scatter, gather, world)
            upstream = torch.arange(expected.numel(), dtype=value.dtype).reshape(expected.shape).contiguous()
            expected_grad, = torch.autograd.grad(expected, value, upstream)
            actual_grad, = torch.autograd.grad(actual, value, upstream)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
            negative = _reassemble_ulysses_output(value, scatter-value.ndim, gather-value.ndim, world)
            torch.testing.assert_close(negative, expected, rtol=0, atol=0)
            assert actual.is_contiguous()
            assert actual.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
            saved = value.detach().clone()
            with torch.no_grad():
                actual.add_(17)
            torch.testing.assert_close(value.detach(), saved, rtol=0, atol=0)

    @pytest.mark.gpu
    @pytest.mark.parametrize("length", [262144, 524288, 524416])
    def test_cuda_compiled_large_head_trim(self, length: int) -> None:
        if os.environ.get("XTUNER_RUN_LARGE_COMM_CUDA") != "1":
            pytest.skip("large CUDA not requested: GPU correctness remains unvalidated")
        if not torch.cuda.is_available():
            pytest.fail("large CUDA explicitly requested but no CUDA device is available")
        # Keep the actual recipe T specialized, matching the captured constant-offset
        # subgraph. This does not manually construct or force an index expression.
        value = torch.randn(1, length, 1, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        torch._dynamo.mark_static(value, 1)
        torch._dynamo.mark_static(value, 3)
        expected = _legacy_reassembly(value, 1, 2, 32)[:, :, :24, :].reshape(1, length // 32, 6144)
        # A sum loss produces zero-stride ones and can hide the original bad load.
        upstream = torch.randn(expected.shape, dtype=value.dtype, device=value.device).contiguous()
        expected_grad, = torch.autograd.grad(expected, value, upstream)
        with torch._dynamo.config.patch(suppress_errors=False):
            function = torch.compile(_mla_head_trim, backend="inductor", fullgraph=True, dynamic=True)
            actual = function(value)
            actual_grad, = torch.autograd.grad(actual, value, upstream)
            torch.cuda.synchronize()
        assert torch.isfinite(actual).all()
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
