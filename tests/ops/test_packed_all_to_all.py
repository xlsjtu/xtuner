"""Exact Ulysses permutations and gradients, including noncontiguous Q/K/V."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.ops.comm.all_to_all import ulysses_all_to_all
from xtuner.v1.ops.comm.packed_all_to_all import ulysses_packed_heads_to_sequence


def _check_exchange(rank: int, rendezvous: str, device: str, world_size: int, compiled: bool) -> None:
    if device == "cuda":
        torch.cuda.set_device(rank)
    target = torch.device(device, rank) if device == "cuda" else torch.device("cpu")
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=600),
    )
    try:
        mesh = init_device_mesh(device, (world_size,))
        for batch, dtype in ((1, torch.bfloat16), (2, torch.float32)):
            torch.manual_seed(412 + rank)
            inputs = tuple(
                torch.randn(batch, 7, world_size * heads, width * 2, device=target, dtype=dtype)[..., ::2]
                .detach()
                .requires_grad_()
                for heads, width in ((2, 8), (2, 8), (4, 12))
            )

            def packed(*values: torch.Tensor) -> torch.Tensor:
                return ulysses_packed_heads_to_sequence(values, mesh)

            function = (
                torch.compile(packed, fullgraph=True, backend="inductor" if device == "cuda" else "aot_eager")
                if compiled
                else packed
            )
            actual = function(*inputs)
            references = tuple(value.detach().requires_grad_() for value in inputs)
            expected = torch.cat(tuple(ulysses_all_to_all(value, 2, 1, mesh).flatten(2) for value in references), -1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert actual.is_contiguous()
            upstream = torch.randn_like(actual)
            actual_grad = torch.autograd.grad(actual, inputs, upstream)
            expected_grad = torch.autograd.grad(expected, references, upstream)
            for found, wanted in zip(actual_grad, expected_grad, strict=True):
                torch.testing.assert_close(found, wanted, rtol=0, atol=0)

            def roundtrip(*values: torch.Tensor) -> tuple[torch.Tensor, ...]:
                exchanged = ulysses_packed_heads_to_sequence(values, mesh)
                sizes = tuple(x.shape[2] // world_size * x.shape[3] for x in values)
                return tuple(
                    ulysses_all_to_all(part.reshape(batch, 7 * world_size, x.shape[2] // world_size, x.shape[3]),
                                       1, 2, mesh)
                    for part, x in zip(exchanged.split(sizes, dim=-1), values, strict=True)
                )

            roundtrip_fn = (
                torch.compile(roundtrip, fullgraph=True, backend="inductor" if device == "cuda" else "aot_eager")
                if compiled
                else roundtrip
            )
            restored = roundtrip_fn(*inputs)
            for found, wanted in zip(restored, inputs, strict=True):
                torch.testing.assert_close(found, wanted, rtol=0, atol=0)
            upstreams = tuple(torch.randn_like(x) for x in inputs)
            gradients = torch.autograd.grad(restored, inputs, upstreams)
            for found, wanted in zip(gradients, upstreams, strict=True):
                torch.testing.assert_close(found, wanted, rtol=0, atol=0)

            decay = torch.randn(batch, 7, world_size * 2, device=target, requires_grad=True)
            beta = torch.randn(batch, 7, world_size * 2, device=target, dtype=dtype, requires_grad=True)
            reference_decay = decay.detach().requires_grad_()
            reference_beta = beta.detach().requires_grad_()

            def exchange_gates(d: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                gates = ulysses_packed_heads_to_sequence((d, b.float()), mesh)
                result_d, result_b = gates.split(2, dim=-1)
                return result_d, result_b.to(b.dtype)

            gates_fn = (
                torch.compile(exchange_gates, fullgraph=True, backend="inductor" if device == "cuda" else "aot_eager")
                if compiled
                else exchange_gates
            )
            actual_gates = gates_fn(decay, beta)
            expected_gates = tuple(
                ulysses_all_to_all(x.transpose(1, 2), 1, 2, mesh).transpose(1, 2).contiguous()
                for x in (reference_decay, reference_beta)
            )
            for found, wanted in zip(actual_gates, expected_gates, strict=True):
                torch.testing.assert_close(found, wanted, rtol=0, atol=0)
            gate_upstream = tuple(torch.randn_like(x) for x in actual_gates)
            actual_grad = torch.autograd.grad(actual_gates, (decay, beta), gate_upstream)
            expected_grad = torch.autograd.grad(expected_gates, (reference_decay, reference_beta), gate_upstream)
            for found, wanted in zip(actual_grad, expected_grad, strict=True):
                torch.testing.assert_close(found, wanted, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class TestPackedAllToAll:
    @pytest.mark.parametrize("compiled", [False, True])
    def test_cpu_forward_backward(self, tmp_path: Path, compiled: bool) -> None:
        mp.spawn(_check_exchange, args=((tmp_path / "rdzv").as_uri(), "cpu", 2, compiled), nprocs=2, join=True)

    @pytest.mark.gpu
    @pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires eight CUDA GPUs")
    @pytest.mark.parametrize("compiled", [False, True])
    def test_sp8_forward_backward(self, tmp_path: Path, compiled: bool) -> None:
        mp.spawn(_check_exchange, args=((tmp_path / "rdzv").as_uri(), "cuda", 8, compiled), nprocs=8, join=True)
