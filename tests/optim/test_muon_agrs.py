# Copyright (c) OpenMMLab. All rights reserved.
"""Multi-process regressions for Muon's all-gather/reduce-scatter path."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.multiprocessing import spawn

from xtuner.v1.optim.muon import Muon, _agrs_orthogonalize, zeropower_via_newtonschulz5


def drain(generator):
    while True:
        try:
            next(generator)
        except StopIteration as result:
            return result.value


def matrix(shape, offset=0):
    values = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    return torch.sin(values * 0.17 + offset) + 0.1


def local_slice(value, dim, rank, size):
    width = (value.size(dim) + size - 1) // size
    start = min(rank * width, value.size(dim))
    return value.narrow(dim, start, min(width, value.size(dim) - start))


def check_orthogonalize(group):
    size, rank = group.size(), group.rank()
    # Include even, uneven and empty shards along both matrix dimensions,
    # remainder/full batches, and fused experts on a nondividing world size.
    for shape, num_experts in (((8, 6), 1), ((7, 5), 1), ((1, 1), 1), ((9, 5), 3)):
        for dim in (0, 1):
            for batch in (1, size):
                full = [matrix(shape, index) for index in range(batch)]
                inputs = [local_slice(value, dim, rank, size).to(torch.bfloat16) for value in full]
                inputs_before = [value.clone() for value in inputs]
                calls = []

                def orthogonalize(value, epsilon, num_experts):
                    calls.append(tuple(value.shape))
                    return zeropower_via_newtonschulz5(value, epsilon=epsilon, num_experts=num_experts)

                actual = drain(
                    _agrs_orthogonalize(inputs, dim, shape[dim], group, orthogonalize, False, 1e-7, num_experts)
                )
                assert len(calls) == sum(index % size == rank for index in range(batch))
                for value, result, before in zip(full, actual, inputs_before):
                    expected = zeropower_via_newtonschulz5(value.to(torch.bfloat16), num_experts=num_experts)
                    expected = local_slice(expected, dim, rank, size)
                    assert result.shape == before.shape
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                for value, before in zip(inputs, inputs_before):
                    torch.testing.assert_close(value, before, rtol=0, atol=0)


def check_optimizer(mesh, rank, world_size):
    for dim in (0, 1):
        for enable_all2all in (False, True):
            for nesterov in (False, True):
                # world_size+1 matrices cover a full batch and a remainder. With
                # all2all enabled, only the remainder uses AGRS.
                initial = [matrix((7, 5), index).to(torch.bfloat16) for index in range(world_size + 1)]
                params = [torch.nn.Parameter(distribute_tensor(value, mesh, [Shard(dim)])) for value in initial]
                optimizer = Muon(
                    params,
                    lr=0.02,
                    mu=0.8,
                    weight_decay=0.1,
                    adjust_lr="none",
                    nesterov=nesterov,
                    enable_all2all=enable_all2all,
                    remainder_strategy="agrs",
                    optim_state_dtype=torch.float32,
                )
                expected = [value.clone() for value in initial]
                momentums = [torch.zeros_like(value, dtype=torch.float32) for value in initial]
                for step in range(2):
                    gradients = [matrix((7, 5), index + step + 0.5).to(torch.bfloat16) for index in range(len(params))]
                    for param, grad in zip(params, gradients):
                        param.grad = distribute_tensor(grad, mesh, [Shard(dim)])
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    for index, grad in enumerate(gradients):
                        momentum = momentums[index]
                        momentum.mul_(0.8).add_(grad.float())
                        direction = grad.float() + momentum * 0.8 if nesterov else momentum
                        direction = zeropower_via_newtonschulz5(direction.to(torch.bfloat16))
                        expected[index].mul_(1 - 0.02 * 0.1)
                        expected[index].sub_(direction.mul(0.02))
                        torch.testing.assert_close(
                            params[index].to_local(),
                            local_slice(expected[index], dim, rank, world_size),
                            rtol=0,
                            atol=0,
                        )
                        state = optimizer.state[params[index]]["momentum"]
                        assert state.dtype == torch.float32
                        torch.testing.assert_close(
                            state.to_local(), local_slice(momentum, dim, rank, world_size), rtol=0, atol=0
                        )
                    assert optimizer.param_groups[0]["step"] == step + 1


def agrs_worker(rank, world_size, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
    )
    try:
        check_orthogonalize(dist.group.WORLD)
        if world_size == 4:
            # Nonconsecutive global ranks catch use of global instead of group rank.
            for ranks in ([0, 2], [1, 3]):
                group = dist.new_group(ranks, timeout=timedelta(seconds=120))
                if rank in ranks:
                    check_orthogonalize(group)
        check_optimizer(DeviceMesh("cpu", list(range(world_size))), rank, world_size)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_agrs_matches_unsharded_reference(tmp_path, world_size):
    spawn(agrs_worker, args=(world_size, str(tmp_path / "rendezvous")), nprocs=world_size)
