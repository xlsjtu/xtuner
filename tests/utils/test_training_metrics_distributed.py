"""Replica-aware global norms without gathering full model matrices."""

import math

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from xtuner.v1.utils.internal_metrics import InternalMetricsConfig
from xtuner.v1.utils.training_metrics import TrainingMetricsRecorder, capture_gradients


def _worker(rank, world_size, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=world_size, init_method=f"file://{rendezvous}")
    try:
        flat = init_device_mesh("cpu", (world_size,))
        hybrid = init_device_mesh("cpu", (2, 2))
        full = torch.arange(1.0, 17.0).reshape(4, 4)
        grad = full * 0.25
        for mesh, placements in ((flat, [Shard(0)]), (flat, [Replicate()]), (hybrid, [Replicate(), Shard(0)])):
            model = nn.Module()
            model.register_parameter("weight", nn.Parameter(distribute_tensor(full, mesh, placements)))
            model.register_parameter("unused", nn.Parameter(distribute_tensor(full, mesh, placements)))
            model.register_parameter(
                "frozen", nn.Parameter(distribute_tensor(full, mesh, placements), requires_grad=False)
            )
            model.weight.grad = distribute_tensor(grad, mesh, placements)
            recorder = TrainingMetricsRecorder(
                InternalMetricsConfig(
                    collection_mode="training", internal_metrics_interval=1, groups=("B",), stats=("norm", "mean")
                ),
                model,
            )
            try:
                with recorder.step(1, 1):
                    capture_gradients(model)
                    # Rank-local optional rows must not change collective ordering.
                    if rank == 0:
                        recorder.add("conditional", torch.tensor([2.0]))
                        recorder.loads["conditional_router"] = torch.tensor([1.0, 3.0], dtype=torch.float64)
                    result = recorder.pop_metrics()["internal"]
                assert result["param/weight/norm"] == pytest.approx(full.norm().item())
                assert result["param/weight/mean"] == pytest.approx(full.mean().item())
                assert result["grad/weight/norm"] == pytest.approx(grad.norm().item())
                assert result["grad/unused/nonfinite_count"] == 0
                assert "grad/unused/norm" not in result
                assert not any("frozen" in key for key in result)
                assert result["conditional/norm"] == 2
                assert result["router/conditional_router/expert_001/count"] == 3
            finally:
                recorder.close()
        # Ordinary tensors are replicated over the process group.
        plain = nn.Linear(4, 4, bias=False)
        plain.weight.data.copy_(full)
        recorder = TrainingMetricsRecorder(
            InternalMetricsConfig(
                collection_mode="training", internal_metrics_interval=1, groups=("B",), stats=("norm",)
            ),
            plain,
        )
        with recorder.step(1, 1):
            assert math.isclose(
                recorder.pop_metrics()["internal"]["param/weight/norm"], full.norm().item(), rel_tol=1e-6
            )
        recorder.close()
    finally:
        dist.destroy_process_group()


def test_sharded_replicated_and_hsdp_counts(tmp_path):
    mp.spawn(_worker, args=(4, str(tmp_path / "metrics-init")), nprocs=4, join=True)
