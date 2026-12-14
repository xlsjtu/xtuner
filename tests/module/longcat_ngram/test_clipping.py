"""Exercise native clipping with replicated backbone and uneven owner
shards."""

from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import Replicate, distribute_tensor

from xtuner.v1.config import AdamWConfig
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.model.base import BaseModel
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig, LongCatNgramEmbedding
from xtuner.v1.module.longcat_ngram.optim import configure_ngram_optimizer


class _ClipModel(torch.nn.Module):
    # Use the production parameter enumeration, owner normalization and norm
    # reduction without constructing an unrelated CUDA decoder stack.
    _clean_param_name = BaseModel._clean_param_name
    trainable_parameters = BaseModel.trainable_parameters
    scale_input_ngram_grad = BaseModel.scale_input_ngram_grad
    scale_and_reduce_grad = BaseModel.scale_and_reduce_grad
    cal_grad_norm = BaseModel.cal_grad_norm

    def __init__(self, mesh: DeviceMesh) -> None:
        super().__init__()
        self.backbone = torch.nn.Parameter(distribute_tensor(torch.ones(2), mesh, (Replicate(),)))
        self.longcat_ngram = LongCatNgramEmbedding(
            LongCatNgramConfig(max_order=2, num_subtables=1, table_parameter_budget=14), 17, 2, 2
        )
        self.longcat_ngram.initialize()
        self.longcat_ngram.table.shard(mesh)
        projection = self.longcat_ngram.projections[0]
        projection.weight = torch.nn.Parameter(distribute_tensor(projection.weight.detach(), mesh, (Replicate(),)))


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        model = _ClipModel(init_device_mesh("cpu", (2,), mesh_dim_names=("owner",)))
        engine = object.__new__(TrainEngine)
        engine.model = model
        engine.optim_cfg = AdamWConfig(max_grad_norm=1.0)
        engine.optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
        configure_ngram_optimizer(model, engine.optimizer)
        table = model.longcat_ngram.table.weight
        projection = model.longcat_ngram.projections[0].weight
        table_group = next(group for group in engine.optimizer.param_groups if group.get("longcat_table"))
        assert table_group["longcat_clip_mode"] == "separate"

        for mode, magnitude in (("separate", 1000.0), ("separate", 100000.0), ("joint", 1000.0)):
            table_group["longcat_clip_mode"] = mode
            model.backbone.grad = torch.zeros_like(model.backbone)
            model.backbone.grad.to_local()[0] = 3
            projection.grad = torch.zeros_like(projection)
            projection.grad.to_local()[0, 0] = 4
            table.grad = torch.zeros_like(table)
            # Owner normalization divides the routed gradient by world size.
            table.grad.to_local()[0, 0] = magnitude * (0.6 if rank == 0 else 0.8) * 2
            norm = engine.clip_grad_norm()
            joint_norm = (25 + magnitude**2) ** 0.5
            torch.testing.assert_close(norm, torch.tensor(joint_norm))
            dense_coefficient = 1 / (5 + 1e-6) if mode == "separate" else 1 / (joint_norm + 1e-6)
            table_coefficient = 1 / (magnitude + 1e-6) if mode == "separate" else dense_coefficient
            torch.testing.assert_close(model.backbone.grad.to_local()[0], torch.tensor(3 * dense_coefficient))
            torch.testing.assert_close(projection.grad.to_local()[0, 0], torch.tensor(4 * dense_coefficient))
            torch.testing.assert_close(
                table.grad.to_local()[0, 0], torch.tensor(magnitude * (0.6 if rank == 0 else 0.8) * table_coefficient)
            )

        # A nonfinite table gradient must skip BOTH groups, even though the
        # backbone's own norm is finite and its clipping is independent.
        table_group["longcat_clip_mode"] = "separate"
        table.grad.to_local()[0, 0] = float("inf")
        before = [parameter.to_local().detach().clone() for parameter in model.parameters()]
        norm = engine.clip_grad_norm()
        assert torch.isinf(norm)
        engine.step_optimizer(norm)
        for parameter, expected in zip(model.parameters(), before):
            torch.testing.assert_close(parameter.to_local(), expected, rtol=0, atol=0)
            assert parameter.grad is None
        assert not engine.optimizer.state
    finally:
        dist.destroy_process_group()


class TestLongCatClipping:
    def test_native_independent_global_norms_and_nonfinite_skip(self, tmp_path: Path) -> None:
        mp.start_processes(_worker, args=(str(tmp_path / "store"),), nprocs=2, start_method="fork", join=True)
