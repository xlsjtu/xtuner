"""Compare EP-replicated LongCat fusion with an ordinary complete-table
model."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.nn.functional import all_reduce
from torch.distributed.tensor import DTensor

from xtuner.v1.model.moe.moe import MoE
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig, LongCatNgramEmbedding
from xtuner.v1.module.longcat_ngram.optim import configure_ngram_optimizer
from xtuner.v1.module.longcat_ngram.table import row_range


def _worker(rank: int, rendezvous: str, amplification: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        torch.manual_seed(173)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("ep",))
        module = LongCatNgramEmbedding(
            LongCatNgramConfig(table_parameter_budget=1000, amplification=amplification), 17, 24, 2
        )
        module.initialize()
        reference = copy.deepcopy(module)
        # The oracle uses ordinary PyTorch operators with complete parameters.
        for index, projection in enumerate(reference.projections):
            linear = torch.nn.Linear(module.width, 24, bias=False)
            linear.load_state_dict(projection.state_dict())
            reference.projections[index] = linear
        if amplification == "layernorm":
            norm = torch.nn.LayerNorm(24, eps=module.config.norm_epsilon)
            norm.load_state_dict(reference.output_norm.state_dict())
            reference.output_norm = norm
        module.table.shard(mesh)
        # Exercise the production EP conversion; it must leave the owner table
        # sharded while replicating projections and optional normalization.
        layout = SimpleNamespace(ep_mesh=mesh, expert_tp_mesh=None)
        MoE._replicate_other_params(layout, module)
        assert module.table.weight.placements[0].is_shard()
        assert module.projections[0].weight.placements[0].is_replicate()
        optimizers = [torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False) for model in (module, reference)]
        for model, optimizer in zip((module, reference), optimizers):
            configure_ngram_optimizer(model, optimizer)
        tokens = torch.tensor([[1, 3, 5, 2, 7], [3, 5, 1, 7, 6]])
        base = torch.randn(2, 5, 24)
        local_base = base[rank : rank + 1].clone().requires_grad_()
        full_base = base.clone().requires_grad_()
        expected = reference(full_base, reference.hash(tokens))
        actual = module(local_base, module.hash(tokens[rank : rank + 1]))
        torch.testing.assert_close(actual, expected[rank : rank + 1], rtol=0, atol=0)
        expected.square().sum().div(expected.numel()).backward()
        all_reduce(actual.square().sum() / expected.numel(), op=dist.ReduceOp.SUM).backward()
        torch.testing.assert_close(local_base.grad / 2, full_base.grad[rank : rank + 1])
        start, end = row_range(module.table.weight.shape[0], 2, rank)
        for name, parameter in module.named_parameters():
            assert isinstance(parameter.grad, DTensor)
            gradient = parameter.grad.to_local()
            # CE's differentiable all-reduce multiplies each local loss gradient
            # by world size. Owner gradients sum via A2A; replicas average via EP.
            gradient.div_(2)
            if name != "table.weight":
                dist.all_reduce(gradient)
            oracle = reference.get_parameter(name).grad
            if name == "table.weight":
                oracle = oracle[start:end]
            torch.testing.assert_close(gradient, oracle, rtol=1e-5, atol=1e-7)
        for optimizer in optimizers:
            optimizer.step()
        for name, parameter in module.named_parameters():
            oracle = reference.get_parameter(name)
            expected_weight = oracle[start:end] if name == "table.weight" else oracle
            torch.testing.assert_close(parameter.to_local(), expected_weight, rtol=1e-5, atol=1e-7)
            for key in ("exp_avg", "exp_avg_sq"):
                value = optimizers[1].state[oracle][key]
                expected_state = value[start:end] if name == "table.weight" else value
                torch.testing.assert_close(
                    optimizers[0].state[parameter][key].to_local(), expected_state, rtol=1e-5, atol=1e-8
                )
    finally:
        dist.destroy_process_group()


class TestLongCatEPFusion:
    @pytest.mark.parametrize("amplification", ["sqrt_hidden", "none", "layernorm"])
    def test_replicated_fusion_gradients_and_adam(self, tmp_path: Path, amplification: str) -> None:
        # Spawn avoids inheriting a CUDA runtime initialized during imports on GPU hosts.
        mp.start_processes(
            _worker, args=(str(tmp_path / "store"), amplification), nprocs=2, start_method="spawn", join=True
        )
