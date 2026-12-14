"""Real Gloo all-to-all, owner-gradient and resharded optimizer checkpoint
tests."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.nn.functional import all_reduce

from xtuner.v1.module.longcat_ngram.table import NgramTable, row_range


def _worker(rank, parts, rendezvous, checkpoint, restore, rows):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=parts)
    try:
        mesh = init_device_mesh("cpu", (parts,), mesh_dim_names=("owners",))
        reference = NgramTable(rows, 3)
        reference.initialize(173, 0.02)
        with torch.device("meta"):
            table = NgramTable(rows, 3)
        table.shard(mesh)
        table.to_empty(device="cpu")
        table.initialize(173, 0.02)
        start, end = row_range(rows, parts, rank)
        torch.testing.assert_close(table.weight.to_local(), reference.weight[start:end], rtol=0, atol=0)
        optimizer = torch.optim.AdamW(table.parameters(), lr=0.01, weight_decay=0)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, weight_decay=0)
        batches = [torch.tensor([0, 0, 1]), torch.tensor([rows - 1, 1])]
        if parts > 2:
            batches += [torch.empty(0, dtype=torch.long)] * (parts - 2)
        all_ids = torch.cat(batches)
        # Independent complete-table update, with duplicated rows across ranks.
        reference_loss = reference(all_ids, torch.float32).square().sum() / all_ids.numel()
        reference_loss.backward()
        reference_optimizer.step()

        if restore:
            model_state, optim_state = get_state_dict(table, optimizer)
            state = {"model": model_state, "optimizer": optim_state}
            dcp.load(state, checkpoint_id=checkpoint)
            set_state_dict(table, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
        else:
            ids = batches[rank]
            output = table(ids, torch.float32)
            local_loss = output.square().sum() / all_ids.numel()
            all_reduce(local_loss, op=dist.ReduceOp.SUM).backward()
            # Same average that FSDP applies, after the custom owner SUM.
            table.weight.grad.div_(parts)
            torch.testing.assert_close(
                table.weight.grad.to_local(), reference.weight.grad[start:end], rtol=1e-6, atol=1e-8
            )
            optimizer.step()

        torch.testing.assert_close(table.weight.to_local(), reference.weight[start:end], rtol=1e-6, atol=1e-8)
        for key in ("exp_avg", "exp_avg_sq"):
            actual = optimizer.state[table.weight][key].to_local()
            expected = reference_optimizer.state[reference.weight][key][start:end]
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-9)
        if not restore:
            model_state, optim_state = get_state_dict(table, optimizer)
            dcp.save({"model": model_state, "optimizer": optim_state}, checkpoint_id=checkpoint)
    finally:
        dist.destroy_process_group()


class TestDistributedLongCat:
    @pytest.mark.parametrize("parts,rows", [(2, 7), (3, 7), (3, 2)])
    def test_all_to_all_update_and_optimizer_reshard(self, tmp_path: Path, parts: int, rows: int):
        checkpoint = str(tmp_path / "checkpoint")
        mp.start_processes(
            _worker,
            args=(parts, str(tmp_path / "train_store"), checkpoint, False, rows),
            nprocs=parts,
            start_method="spawn",
            join=True,
        )

        restored_parts = 3 if parts == 2 else 2
        mp.start_processes(
            _worker,
            args=(restored_parts, str(tmp_path / "restore_store"), checkpoint, True, rows),
            nprocs=restored_parts,
            start_method="spawn",
            join=True,
        )


def _initialize_worker(rank, rendezvous):
    from unittest.mock import patch

    from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

    from xtuner.v1.module.longcat_ngram import LongCatNgramConfig, LongCatNgramEmbedding
    from xtuner.v1.utils.init_weight import default_init_weights

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        cfg = LongCatNgramConfig(vocab_size_ratio=1)
        with torch.device("meta"):
            module = LongCatNgramEmbedding(cfg, 17, 24, 2)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("owner",))
        module.table.shard(mesh)
        for projection in module.projections:
            projection.weight = torch.nn.Parameter(distribute_tensor(projection.weight, mesh, (Replicate(),)))
        module.to_empty(device="cpu")
        original = DTensor.full_tensor

        def guarded(tensor, *args, **kwargs):
            assert tensor.shape != module.table.weight.shape, "Full table gather during initialization"
            return original(tensor, *args, **kwargs)

        with patch.object(DTensor, "full_tensor", guarded):
            names = default_init_weights(module)
        assert names == set(dict(module.named_parameters()))
        reference = LongCatNgramEmbedding(cfg, 17, 24, 2)
        reference.initialize()
        start, end = row_range(module.table.rows, 2, rank)
        torch.testing.assert_close(module.table.weight.to_local(), reference.table.weight[start:end], rtol=0, atol=0)
        assert module.table.weight.dtype == torch.float32
    finally:
        dist.destroy_process_group()


def test_native_owner_local_initialization_no_full_gather(tmp_path):
    mp.start_processes(
        _initialize_worker, args=(str(tmp_path / "init_store"),), nprocs=2, start_method="spawn", join=True
    )
