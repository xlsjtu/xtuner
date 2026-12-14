import copy
import os
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from xtuner.v1.optim.swap_adamw import SwapAdamW
from xtuner.v1.patch.dcp_interleaved_planner import InterleavedShardLoadPlanner, InterleavedShardSavePlanner


def _local(value: torch.Tensor) -> torch.Tensor:
    return value.to_local() if isinstance(value, DTensor) else value


@pytest.fixture(scope="module")
def distributed() -> Iterator[None]:
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Run with torchrun --standalone --nproc-per-node=4 -m pytest")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    yield
    dist.destroy_process_group()


@pytest.mark.gpu
class TestSwapAdamW:
    def test_local_load_rebinds_state_and_groups(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for optimizer swapping")
        p = nn.Parameter(torch.arange(16, device="cuda", dtype=torch.float32))
        opt = SwapAdamW([p], lr=0.01, foreach=False, fused=False, amsgrad=True)
        p.grad = torch.ones_like(p)
        opt.step()
        q = nn.Parameter(p.detach().clone())
        resumed = SwapAdamW([q], lr=0.9, foreach=False, fused=False, amsgrad=True)
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        # Changing the loaded group exercises scheduler updates after resume.
        for optimizer in (opt, resumed):
            optimizer.param_groups[0]["lr"] = 0.002
        self._assert_host_state(resumed, q)
        for param, optimizer in ((p, opt), (q, resumed)):
            param.grad = torch.full_like(param, 0.25)
            optimizer.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "step"):
            torch.testing.assert_close(opt.state[p][key], resumed.state[q][key], rtol=0, atol=0)
        empty = resumed.state_dict()
        empty["state"] = {}
        resumed.load_state_dict(empty)
        self._assert_host_state(resumed, q)
        assert resumed.state[q]["step"].item() == 0
        assert torch.count_nonzero(resumed.state[q]["exp_avg"]) == 0

    @pytest.mark.parametrize(("initial_amsgrad", "loaded_amsgrad"), [(False, True), (True, False)])
    def test_local_load_rejects_amsgrad_change_before_mutation(
        self, initial_amsgrad: bool, loaded_amsgrad: bool
    ) -> None:
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for optimizer swapping")
        p = nn.Parameter(torch.arange(16, device="cuda", dtype=torch.float32))
        opt = SwapAdamW([p], lr=0.01, foreach=False, fused=False, amsgrad=initial_amsgrad)
        p.grad = torch.ones_like(p)
        opt.step()
        state_keys = ["exp_avg", "exp_avg_sq", "step"]
        if initial_amsgrad:
            state_keys.append("max_exp_avg_sq")
        before = {key: opt.state[p][key].clone() for key in state_keys}

        state = opt.state_dict()
        state["state"] = {}
        state["param_groups"][0]["amsgrad"] = loaded_amsgrad
        with pytest.raises(ValueError, match="changes amsgrad"):
            opt.load_state_dict(state)

        assert opt.param_groups[0]["amsgrad"] is initial_amsgrad
        for key, expected in before.items():
            torch.testing.assert_close(opt.state[p][key], expected, rtol=0, atol=0)
        p.grad = torch.full_like(p, 0.25)
        opt.step()

    @pytest.mark.parametrize("rows", [3, 11])
    @pytest.mark.parametrize("hsdp", [False, True])
    @pytest.mark.parametrize("amsgrad", [False, True])
    def test_dcp_preserves_all_shards_and_next_updates(
        self, distributed: None, tmp_path: Path, hsdp: bool, amsgrad: bool, rows: int
    ) -> None:
        mesh = init_device_mesh("cuda", (2, 2) if hsdp else (4,))
        placements = (Replicate(), Shard(0)) if hsdp else (Shard(0),)
        # Uneven shard sizes and different gradients expose lost rank metadata.
        initial = torch.linspace(-1, 1, rows * 8, device="cuda").reshape(rows, 8)
        p = nn.Parameter(distribute_tensor(initial.clone(), mesh, placements))
        model = nn.Module()
        model.register_parameter("weight", p)
        opt = SwapAdamW([p], lr=0.01, amsgrad=amsgrad, foreach=False, fused=False)
        ref = nn.Parameter(_local(p).detach().clone())
        ref_opt = torch.optim.AdamW([ref], lr=0.01, amsgrad=amsgrad, foreach=False, fused=False)
        grad = distribute_tensor(initial.square() + 0.1, mesh, placements)
        for step in range(2):
            p.grad = grad * (step + 1)
            ref.grad = _local(p.grad).clone()
            opt.step()
            ref_opt.step()
        torch.testing.assert_close(_local(p), ref, rtol=0, atol=0)
        options = StateDictOptions(cpu_offload=True)
        path_list = [str(tmp_path / "checkpoint") if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(path_list, src=0)
        path = Path(path_list[0])
        state = {"optimizer": get_optimizer_state_dict(model, opt, options=options)}
        dcp.save(state, checkpoint_id=path, planner=InterleavedShardSavePlanner())
        metadata = dcp.FileSystemReader(path).read_metadata()
        for key in ("exp_avg", "exp_avg_sq"):
            md = metadata.state_dict_metadata[f"optimizer.state.weight.{key}"]
            assert md.size == p.shape
            assert sum(c.sizes.numel() for c in md.chunks) == p.numel()
            assert len(md.chunks) == (2 if hsdp else 4)
        q = nn.Parameter(p.detach().clone())
        resumed_model = nn.Module()
        resumed_model.register_parameter("weight", q)
        resumed = SwapAdamW([q], lr=0.9, amsgrad=amsgrad, foreach=False, fused=False)
        target = {"optimizer": get_optimizer_state_dict(resumed_model, resumed, options=options)}
        dcp.load(target, checkpoint_id=path, planner=InterleavedShardLoadPlanner())
        set_optimizer_state_dict(resumed_model, resumed, target["optimizer"], options=options)
        self._assert_host_state(resumed, q)
        for key in ("exp_avg", "exp_avg_sq"):
            assert isinstance(resumed.state[q][key], DTensor)
            torch.testing.assert_close(_local(resumed.state[q][key]), _local(opt.state[p][key]), rtol=0, atol=0)
        before = _local(resumed.state[q]["exp_avg"]).clone()
        for step in range(2, 4):
            for optimizer in (opt, resumed, ref_opt):
                optimizer.param_groups[0]["lr"] = 0.005 / (step + 1)
            p.grad = grad * (step + 1)
            q.grad = p.grad.clone()
            ref.grad = _local(p.grad).clone()
            for optimizer in (opt, resumed, ref_opt):
                optimizer.step()
            torch.testing.assert_close(_local(q), _local(p), rtol=0, atol=0)
            torch.testing.assert_close(_local(q), ref, rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq", "step"):
                torch.testing.assert_close(_local(resumed.state[q][key]), _local(opt.state[p][key]), rtol=0, atol=0)
        if before.numel():
            assert not torch.equal(before, _local(resumed.state[q]["exp_avg"]))
        self._assert_host_state(resumed, q)
        # A second save/load must serialize the moments updated after resume.
        dcp.save(
            {"optimizer": get_optimizer_state_dict(resumed_model, resumed, options=options)},
            checkpoint_id=path.parent / "after_resume",
            planner=InterleavedShardSavePlanner(),
        )
        target = {"optimizer": get_optimizer_state_dict(model, opt, options=options)}
        dcp.load(target, checkpoint_id=path.parent / "after_resume", planner=InterleavedShardLoadPlanner())
        set_optimizer_state_dict(model, opt, target["optimizer"], options=options)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(_local(opt.state[p][key]), _local(resumed.state[q][key]), rtol=0, atol=0)

    def test_rejects_truncated_legacy_checkpoint(self, distributed: None, tmp_path: Path) -> None:
        mesh = init_device_mesh("cuda", (4,))
        p = nn.Parameter(distribute_tensor(torch.ones(16, 8, device="cuda"), mesh, (Shard(0),)))
        model = nn.Module()
        model.register_parameter("weight", p)
        optimizer = SwapAdamW([p], foreach=False, fused=False)
        options = StateDictOptions(cpu_offload=True)
        paths = [str(tmp_path / "legacy") if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(paths, src=0)
        legacy = get_optimizer_state_dict(model, optimizer, options=options)
        for key in ("exp_avg", "exp_avg_sq"):
            legacy["state"]["weight"][key] = _local(legacy["state"]["weight"][key])
        dcp.save({"optimizer": legacy}, checkpoint_id=paths[0], planner=InterleavedShardSavePlanner())
        target = {"optimizer": get_optimizer_state_dict(model, optimizer, options=options)}
        with pytest.raises(dcp.CheckpointException, match="Optimizer state shape mismatch"):
            dcp.load(target, checkpoint_id=paths[0], planner=InterleavedShardLoadPlanner())

    def test_dcp_reshards_fsdp_moments_into_hsdp(self, distributed: None, tmp_path: Path) -> None:
        fsdp = init_device_mesh("cuda", (4,))
        hsdp = init_device_mesh("cuda", (2, 2))
        initial = torch.linspace(-1, 1, 88, device="cuda").reshape(11, 8)
        p = nn.Parameter(distribute_tensor(initial.clone(), fsdp, (Shard(0),)))
        model = nn.Module()
        model.register_parameter("weight", p)
        optimizer = SwapAdamW([p], lr=0.01, foreach=False, fused=False)
        ref = nn.Parameter(initial.clone())
        reference = torch.optim.AdamW([ref], lr=0.01, foreach=False, fused=False)
        for step in range(2):
            grad = initial.square() + step + 0.25
            p.grad = distribute_tensor(grad, fsdp, (Shard(0),))
            ref.grad = grad.clone()
            optimizer.step()
            reference.step()
        paths = [str(tmp_path / "reshard") if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(paths, src=0)
        options = StateDictOptions(cpu_offload=True)
        dcp.save(
            {"optimizer": get_optimizer_state_dict(model, optimizer, options=options)},
            checkpoint_id=paths[0],
            planner=InterleavedShardSavePlanner(),
        )
        q = nn.Parameter(distribute_tensor(ref.detach().clone(), hsdp, (Replicate(), Shard(0))))
        resumed_model = nn.Module()
        resumed_model.register_parameter("weight", q)
        resumed = SwapAdamW([q], lr=0.01, foreach=False, fused=False)
        target = {"optimizer": get_optimizer_state_dict(resumed_model, resumed, options=options)}
        dcp.load(target, checkpoint_id=paths[0], planner=InterleavedShardLoadPlanner())
        set_optimizer_state_dict(resumed_model, resumed, target["optimizer"], options=options)
        self._assert_host_state(resumed, q)
        for key in ("exp_avg", "exp_avg_sq"):
            expected = distribute_tensor(reference.state[ref][key], hsdp, (Replicate(), Shard(0)))
            torch.testing.assert_close(_local(resumed.state[q][key]), _local(expected).cpu(), rtol=0, atol=0)
        ref.grad = initial.square() + 2.25
        q.grad = distribute_tensor(ref.grad.clone(), hsdp, (Replicate(), Shard(0)))
        reference.step()
        resumed.step()
        torch.testing.assert_close(q.full_tensor(), ref, rtol=0, atol=0)

    def _assert_host_state(self, optimizer: SwapAdamW, param: torch.Tensor) -> None:
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = optimizer.state[param].get(key)
            if value is not None:
                local = _local(value)
                assert local.device.type == "cpu"
                assert local.numel() == 0 or local.is_pinned()
