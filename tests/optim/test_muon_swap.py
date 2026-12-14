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
from torch.distributed.tensor import DTensor, Partial, Placement, Replicate, Shard, distribute_tensor

from xtuner.v1.optim import ConceptMuon, Muon
from xtuner.v1.optim.concept_qwen35_muon import local_row_range
from xtuner.v1.patch.dcp_interleaved_planner import InterleavedShardLoadPlanner, InterleavedShardSavePlanner


def _local(value: torch.Tensor) -> torch.Tensor:
    return value.to_local() if isinstance(value, DTensor) else value


@pytest.fixture(scope="module")
def distributed() -> Iterator[None]:
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Run with torchrun --standalone --nproc-per-node=4 -m pytest")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    yield
    dist.destroy_process_group()


@pytest.mark.gpu
class TestMuonSwap:
    @pytest.mark.parametrize("hsdp", [False, True])
    @pytest.mark.parametrize("concept", [False, True])
    @pytest.mark.parametrize("all2all", [False, True])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_swap_matches_device_state_and_dcp_resume(
        self, distributed: None, tmp_path: Path, concept: bool, all2all: bool, dtype: torch.dtype, hsdp: bool
    ) -> None:
        mesh = init_device_mesh("cuda", (2, 2) if hsdp else (4,))
        placements = (Replicate(), Shard(0)) if hsdp else (Shard(0),)

        def make(swap: bool) -> tuple[nn.Module, Muon]:
            model = nn.Module()
            # Four matrices exercise a full all-to-all batch; a distinct fused
            # gate matrix exercises the padded remainder and ranks with no gate rows.
            for index in range(5):
                value = torch.linspace(-0.4, 0.6, 88, device="cuda", dtype=dtype).reshape(11, 8) + index / 100
                model.register_parameter(f"matrix_{index}", nn.Parameter(distribute_tensor(value, mesh, placements)))
            for name, rows in (("embedding", 11), ("small", 2), ("foreach", 3), ("qkv", 12)):
                value = torch.linspace(-0.3, 0.7, rows * 8, device="cuda", dtype=dtype).reshape(rows, 8)
                model.register_parameter(name, nn.Parameter(distribute_tensor(value, mesh, placements)))
            matrices = [getattr(model, f"matrix_{index}") for index in range(5)]
            groups = [
                {"params": matrices + [model.qkv]},
                {"params": [model.embedding, model.small], "algorithm": "adamw", "adamw_foreach": False},
                {"params": [model.foreach], "algorithm": "adamw", "adamw_foreach": True},
            ]
            options = {}
            if concept:
                options = {"muon_split_sizes": {matrices[-1]: (5, 4)}, "muon_adamw_ranges": {matrices[-1]: (9, 11)}}
            cls = ConceptMuon if concept else Muon
            optimizer = cls(
                groups,
                lr=0.01,
                enable_all2all=all2all,
                optim_state_dtype=torch.float32,
                swap_optimizer=swap,
                muon_qkv_split_shapes={model.qkv: (2, 1, 1)},
                **options,
            )
            return model, optimizer

        def update(model: nn.Module, optimizer: Muon, step: int) -> None:
            for index, param in enumerate(model.parameters()):
                grad = torch.linspace(0.1, 0.5, param.numel(), device="cuda", dtype=dtype).reshape(param.shape)
                param.grad = distribute_tensor(grad * (step + index + 1), mesh, placements)
            optimizer.param_groups[0]["lr"] = 0.01 / (step + 1)
            optimizer.step()

        def equal(left_model: nn.Module, left: Muon, right_model: nn.Module, right: Muon) -> None:
            for p, q in zip(left_model.parameters(), right_model.parameters()):
                torch.testing.assert_close(_local(p), _local(q), rtol=0, atol=0)
                assert left.state[p].keys() == right.state[q].keys()
                for name, value in left.state[p].items():
                    other = right.state[q][name]
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(_local(value).cpu(), _local(other).cpu(), rtol=0, atol=0)
                    else:
                        assert value == other
            assert [g["step"] for g in left.param_groups] == [g["step"] for g in right.param_groups]

        def host_state(model: nn.Module, optimizer: Muon) -> None:
            for param in model.parameters():
                for value in optimizer.state[param].values():
                    if isinstance(value, torch.Tensor):
                        assert isinstance(value, DTensor)
                        assert value.shape == param.shape
                        assert value.placements == param.placements
                        assert value.dtype == torch.float32
                        local = value.to_local()
                        assert local.device.type == "cpu"
                        assert local.numel() == 0 or local.is_pinned()

        control_model, control = make(False)
        model, optimizer = make(True)
        assert not control.state and not optimizer.state
        for step in range(2):
            update(control_model, control, step)
            update(model, optimizer, step)
            equal(control_model, control, model, optimizer)
            host_state(model, optimizer)
        paths = [str(tmp_path / "checkpoint") if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(paths, src=0)
        path = Path(paths[0])
        options = StateDictOptions(cpu_offload=True)
        saved = {"optimizer": get_optimizer_state_dict(model, optimizer, options=options)}
        dcp.save(saved, checkpoint_id=path, planner=InterleavedShardSavePlanner())
        metadata = dcp.FileSystemReader(path).read_metadata()
        for fqn, md in metadata.state_dict_metadata.items():
            if fqn.endswith((".momentum", ".variance", ".gate_momentum", ".gate_variance")):
                name = fqn[len("optimizer.state.") :].rsplit(".", 1)[0]
                assert md.size == model.get_parameter(name).shape
                assert sum(c.sizes.numel() for c in md.chunks) == md.size.numel()
        resumed_model, resumed = make(True)
        # Resume into a fresh optimizer, without a dummy update.
        with torch.no_grad():
            for target, source in zip(resumed_model.parameters(), model.parameters()):
                target.copy_(source)
        target = {"optimizer": get_optimizer_state_dict(resumed_model, resumed, options=options)}
        dcp.load(target, checkpoint_id=path, planner=InterleavedShardLoadPlanner())
        set_optimizer_state_dict(resumed_model, resumed, target["optimizer"], options=options)
        equal(model, optimizer, resumed_model, resumed)
        host_state(resumed_model, resumed)
        for step in range(2, 4):
            update(control_model, control, step)
            update(resumed_model, resumed, step)
            equal(control_model, control, resumed_model, resumed)
            host_state(resumed_model, resumed)
        dcp.save(
            {"optimizer": get_optimizer_state_dict(resumed_model, resumed, options=options)},
            checkpoint_id=path.parent / "resaved",
            planner=InterleavedShardSavePlanner(),
        )
        target = {"optimizer": get_optimizer_state_dict(model, optimizer, options=options)}
        dcp.load(target, checkpoint_id=path.parent / "resaved", planner=InterleavedShardLoadPlanner())
        set_optimizer_state_dict(model, optimizer, target["optimizer"], options=options)
        host_state(model, optimizer)
        for p, q in zip(model.parameters(), resumed_model.parameters()):
            for name, value in optimizer.state[p].items():
                other = resumed.state[q][name]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(_local(value), _local(other), rtol=0, atol=0)
                else:
                    assert value == other

    @pytest.mark.parametrize("concept", [False, True])
    @pytest.mark.parametrize("key_kind", ["index", "sparse_id", "fqn"])
    def test_unsharded_load_restores_host_state(self, distributed: None, concept: bool, key_kind: str) -> None:
        cls = ConceptMuon if concept else Muon
        p = nn.Parameter(torch.zeros(8, 8, device="cuda", dtype=torch.bfloat16))
        q = nn.Parameter(p.detach().clone())
        options = {"optim_state_dtype": torch.float32} if concept else {}
        control = cls([p], **options)
        swapped = cls([q], swap_optimizer=True, **options)
        # Plain tensors are supported by load_state_dict, while Muon updates
        # require DTensors. Distributed tests above cover the actual updates.
        dtype = torch.float32 if concept else torch.bfloat16
        control.state[p]["momentum"] = torch.linspace(0.123456, 0.876543, 64, device="cuda", dtype=dtype).reshape(8, 8)
        control.param_groups[0]["step"] = 3
        checkpoint = control.state_dict()
        key = {"index": 0, "sparse_id": 17, "fqn": "matrix.weight"}[key_kind]
        checkpoint["state"] = {key: checkpoint["state"][0]}
        checkpoint["param_groups"][0]["params"] = [key]
        swapped.load_state_dict(checkpoint)
        assert len(swapped.state) == 1 and next(iter(swapped.state)) is q
        assert swapped.param_groups[0]["step"] == 3
        momentum = swapped.state[q]["momentum"]
        assert momentum.device.type == "cpu" and momentum.is_pinned()
        assert momentum.dtype == dtype
        torch.testing.assert_close(momentum, control.state[p]["momentum"].cpu(), rtol=0, atol=0)


@pytest.mark.gpu
class TestConceptMuonRowRange:
    @pytest.mark.parametrize("rows", [2, 11, 12])
    @pytest.mark.parametrize(
        "shape,placements",
        [
            pytest.param((4,), (Shard(0),), id="fsdp"),
            pytest.param((2, 2), (Replicate(), Shard(0)), id="hsdp"),
            pytest.param((2, 2), (Shard(0), Replicate()), id="reversed"),
            pytest.param((2, 2), (Replicate(), Replicate()), id="replicated"),
        ],
    )
    def test_local_row_range_matches_global_rows(
        self, distributed: None, rows: int, shape: tuple[int, ...], placements: tuple[Placement, ...]
    ) -> None:
        mesh = init_device_mesh("cuda", shape)
        global_rows = torch.arange(rows, device="cuda").reshape(rows, 1).expand(rows, 8).contiguous()
        param = distribute_tensor(global_rows, mesh, placements)
        for start, end in ((0, rows), (max(0, rows - 2), rows)):
            lo, hi = local_row_range(param, start, end)
            actual = torch.zeros_like(param.to_local(), dtype=torch.bool)
            actual[lo:hi] = True
            expected = (param.to_local() >= start) & (param.to_local() < end)
            torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "placements",
        [(Replicate(), Shard(1)), (Shard(0), Shard(0)), (Partial(), Shard(0))],
    )
    def test_rejects_unsupported_layouts(self, distributed: None, placements: tuple[Placement, ...]) -> None:
        mesh = init_device_mesh("cuda", (2, 2))
        param = DTensor.from_local(torch.ones(4, 4, device="cuda"), mesh, placements, run_check=False)
        with pytest.raises(ValueError, match="one row-sharding dimension"):
            local_row_range(param, 1, 3)
