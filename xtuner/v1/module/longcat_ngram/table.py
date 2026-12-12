"""Owner-routed LongCat tables, adapted from ByteFoundry's n-gram lookup.

The table remains an FP32 Parameter/DTensor so XTuner's optimizer and distributed checkpoint own its complete
lifecycle. FSDP must ignore this already-sharded weight.
"""

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard


if TYPE_CHECKING:
    from xtuner.v1.optim.param_policy import AdamWPolicy


def row_range(rows: int, parts: int, rank: int) -> tuple[int, int]:
    """Return a contiguous interval matching DTensor Shard(0)'s ceil
    chunking."""
    chunk = (rows + parts - 1) // parts
    return min(rank * chunk, rows), min((rank + 1) * chunk, rows)


class _OwnerLookup(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, weight: torch.Tensor, ids: torch.Tensor, rows: int, group: Any, dtype: torch.dtype
    ) -> torch.Tensor:
        parts, rank = dist.get_world_size(group), dist.get_rank(group)
        start, _ = row_range(rows, parts, rank)
        chunk = (rows + parts - 1) // parts
        flat = ids.reshape(-1).long()
        owners = torch.div(flat, chunk, rounding_mode="floor")
        order = torch.argsort(owners, stable=True)
        counts = torch.bincount(owners, minlength=parts)
        received_counts = torch.empty_like(counts)
        dist.all_to_all_single(received_counts, counts, group=group)
        send, recv = torch.stack((counts, received_counts)).cpu().tolist()
        received_ids = flat.new_empty(sum(recv))
        dist.all_to_all_single(received_ids, flat[order].contiguous(), recv, send, group=group)
        local_ids = received_ids - start
        served = weight.index_select(0, local_ids).to(dtype)
        returned = served.new_empty((flat.numel(), weight.shape[1]))
        dist.all_to_all_single(returned, served.contiguous(), send, recv, group=group)
        output = torch.empty_like(returned)
        output.index_copy_(0, order, returned)
        ctx.save_for_backward(order, local_ids)
        ctx.send, ctx.recv, ctx.group = send, recv, group
        ctx.weight_shape = weight.shape
        return output.reshape(*ids.shape, weight.shape[1])

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        order, local_ids = ctx.saved_tensors
        ordered = gradient.reshape(-1, gradient.shape[-1])[order].contiguous()
        received = ordered.new_empty((local_ids.numel(), gradient.shape[-1]))
        dist.all_to_all_single(received, ordered, ctx.recv, ctx.send, group=ctx.group)
        local_grad = torch.zeros(ctx.weight_shape, device=gradient.device, dtype=torch.float32)
        local_grad.index_add_(0, local_ids, received.float())
        return local_grad, None, None, None, None


class NgramTable(nn.Module):
    """FP32 table with explicit row ownership, separate from expert ownership.

    Args:
        rows (int): Total rows across all logical tables.
        width (int): Width of each lookup vector.
    """

    def get_optimizer_param_options(self) -> dict[nn.Parameter, "AdamWPolicy"]:
        """Keep lookup rows on AdamW through the native parameter-policy hook.

        LongCat's optimizer adapter sets the reference LR and clipping policy after construction; projections retain
        their ordinary backbone policy.
        """
        from xtuner.v1.optim.param_policy import AdamWPolicy

        return {self.weight: AdamWPolicy(group="explicit_decay", weight_decay=0.0)}

    def __init__(self, rows: int, width: int, seed: int = 1234, std: float = 0.02) -> None:
        super().__init__()
        self.rows, self.width = rows, width
        self.weight = nn.Parameter(torch.empty(rows, width, dtype=torch.float32))
        self.owner_mesh: DeviceMesh | None = None
        self.cpu_offload = False
        self.seed, self.std = seed, std
        self.padding_rows: tuple[int, ...] = ()

    def init_extra_weights(self) -> set[str]:
        """Initialize locally through XTuner's standard initialization
        protocol."""
        self.initialize(self.seed, self.std, self.padding_rows)
        return {"weight"}

    def shard(self, mesh: DeviceMesh) -> None:
        """Assign global rows before FSDP materialization, without a full-table
        gather.

        Args:
            mesh (DeviceMesh): One-dimensional owner mesh containing all token producers.
        """
        if self.owner_mesh is not None:
            raise RuntimeError("The LongCat table is already sharded.")
        if mesh.ndim != 1:
            raise ValueError("LongCat requires a one-dimensional owner mesh.")
        start, end = row_range(self.rows, mesh.size(), mesh.get_local_rank())
        local = self.weight.detach()[start:end].clone()
        self.weight = nn.Parameter(
            DTensor.from_local(
                local,
                mesh,
                (Shard(0),),
                run_check=False,
                shape=torch.Size((self.rows, self.width)),
                stride=(self.width, 1),
            )
        )
        self.owner_mesh = mesh

    def initialize(self, seed: int, std: float, padding_rows: tuple[int, ...] = ()) -> None:
        """Initialize by global fixed-size blocks, independently of owner
        count.

        Args:
            seed (int): Deterministic table seed.
            std (float): Normal initialization standard deviation.
            padding_rows (tuple): Globally addressed rows to zero.
        """
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        start = (
            0
            if self.owner_mesh is None
            else row_range(self.rows, self.owner_mesh.size(), self.owner_mesh.get_local_rank())[0]
        )
        end = start + weight.shape[0]
        with torch.no_grad():
            for block_start in range(start // 4096 * 4096, end, 4096):
                generator = torch.Generator(device="cpu").manual_seed(seed + block_start // 4096)
                block_end = min(block_start + 4096, self.rows)
                block = torch.randn(block_end - block_start, self.width, generator=generator, device="cpu") * std
                left, right = max(start, block_start), min(end, block_end)
                weight[left - start : right - start].copy_(block[left - block_start : right - block_start])
            for row in padding_rows:
                if start <= row < end:
                    weight[row - start].zero_()

    def forward(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Lookup vectors, accumulating each occurrence's gradient at its
        owner."""
        if self.cpu_offload:
            raise RuntimeError("Use the prefetch handle for a CPU-resident LongCat table.")
        if self.owner_mesh is None:
            return torch.nn.functional.embedding(ids, self.weight).to(dtype)
        assert isinstance(self.weight, DTensor)
        return _OwnerLookup.apply(self.weight.to_local(), ids, self.rows, self.owner_mesh.get_group(), dtype)

    def _apply(self, fn: Any, recurse: bool = True) -> "NgramTable":
        # Protect FP32 master values before a model-wide .bfloat16(), not by casting
        # an already-rounded BF16 weight back to FP32 afterwards.
        def preserve_dtype(tensor: torch.Tensor) -> torch.Tensor:
            probe = fn(torch.empty(0, device=tensor.device, dtype=tensor.dtype))
            if self.cpu_offload:
                return tensor
            if tensor.is_meta and not probe.is_meta:
                return torch.empty_like(tensor, device=probe.device, dtype=torch.float32)
            return tensor.to(device=probe.device, dtype=torch.float32)

        super()._apply(preserve_dtype, recurse=recurse)
        return self
