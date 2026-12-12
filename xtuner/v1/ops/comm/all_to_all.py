import torch
from torch.distributed._functional_collectives import all_to_all_single_autograd as _all_to_all_single_autograd
from torch.distributed.device_mesh import DeviceMesh


def ulysses_all_to_all(
    input: torch.Tensor,
    scatter_dim: int,
    gather_dim: int,
    mesh: DeviceMesh,
) -> torch.Tensor:
    """Performs a collective all-to-all operation on a tensor across a device
    mesh.

    This function redistributes data from the scatter dimension to the gather dimension
    across all processes in the device mesh.

    Args:
        input (torch.Tensor): The input tensor to redistribute.
        scatter_dim (int): The dimension along which to scatter the input tensor.
        gather_dim (int): The dimension along which to gather the output tensor.
        mesh (DeviceMesh): The device mesh defining the process group for communication.

    Returns:
        torch.Tensor: The redistributed tensor after the all-to-all operation.

    Note:
        The scatter dimension must be evenly divisible by the group size.
    """
    world_size = mesh.size()
    split_size = input.size(scatter_dim) // world_size
    input_split_sizes = [split_size] * world_size
    output_split_sizes = input_split_sizes

    # Here, only movedim can be used, not transpose. Otherwise, it will lead to
    # a bug "ValueError: Tensors must be contiguous" in torch compile mode.
    # (a bug of torch compile)
    # ``movedim`` itself returns a view, so materialize contiguity after moving
    # the scatter dimension to satisfy functional collectives on newer PyTorch.
    input = input.movedim(scatter_dim, 0).contiguous()

    output = _all_to_all_single_autograd(
        input,
        group=mesh.get_group(),
        input_split_sizes=input_split_sizes,
        output_split_sizes=output_split_sizes,
    )
    output = output.movedim(0, scatter_dim)

    return _reassemble_ulysses_output(output, scatter_dim, gather_dim, world_size)


def _reassemble_ulysses_output(
    output: torch.Tensor, scatter_dim: int, gather_dim: int, world_size: int
) -> torch.Tensor:
    """Move the source-rank axis instead of materializing one slice per rank.

    Equivalent to cat(tensor_split(output, world_size, scatter_dim), gather_dim).
    Keeping the rank axis explicit avoids an unrolled slice_backward graph whose
    fused offsets can exceed int32 for long sequences followed by MLA head trim.
    No collective, numerical reduction, or gradient scaling changes.

    Materialize once before flattening: this preserves cat's fresh storage even
    when the rank permutation is a no-op, without a second copy after flatten.
    """
    scatter_dim %= output.ndim
    gather_dim %= output.ndim
    shard_size = output.size(scatter_dim) // world_size
    return (
        output.unflatten(scatter_dim, (world_size, shard_size))
        .movedim(scatter_dim, gather_dim)
        .clone(memory_format=torch.contiguous_format)
        .flatten(gather_dim, gather_dim + 1)
    )


all_to_all_single_autograd = _all_to_all_single_autograd
