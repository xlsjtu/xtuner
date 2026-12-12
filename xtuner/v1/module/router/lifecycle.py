"""Optional router statistics lifecycle, independent of balancing
mathematics."""

from typing import Protocol, runtime_checkable

from torch import nn
from torch.distributed import ProcessGroup


@runtime_checkable
class RouterStepLifecycle(Protocol):
    """A router owns its temporary statistics and persistent bias state."""

    def begin_router_step(self) -> None: ...

    def finish_router_step(self, group: ProcessGroup | None) -> None: ...


def begin_router_step(model: nn.Module) -> None:
    """Start router statistics once before all accumulated microbatches.

    Args:
        model (nn.Module): Model whose router modules own the statistics.
    """
    for module in model.modules():
        if isinstance(module, RouterStepLifecycle):
            module.begin_router_step()


def finish_router_step(model: nn.Module, group: ProcessGroup | None) -> None:
    """Finalize statistics after all backwards using the caller's group.

    Args:
        model (nn.Module): Model whose routers are updated.
        group (ProcessGroup | None): Existing replicated-expert communication group.
    """
    for module in model.modules():
        if isinstance(module, RouterStepLifecycle):
            module.finish_router_step(group)
