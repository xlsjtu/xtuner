"""Native optimizer parameter groups for LongCat owner tables."""

from math import cos, pi

from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from .embedding import LongCatNgramEmbedding


def configure_ngram_optimizer(model: nn.Module, optimizer: Optimizer) -> None:
    """Split owner tables into AdamW groups while preserving all other
    policies.

    Args:
        model (Module): Model whose table parameters already have their final layout.
        optimizer (Optimizer): Newly constructed native optimizer, before its first step.
    """
    configs = {
        id(module.table.weight): module.config
        for module in model.modules()
        if isinstance(module, LongCatNgramEmbedding)
    }
    if not configs:
        return
    # Current Muon eagerly creates empty entries and shape-derived LR ratios.
    # These are construction metadata, not moments or evidence of an update.
    from xtuner.v1.optim import Muon

    allowed = {"lr_ratio"} if isinstance(optimizer, Muon) else set()
    if any(set(state) - allowed for state in optimizer.state.values()) or any(
        group.get("step", 0) != 0 or "initial_lr" in group or group.get("longcat_table")
        for group in optimizer.param_groups
    ):
        raise ValueError("Configure LongCat groups once, before updates, resume or scheduler construction.")
    groups = []
    for original in optimizer.param_groups:
        names = original.get("param_names")
        if names is not None and len(names) != len(original["params"]):
            raise ValueError("Optimizer param_names must align with params before configuring LongCat")
        ordinary_indices = [
            index for index, parameter in enumerate(original["params"]) if id(parameter) not in configs
        ]
        if ordinary_indices:
            ordinary = {**original, "params": [original["params"][index] for index in ordinary_indices]}
            if names is not None:
                ordinary["param_names"] = [names[index] for index in ordinary_indices]
            groups.append(ordinary)
        for index, parameter in enumerate(original["params"]):
            config = configs.get(id(parameter))
            if config is None:
                continue
            groups.append(
                {
                    **original,
                    "params": [parameter],
                    "algorithm": "adamw",
                    "clip_grad": True,
                    "lr": optimizer.defaults["lr"] * config.table_lr_multiplier,
                    "lr_multiplier": config.table_lr_multiplier,
                    "weight_decay": config.table_weight_decay,
                    "longcat_table": True,
                    "longcat_clip_mode": config.table_grad_clip_mode,
                    **({"param_names": [names[index]]} if names is not None else {}),
                }
            )
    optimizer.param_groups[:] = groups


def scaled_cosine_scheduler(optimizer: Optimizer, steps: int, minimum_lr: float) -> LambdaLR:
    """Preserve relative group LRs through cosine decay, including the minimum.

    Args:
        optimizer (Optimizer): Optimizer whose groups already carry their initial LR.
        steps (int): Number of decay steps following warmup.
        minimum_lr (float): Backbone minimum learning rate.

    Returns:
        LambdaLR: A common multiplier applied to each group's distinct base LR.
    """
    minimum_ratio = minimum_lr / optimizer.defaults["lr"]
    steps = max(1, steps)
    return LambdaLR(
        optimizer,
        lambda step: minimum_ratio + (1 - minimum_ratio) * (1 + cos(pi * min(step, steps) / steps)) / 2,
    )
