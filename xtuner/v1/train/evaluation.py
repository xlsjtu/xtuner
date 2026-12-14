"""Token-weighted held-out evaluation for native data-parallel trainers."""

import contextlib
import json
import math
from typing import TYPE_CHECKING, Sized

import torch
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.utils.device import get_device
from xtuner.v1.utils.rng import capture_rng_state, restore_rng_state


if TYPE_CHECKING:
    from .trainer import Trainer


class EvaluationConfig(BaseModel):
    """Evaluate all held-out rows at an interval and at the final update.

    Rows must divide the data-parallel world size; dataset padding must have ignored labels. One source row per rank
    preserves token-weighted CE even when ranks have different numbers of supervised targets.
    """

    model_config = ConfigDict(extra="forbid")
    dataloader_cfg: DataloaderConfig
    interval: int | None = Field(default=1000, gt=0)
    steps: tuple[PositiveInt, ...] = ()
    expected_tokens: int | None = Field(default=None, gt=0)

    def is_due(self, step: int, total_step: int) -> bool:
        return step == total_step or step in self.steps or (self.interval is not None and step % self.interval == 0)

    @model_validator(mode="after")
    def _validate_loader(self):
        if self.dataloader_cfg.pack_level != "none" or self.dataloader_cfg.group_by_length:
            raise ValueError("Evaluation requires pack_level='none' and group_by_length=False")
        return self


@torch.no_grad()
def evaluate(trainer: "Trainer", config: EvaluationConfig) -> dict[str, int | float]:
    """Measure global CE without advancing training RNG or module modes."""
    model = trainer._engine.model
    if trainer.loss_cfg.loss_reduction != "token":
        raise ValueError("Held-out token CE requires loss_reduction='token'")
    if (
        trainer.data_mesh["dp"].size() != trainer.world_size
        or getattr(model.config, "ep_size", 1) != 1
        or getattr(model.config, "expert_tp_size", 1) != 1
    ):
        raise ValueError("Held-out evaluation currently requires data parallelism only (TP/SP/EP=1)")
    modes = [(module, module.training) for module in model.modules()]
    state = capture_rng_state()
    weighted_ce = 0.0
    tokens = 0
    try:
        # Building/iterating a DataLoader consumes RNG, so include it in the guard.
        loader_cfg = config.dataloader_cfg.model_copy(update={"shuffle": False, "round_up": False})
        loader = loader_cfg.build(
            trainer.tokenizer,
            trainer.data_mesh["dp"],
            global_batch_size=trainer.world_size,
            micro_batch_size=1,
            seed=trainer._seed,
            shuffle=False,
        )
        if not isinstance(loader.dataset, Sized) or len(loader.dataset) % trainer.world_size:
            raise ValueError("Validation rows must divide the DP size; use ignored labels for padding rows")
        samples = len(loader.dataset)
        model.eval()
        evaluation_context = (
            torch.compiler.set_stance("force_eager") if model.compile_cfg else contextlib.nullcontext()
        )
        with evaluation_context:
            for batch in loader:
                local_tokens = sum(
                    int((item["shifted_labels"] != trainer.loss_cfg.ignore_idx).sum()) for item in batch
                )
                count = torch.tensor(local_tokens, device=get_device(), dtype=torch.int64)
                if dist.is_initialized():
                    dist.all_reduce(count)
                global_tokens = int(count.item())
                if global_tokens == 0:
                    continue
                item = trainer._prepare_model_input(batch)[0]
                output = model(seq_ctx=item["seq_ctx"], loss_ctx=item["loss_ctx"])
                extra = output["extra_info"]
                if "reduced_ce_loss" in extra:
                    ce = float(extra["reduced_ce_loss"].float().sum().item())
                elif trainer.loss_cfg.logits_z_loss_alpha == 0:
                    # Composite models may add VQ/HLM terms to output.loss.
                    # The LM head keeps its local pure CE separately.
                    reduced_ce = extra["local_base_loss"].detach().float().sum().clone()
                    if dist.is_initialized():
                        dist.all_reduce(reduced_ce)
                    ce = float(reduced_ce.item())
                else:
                    raise ValueError("Evaluation requires separately reported CE when logits z-loss is enabled")
                if not math.isfinite(ce):
                    raise FloatingPointError("Nonfinite validation CE")
                # Native loss contexts already globally normalize/reduce CE.
                # Do not average rank means or reduce this CE a second time.
                weighted_ce += ce * global_tokens
                tokens += global_tokens
    finally:
        for module, mode in modes:
            module.training = mode
        restore_rng_state(state)
    if tokens == 0:
        raise ValueError("Validation has no supervised targets")
    if config.expected_tokens is not None and tokens != config.expected_tokens:
        raise ValueError(f"Validation coverage mismatch: {tokens} != {config.expected_tokens}")
    result = {"step": trainer.cur_step, "token_ce": weighted_ce / tokens, "tokens": tokens, "samples": samples}
    if trainer.rank == 0:
        folder = trainer.exp_dir / "evaluations"
        folder.mkdir(exist_ok=True)
        path = folder / f"step_{trainer.cur_step:09d}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(path)
        trainer._exp_tracker.add_scalars(
            tag_scalar_dict={"eval/token_ce": result["token_ce"], "eval/tokens": tokens},
            global_step=trainer.cur_step,
        )
        trainer.logger.info(f"Validation: {result}")
    return result
