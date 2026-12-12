"""Per-parameter q/u/r/w from real optimizer updates, reduced over parameter
shards."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict, Field
from torch.distributed.tensor import DTensor

from .muon import Muon


QUANTITIES = ("update_direction_rms", "optimizer_update_rms", "total_update_rms", "weight_rms")


class OptimizerMetricsConfig(BaseModel):
    """Opt-in optimizer diagnostics; first/final steps are always sampled."""

    model_config = ConfigDict(extra="forbid")
    interval: int = Field(default=1, ge=1)
    chunk_elements: int = Field(default=1_048_576, ge=1)


def _local(value):
    return value.to_local() if isinstance(value, DTensor) else value


def _clean(name):
    return name.replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", "")


def _replicas(parameter):
    world = dist.get_world_size() if dist.is_initialized() else 1
    if not isinstance(parameter, DTensor):
        return world
    replicas = world // parameter.device_mesh.size()
    for dim, placement in enumerate(parameter.placements):
        if placement.is_replicate():
            replicas *= parameter.device_mesh.size(dim)
        elif not placement.is_shard():
            raise ValueError("Optimizer metrics require materialized Shard/Replicate parameters")
    return replicas


def _mean_group(name, config):
    match = re.match(r"layers\.(\d+)\.(.+)", name)
    if match is None:
        return "global/" + name
    layer, role = int(match[1]), match[2]
    encoder = getattr(config, "concept_encoder_layers", 0)
    predictor = getattr(config, "concept_predictor_layers", 0)
    stage = "encoder" if layer < encoder else "predictor" if layer < encoder + predictor else "decoder"
    types = getattr(config, "layers_type", ())
    family = types[layer] if role.startswith("self_attn.") and layer < len(types) else "residual_and_moe"
    return f"{stage}/{family}/{role}"


class OptimizerMetricsRecorder:
    """Observe one real step without changing its optimizer/state/RNG.

    q: LR-free direction (Muon after NS, shape scale and extra scale).
    u: update including actual group LR, excluding WD.
    r: measured post-minus-pre parameter change, including WD and rounding.
    w: pre-update weight RMS. AdamW q/u use bias-corrected post-step moments;
    Muon q/u are tapped directly before and after LR multiplication.
    """

    def __init__(self, model, optimizer, config: OptimizerMetricsConfig, directory: Path | str):
        if not isinstance(optimizer, (Muon, torch.optim.AdamW)):
            raise ValueError("Optimizer metrics support AdamW and native Muon")
        if isinstance(optimizer, Muon) and not optimizer._muon_options[2]:
            raise ValueError("Muon update metrics require fp32_update_scaling=True")
        self.optimizer, self.config = optimizer, config
        self.named = [(_clean(n), p) for n, p in model.named_parameters() if p.requires_grad]
        if len({n for n, _ in self.named}) != len(self.named):
            raise ValueError("Duplicate canonical optimizer parameter names")
        self.groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
        if set(self.groups) != {id(p) for _, p in self.named}:
            raise ValueError("Optimizer groups differ from trainable model parameters")
        self.is_muon = isinstance(optimizer, Muon)
        self.primary = not dist.is_initialized() or dist.get_rank() == 0
        self.entries = []
        for name, parameter in self.named:
            group = self.groups[id(parameter)]
            self.entries.append(
                dict(
                    name=name,
                    shape=list(parameter.shape),
                    numel=parameter.numel(),
                    algorithm=group.get("algorithm", "adamw"),
                    weight_decay=float(group["weight_decay"]),
                    mean_group=_mean_group(name, getattr(model, "config", None)),
                    lr_multiplier=group.get("lr_multiplier", 1.0),
                    muon_extra_scale=group.get("extra_scale_factor") if group.get("algorithm") == "muon" else None,
                )
            )
        self.scalars: dict[str, float] = {}
        self.directions: dict[int, dict[str, torch.Tensor]] = {}
        self.stream = None
        if self.primary:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            metadata = dict(
                schema="optimizer-qrms-v1",
                optimizer=type(optimizer).__name__,
                config=config.model_dump(),
                parameters=self.entries,
                quantities=dict(q=QUANTITIES[0], u=QUANTITIES[1], r=QUANTITIES[2], w=QUANTITIES[3]),
                group_reduction="arithmetic mean of per-parameter RMS, grouped by stage/family/role",
            )
            (directory / "parameters.json").write_text(json.dumps(metadata, indent=2) + "\n")
            self.stream = (directory / "updates.jsonl").open("a", buffering=1)

    def _squared_norm(self, value):
        flat = value.detach().reshape(-1)
        total = torch.zeros((), dtype=torch.float64, device=value.device)
        for chunk in flat.split(self.config.chunk_elements):
            total += torch.linalg.vector_norm(chunk, dtype=torch.float64).square()
        return total

    @torch.no_grad()
    def _observe_muon(self, parameters, values, quantity):
        for parameter, value in zip(parameters, values, strict=True):
            # All-to-all may pad a batch with temporary zero matrices.
            if id(parameter) not in self.groups:
                continue
            target = self.directions.setdefault(id(parameter), {})
            if quantity in target:
                raise RuntimeError("Muon parameter update was observed twice")
            target[quantity] = self._squared_norm(value)

    def _adam_stats(self, parameter, group):
        state = self.optimizer.state[parameter]
        if self.is_muon:
            moment, variance = _local(state["momentum"]), _local(state["variance"])
            step = group["step"]
            # Match native Muon's AdamW scalar precision.
            beta1, beta2 = torch.tensor(group["beta1"]), torch.tensor(group["beta2"])
            bc1, bc2 = 1 - beta1**step, 1 - beta2**step
            epsilon = group["epsilon"]
        else:
            moment = _local(state["exp_avg"])
            variance = _local(state["max_exp_avg_sq"] if group.get("amsgrad") else state["exp_avg_sq"])
            step = float(_local(state["step"]).item())
            beta1, beta2 = group["betas"]
            bc1, bc2 = 1 - beta1**step, 1 - beta2**step
            epsilon = group["eps"]
        q2 = torch.zeros((), device=moment.device, dtype=torch.float64)
        for start in range(0, moment.numel(), self.config.chunk_elements):
            m = moment.reshape(-1)[start : start + self.config.chunk_elements]
            v = variance.reshape(-1)[start : start + self.config.chunk_elements]
            denominator = v.sqrt().div_(math.sqrt(float(bc2))).add_(epsilon)
            direction = m.div(denominator).div_(bc1)
            q2 += self._squared_norm(direction)
        return q2, q2 * float(group["lr"]) ** 2

    @contextmanager
    def update(self, step: int, total_steps: int, grad_norm, skip_threshold=None):
        self.scalars = {}
        sampled = step in (1, total_steps) or step % self.config.interval == 0
        if not sampled:
            yield
            return
        norm = float(grad_norm)
        skipped = not math.isfinite(norm) or (skip_threshold is not None and norm > skip_threshold)
        if skipped:
            yield
            if self.primary:
                self._write(dict(step=step, skipped=True, grad_norm=norm if math.isfinite(norm) else None, metrics={}))
                self.scalars = {"optimizer/skipped_update": 1.0}
            return
        if getattr(self.optimizer, "_update_observer", None) is not None:
            raise RuntimeError("Optimizer already has an update observer")
        self.directions = {}
        with torch.no_grad():
            before = [(_local(p).detach().clone(), p.grad is not None) for _, p in self.named]
        if isinstance(self.optimizer, Muon):
            self.optimizer._update_observer = self._observe_muon
        try:
            yield
            with torch.no_grad():
                self._finish(step, norm, before)
        finally:
            if isinstance(self.optimizer, Muon):
                self.optimizer._update_observer = None
            self.directions = {}

    def _finish(self, step, grad_norm, before):
        rows = []
        for (_, parameter), (old, active) in zip(self.named, before, strict=True):
            group = self.groups[id(parameter)]
            if not active:
                q2 = u2 = old.new_zeros((), dtype=torch.float64)
            elif group.get("algorithm", "adamw") == "muon":
                captured = self.directions[id(parameter)]
                q2, u2 = captured["q"], captured["u"]
            else:
                q2, u2 = self._adam_stats(parameter, group)
            # Difference is formed in FP64 so BF16/FP32 subtraction does not
            # introduce a second rounding beyond the actual parameter update.
            current = _local(parameter).detach().reshape(-1)
            previous = old.reshape(-1)
            r2 = old.new_zeros((), dtype=torch.float64)
            for start in range(0, old.numel(), self.config.chunk_elements):
                delta = (
                    current[start : start + self.config.chunk_elements].double()
                    - previous[start : start + self.config.chunk_elements].double()
                )
                r2 += self._squared_norm(delta)
            rows.append(
                torch.stack((q2, u2, r2, self._squared_norm(old), old.new_tensor(old.numel(), dtype=torch.float64)))
                / _replicas(parameter)
            )
        values = torch.stack(rows)
        if dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
        if not self.primary:
            return
        metrics, means = {}, defaultdict(list)
        for entry, (q2, u2, r2, w2, count) in zip(self.entries, values.cpu().tolist(), strict=True):
            if count != entry["numel"] or count <= 0:
                raise ValueError(f"Optimizer metrics shard count differs for {entry['name']}")
            for quantity, square in zip(QUANTITIES, (q2, u2, r2, w2), strict=True):
                value = math.sqrt(max(square, 0.0) / count)
                metrics[f"{quantity}/{entry['name']}"] = value
                means[(quantity, entry["mean_group"], entry["algorithm"])].append(value)
        self.scalars = {
            f"optimizer/cross_layer_mean_{quantity}/{algorithm}/{role}": math.fsum(values) / len(values)
            for (quantity, role, algorithm), values in means.items()
        }
        self.scalars["optimizer/skipped_update"] = 0.0
        self._write(
            dict(
                step=step,
                skipped=False,
                grad_norm=grad_norm,
                learning_rates=[float(g["lr"]) for g in self.optimizer.param_groups],
                metrics=metrics,
                group_means=self.scalars,
            )
        )

    def _write(self, record):
        assert self.stream is not None
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")

    def pop_scalars(self):
        values, self.scalars = self.scalars, {}
        return values

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
