"""Detached, bounded-memory diagnostics collected from the real training
forward.

No replay, RNG, or autograd hooks. The root forward hook scopes token masks and turns collection off before backward
(including activation recomputation).
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any, Iterator, Protocol, cast

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Replicate
from torch.utils.hooks import RemovableHandle

from .moe_stability import MoEStabilityMetrics


if TYPE_CHECKING:
    from xtuner.v1.module.router.protocol import RouterResults

    from .internal_metrics import InternalMetrics, InternalMetricsConfig


class KdaMetricsModule(Protocol):
    num_heads: int
    head_dim: int
    gate_lower_bound: float | None

    @property
    def A_log(self) -> torch.Tensor: ...

    @property
    def dt_bias(self) -> torch.Tensor: ...

    def _maybe_full(self, value: torch.Tensor) -> torch.Tensor: ...


_ACTIVE: TrainingMetricsRecorder | None = None
_STEP: TrainingMetricsRecorder | None = None


def active_moe_stability() -> MoEStabilityMetrics | None:
    """Return the sampled collector during the original training forward."""
    return _ACTIVE.stability if _ACTIVE is not None else None


def record(module: object, name: str, value: torch.Tensor, *, token_dim: int = 1) -> None:
    if _ACTIVE is not None:
        group = "D" if name.startswith("attention/") else ("F" if name.startswith("kda/") else "C")
        if group not in _ACTIVE.cfg.groups:
            return
        _ACTIVE.activation(module, name, value, token_dim=token_dim)


def record_sigmoid(module: object, name: str, value: torch.Tensor) -> None:
    """Calculate detached gate statistics only on sampled forwards."""
    recorder = _ACTIVE
    if recorder is None or "D" not in recorder.cfg.groups or recorder.mask is None:
        return
    with torch.no_grad():
        mask = recorder.mask.reshape(-1)
        rows = value.detach().reshape(mask.numel(), -1)
        for start in range(0, mask.numel(), 1024):
            chunk = rows[start : start + 1024][mask[start : start + 1024]].float().sigmoid()
            recorder.add(f"{name}/{recorder.names[id(module)]}", chunk)


def record_router(module: object, result: RouterResults) -> None:
    if _ACTIVE is not None and "E" in _ACTIVE.cfg.groups:
        _ACTIVE.router(module, result)


def record_kda(
    module: KdaMetricsModule,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    output_gate: torch.Tensor,
    core: torch.Tensor,
) -> None:
    recorder = _ACTIVE
    if recorder is None or "F" not in recorder.cfg.groups:
        return
    with torch.no_grad():
        for name, value in (
            ("query", q),
            ("key", k),
            ("value", v),
            ("gate_input", gate),
            ("beta_sigmoid", beta),
            ("output_gate", output_gate),
            ("core_output", core),
        ):
            record(module, "kda/" + name, value)
        a = module._maybe_full(module.A_log).detach().float().view(module.num_heads, 1)
        bias = module._maybe_full(module.dt_bias).detach().float().view(module.num_heads, module.head_dim)
        # Gate/decay diagnostics need derived fp32 values, but never a full
        # sequence-sized fp32 copy or retained training activation.
        assert recorder.mask is not None
        valid = recorder.mask.reshape(-1)
        gate_rows = gate.detach().reshape(valid.numel(), module.num_heads, module.head_dim)
        output_rows = output_gate.detach().reshape_as(gate_rows)
        recorder.heads(module, "beta_sigmoid", beta)
        for start in range(0, valid.numel(), 1024):
            mask = valid[start : start + 1024]
            value = gate_rows[start : start + 1024].float() + bias
            decay = (
                -a.exp() * torch.nn.functional.softplus(value)
                if module.gate_lower_bound is None
                else module.gate_lower_bound * torch.sigmoid(a.exp() * value)
            )
            name = recorder.names[id(module)]
            recorder.add(f"kda/output_gate_sigmoid/{name}", output_rows[start : start + 1024][mask].float().sigmoid())
            recorder.add(f"kda/state_decay/{name}", decay[mask])
            recorder.add(f"kda/state_retention/{name}", decay[mask].exp())
            recorder.heads(module, "state_decay", decay, mask=mask)


def record_logits(logits: torch.Tensor, weights: torch.Tensor | None, alpha: float) -> None:
    recorder = _ACTIVE
    if recorder is None or "H" not in recorder.cfg.groups:
        return
    assert weights is not None, "Training logits metrics require calibrated loss weights"
    # Both sequence and vocabulary are chunked; never copy full logits to fp32.
    with torch.no_grad():
        x = logits.detach().reshape(-1, logits.shape[-1])
        w = weights.detach().reshape(-1).float()
        for start in range(0, x.shape[0], 128):
            chunk = x[start : start + 128]
            weight = w[start : start + 128]
            lse = torch.full((len(chunk),), -torch.inf, device=x.device)
            maximum = torch.zeros_like(lse)
            for vs in range(0, x.shape[1], 8192):
                part = chunk[:, vs : vs + 8192].float()
                lse = torch.logaddexp(lse, part.logsumexp(-1))
                maximum = torch.maximum(maximum, part.abs().amax(-1))
            recorder.weighted("logits/logsumexp", lse, weight)
            recorder.weighted("logits/z_loss_raw", lse.square(), weight)
            recorder.weighted("logits/z_loss_scaled", lse.square() * alpha, weight)
            recorder.add("logits/absmax", maximum[weight > 0])


def capture_gradients(model: nn.Module) -> None:
    """Called after model-aware gradient synchronization, before clipping."""
    if _STEP is not None and "B" in _STEP.cfg.groups:
        _STEP.parameters(model, gradients=True)


class TrainingMetricsRecorder:
    def __init__(self, cfg: InternalMetricsConfig, model: nn.Module):
        self.cfg, self.model = cfg, model
        self._closed = False
        self.stability: MoEStabilityMetrics | None = None
        self._parameter_only = not set(cfg.groups).difference(("A", "B"))
        if not self._parameter_only and any(
            hasattr(module, "concept_chunk_merger") or hasattr(module, "concept_quantizer")
            for module in model.modules()
        ):
            raise ValueError(
                "NCP training diagnostics support parameter groups A/B only; tower-specific activation masks are required"
            )
        self.names = {id(m): self.clean(n) for n, m in model.named_modules()}
        self.rows: dict[str, torch.Tensor] = {}
        self.loads: dict[str, torch.Tensor] = {}
        self.mask: torch.Tensor | None = None
        self.enabled = False
        self.hooks: list[RemovableHandle] = []
        self.ngram = None
        if cfg.ngram_metrics_interval:
            from .ngram_metrics import NgramMetrics

            self.ngram = NgramMetrics(model, cfg.ngram_metrics_interval)
        self.hooks.append(model.register_forward_pre_hook(self._enter, with_kwargs=True))
        self.hooks.append(model.register_forward_hook(self._leave, with_kwargs=True, always_call=True))
        from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEGate
        from xtuner.v1.module.rms_norm import RMSNorm
        from xtuner.v1.ops.gated_deltanet.fused_rms_norm_gated import FusedRMSNormGated

        for name, module in model.named_modules():
            if isinstance(module, (RMSNorm, FusedRMSNormGated)):
                self.hooks.append(module.register_forward_hook(self._norm_hook))
                if name.endswith(("input_layernorm", "post_attention_layernorm")):
                    self.hooks.append(module.register_forward_pre_hook(self._residual_hook))
            elif isinstance(module, torch.nn.Embedding):
                self.hooks.append(module.register_forward_hook(self._embedding_hook))
            elif isinstance(module, MoEGate):
                self.hooks.append(module.register_forward_hook(self._router_hook))
            elif name.endswith("self_attn"):
                self.hooks.append(module.register_forward_hook(self._attention_hook))

    @staticmethod
    def clean(name: str) -> str:
        return name.replace("._checkpoint_wrapped_module", "").replace("._orig_mod", "")

    def begin_step(self, step: int, last: int) -> None:
        global _STEP
        if self._closed:
            raise RuntimeError("Training metrics recorder is closed")
        if _STEP is not None:
            raise RuntimeError("A metrics step is already active")
        if self.ngram is not None:
            self.ngram.begin_step(step)
        interval = self.cfg.internal_metrics_interval
        self.enabled = bool(interval and (step == 1 or step == last or step % interval == 0))
        if self.enabled:
            _STEP = self
            if self.cfg.monitor_moe_stability:
                cfg = cast(Any, self.model.config)
                self.stability = MoEStabilityMetrics(
                    cfg.num_hidden_layers, cfg.n_routed_experts, next(self.model.parameters()).device
                )
            self.parameters(self.model)

    @contextlib.contextmanager
    def step(self, step: int, last: int) -> Iterator[None]:
        """Scope sampling and release all detached rows after success or
        failure."""
        try:
            self.begin_step(step, last)
            yield
        finally:
            self.end_step()

    def end_step(self) -> None:
        global _STEP, _ACTIVE
        if _STEP is self:
            _STEP = None
        if _ACTIVE is self:
            _ACTIVE = None
        self.enabled = False
        self.mask = None
        self.stability = None
        self.rows.clear()
        self.loads.clear()
        if self.ngram is not None:
            self.ngram.end_step()

    def execution_context(self, *, compiled: bool) -> contextlib.AbstractContextManager:
        """Sample the real update eagerly; retain compiled execution on other
        steps."""
        if compiled and (self.enabled or (self.ngram is not None and self.ngram.enabled)):
            stance = getattr(torch.compiler, "set_stance", None)
            if stance is None:
                raise ValueError(
                    "Compiled training diagnostics require torch.compiler.set_stance; select eager execution"
                )
            return stance("force_eager")
        return contextlib.nullcontext()

    def _enter(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        global _ACTIVE
        if not self.enabled or not module.training:
            return
        if self._parameter_only:
            if self.stability is not None:
                _ACTIVE = self
            return
        ctx = kwargs.get("loss_ctx", args[1] if len(args) > 1 else None)
        if isinstance(kwargs.get("seq_ctx", args[0] if args else None), list):
            raise ValueError("Training activation diagnostics require intra_layer_micro_batch=1")
        if isinstance(ctx, dict):
            ctx = ctx.get("lm")
        if ctx is None or not hasattr(ctx, "loss_kwargs") or not hasattr(ctx.loss_kwargs, "shifted_labels"):
            raise ValueError("Training metrics require a language-model CE loss context")
        self.mask = ctx.loss_kwargs.shifted_labels != ctx.loss_cfg.ignore_idx
        seq_ctx = kwargs.get("seq_ctx", args[0] if args else None)
        if seq_ctx is not None and hasattr(seq_ctx, "mask"):
            if seq_ctx.mask.shape != self.mask.shape:
                raise ValueError("Training metrics require matching sequence and label masks")
            self.mask = self.mask & seq_ctx.mask.bool()
        _ACTIVE = self

    def _leave(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
        global _ACTIVE
        _ACTIVE = None
        self.mask = None

    def _norm_hook(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
        group = "F" if self.names[id(module)].endswith("o_norm") else "C"
        if group in self.cfg.groups:
            record(
                module,
                "kda/output_norm" if group == "F" else "activation/output",
                output[0] if isinstance(output, tuple) else output,
            )

    def _residual_hook(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        if "C" in self.cfg.groups:
            record(module, "activation/residual_input", args[0])

    def _embedding_hook(self, module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> None:
        if "C" in self.cfg.groups:
            record(module, "activation/output", output)

    def _router_hook(self, module: nn.Module, args: tuple[Any, ...], output: RouterResults) -> None:
        record_router(module, output)

    def _attention_hook(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
        if "C" in self.cfg.groups and isinstance(output, dict):
            record(module, "activation/output", output["projected_output"])

    @torch.no_grad()
    def activation(self, module: object, name: str, value: torch.Tensor, *, token_dim: int = 1) -> None:
        if self.mask is None:
            return
        x = value.detach()
        mask = self.mask.reshape(-1)
        if token_dim != 1:
            x = x.movedim(token_dim, 1)
        # Accept [B,S,...] and router-like [B*S,...]. No silent broadcasting.
        if x.ndim >= 2 and x.shape[0] == self.mask.shape[0] and x.shape[1] == self.mask.shape[1]:
            x = x.reshape(mask.numel(), -1)
        elif x.shape[0] == mask.numel():
            x = x.reshape(mask.numel(), -1)
        else:
            raise ValueError(f"Metric token layout mismatch: {name}: {x.shape}, mask {self.mask.shape}")
        for start in range(0, mask.numel(), 1024):
            self.add(f"{name}/{self.names[id(module)]}", x[start : start + 1024][mask[start : start + 1024]])

    @torch.no_grad()
    def add(self, key: str, values: torch.Tensor, replication: int = 1) -> None:
        x = values.detach().reshape(-1)
        row = torch.zeros(7, device=x.device, dtype=torch.float64)
        row[5], row[6] = torch.inf, -torch.inf
        for start in range(0, x.numel(), 4194304):
            value = x[start : start + 4194304].float()
            finite = torch.isfinite(value)
            safe = torch.where(finite, value, 0)
            row[0] += finite.sum()
            row[1] += safe.sum(dtype=torch.float64)
            row[2] += safe.double().square().sum()
            row[3] += safe.abs().sum(dtype=torch.float64)
            row[4] += (~finite).sum()
            row[5] = torch.minimum(row[5], value.masked_fill(~finite, torch.inf).amin())
            row[6] = torch.maximum(row[6], value.masked_fill(~finite, -torch.inf).amax())
        row[:5] /= replication
        self._merge(key, row)

    @torch.no_grad()
    def heads(
        self,
        module: KdaMetricsModule,
        name: str,
        value: torch.Tensor,
        *,
        parameter: bool = False,
        mask: torch.Tensor | None = None,
    ) -> None:
        value = value.detach()
        if parameter:
            x = value.reshape(1, module.num_heads, -1)
            mask = torch.ones(1, device=value.device, dtype=torch.bool)
        else:
            if mask is None:
                assert self.mask is not None
                mask = self.mask.reshape(-1)
            x = value.reshape(mask.numel(), module.num_heads, -1)
        rows = torch.zeros((module.num_heads, 7), device=value.device, dtype=torch.float64)
        rows[:, 5], rows[:, 6] = torch.inf, -torch.inf
        for start in range(0, x.shape[0], 1024):
            chunk = x[start : start + 1024][mask[start : start + 1024]].float()
            if not chunk.numel():
                continue
            finite = torch.isfinite(chunk)
            safe = torch.where(finite, chunk, 0)
            dims = (0, 2)
            rows[:, 0] += finite.sum(dims)
            rows[:, 1] += safe.sum(dims, dtype=torch.float64)
            rows[:, 2] += safe.double().square().sum(dims)
            rows[:, 3] += safe.abs().sum(dims, dtype=torch.float64)
            rows[:, 4] += (~finite).sum(dims)
            rows[:, 5] = torch.minimum(rows[:, 5], chunk.masked_fill(~finite, torch.inf).amin(dims))
            rows[:, 6] = torch.maximum(rows[:, 6], chunk.masked_fill(~finite, -torch.inf).amax(dims))
        if parameter and dist.is_initialized():
            rows[:, :5] /= dist.get_world_size()
        prefix = f"kda/{self.names[id(module)]}/{name}" if parameter else f"kda/{name}"
        for head in range(module.num_heads):
            key = f"{prefix}/head_{head:02d}"
            if not parameter:
                key += f"/{self.names[id(module)]}"
            self._merge(key, rows[head].clone())

    def _merge(self, key: str, row: torch.Tensor) -> None:
        if key not in self.rows:
            self.rows[key] = row
        else:
            self.rows[key][:5] += row[:5]
            self.rows[key][5] = torch.minimum(self.rows[key][5], row[5])
            self.rows[key][6] = torch.maximum(self.rows[key][6], row[6])

    def weighted(self, key: str, value: torch.Tensor, weight: torch.Tensor) -> None:
        finite = torch.isfinite(value)
        safe = torch.where(finite, value, 0)
        row = torch.zeros(7, device=value.device, dtype=torch.float64)
        row[0] = (weight * finite).sum(dtype=torch.float64)
        row[1] = (weight * safe).sum(dtype=torch.float64)
        row[4] = ((weight > 0) & ~finite).sum()
        row[5], row[6] = torch.inf, -torch.inf
        self._merge(key, row)

    @torch.no_grad()
    def parameters(self, model: nn.Module, gradients: bool = False) -> None:
        norm_ids = {
            id(m.weight)
            for m in model.modules()
            if (getattr(m, "zero_centered", False) or getattr(m, "_type", None) == "zero_centered")
            and getattr(m, "weight", None) is not None
        }
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            name = self.clean(name)
            norm = id(param) in norm_ids
            if ("B" not in self.cfg.groups) and not (norm and "A" in self.cfg.groups):
                continue
            tensor = param.grad if gradients else param
            if tensor is None:
                tensor = torch.empty(0, device=param.device)
            replication = 1
            if isinstance(tensor, DTensor):
                for dim, placement in enumerate(tensor.placements):
                    if isinstance(placement, Replicate):
                        replication *= tensor.device_mesh.size(dim)
                tensor = tensor.to_local()
            elif dist.is_initialized():
                replication = dist.get_world_size()
            if "B" in self.cfg.groups:
                self.add(f"{'grad' if gradients else 'param'}/{name}", tensor, replication)
            if norm and not gradients and "A" in self.cfg.groups:
                self.add(f"norm_gamma/{name}", tensor, replication)
                self.add(f"norm_gain/{name}", tensor.detach().float() + 1, replication)

        if not gradients and "F" in self.cfg.groups:
            for module in model.modules():
                if hasattr(module, "num_heads") and hasattr(module, "_maybe_full") and hasattr(module, "A_log"):
                    kda = cast(KdaMetricsModule, module)
                    self.heads(kda, "A_log", kda._maybe_full(kda.A_log), parameter=True)
                    self.heads(kda, "dt_bias", kda._maybe_full(kda.dt_bias), parameter=True)

    @torch.no_grad()
    def router(self, module: object, result: RouterResults) -> None:
        if self.mask is None:
            return
        self.activation(module, "router/logits", result["logits"])
        mask = self.mask.reshape(-1)
        weights = result["router_weights"].detach()
        ids = result["topk_ids"].detach()
        counts = torch.zeros(weights.shape[-1], device=weights.device, dtype=torch.float64)
        for start in range(0, mask.numel(), 1024):
            valid = mask[start : start + 1024]
            probs = weights[start : start + 1024][valid].float()
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-30)
            entropy = -(probs * probs.clamp_min(1e-30).log()).sum(-1) / max(math.log(probs.shape[-1]), 1e-30)
            self.add(f"router/entropy/{self.names[id(module)]}", entropy)
            counts += torch.bincount(ids[start : start + 1024][valid].long().flatten(), minlength=len(counts))
        key = self.names[id(module)]
        if key not in self.loads:
            self.loads[key] = counts
        else:
            self.loads[key] += counts

    @torch.no_grad()
    def pop_metrics(self, data_batches: object = None) -> InternalMetrics:
        global _STEP, _ACTIVE
        ngram_metrics = self.ngram.finish() if self.ngram is not None else {}
        metrics: InternalMetrics = {"engram": ngram_metrics} if ngram_metrics else {}
        if not self.enabled:
            return metrics
        _STEP = _ACTIVE = None
        self.enabled = False
        result = self.stability.finish() if self.stability is not None else {}
        # Union supports ranks with empty input or conditionally unused parameters.
        keys = sorted(self.rows)
        if dist.is_initialized():
            gathered: list[list[str]] = [[] for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered, keys)
            keys = sorted({key for rank_keys in gathered for key in rank_keys})
        device = next(self.model.parameters()).device
        neutral = torch.tensor([0, 0, 0, 0, 0, torch.inf, -torch.inf], device=device, dtype=torch.float64)
        if keys:
            rows = torch.stack([self.rows.get(k, neutral) for k in keys])
            if dist.is_initialized():
                sums, mins, maxs = rows[:, :5].contiguous(), rows[:, 5].contiguous(), rows[:, 6].contiguous()
                dist.all_reduce(sums)
                dist.all_reduce(mins, op=dist.ReduceOp.MIN)
                dist.all_reduce(maxs, op=dist.ReduceOp.MAX)
                rows = torch.cat((sums, mins[:, None], maxs[:, None]), 1)
            for key, (n, total, sq, l1, nonfinite, low, high) in zip(keys, rows.cpu().tolist()):
                result[f"{key}/nonfinite_count"] = nonfinite
                if n:
                    if key.startswith("logits/") and key != "logits/absmax":
                        result[f"{key}/mean"] = total / n
                    else:
                        stats = dict(
                            min=low,
                            max=high,
                            mean=total / n,
                            rms=math.sqrt(sq / n),
                            l1=l1 / n,
                            absmax=max(abs(low), abs(high)),
                            norm=math.sqrt(sq),
                        )
                        result.update({f"{key}/{s}": stats[s] for s in self.cfg.stats})
        violations: list[tuple[float, float]] = []
        load_shapes = {key: len(value) for key, value in self.loads.items()}
        if dist.is_initialized():
            gathered_shapes: list[dict[str, int]] = [{} for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered_shapes, load_shapes)
            load_shapes = {key: size for rank_shapes in gathered_shapes for key, size in rank_shapes.items()}
        for key, size in sorted(load_shapes.items()):
            counts = self.loads.get(key, torch.zeros(size, device=device, dtype=torch.float64))
            if dist.is_initialized():
                dist.all_reduce(counts)
            values = counts.cpu().tolist()
            total = sum(values)
            if total:
                relative = [len(values) * c / total for c in values]
                lo, hi = min(relative) - 1, max(relative) - 1
                result[f"router/{key}/min_vio"], result[f"router/{key}/max_vio"] = lo, hi
                violations.append((lo, hi))
                for i, (count, load) in enumerate(zip(values, relative)):
                    prefix = f"router/{key}/expert_{i:03d}"
                    result.update(
                        {
                            prefix + "/count": count,
                            prefix + "/fraction": count / total,
                            prefix + "/relative_load": load,
                        }
                    )
        if violations:
            result["router/min_vio"] = min(v[0] for v in violations)
            result["router/max_vio"] = max(v[1] for v in violations)
        self.rows.clear()
        self.loads.clear()
        metrics["internal"] = result
        return metrics

    def close(self) -> None:
        global _STEP, _ACTIVE
        if _STEP is self:
            _STEP = None
        if _ACTIVE is self:
            _ACTIVE = None
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        if self.ngram is not None:
            self.ngram.close()
        self.end_step()
        self._closed = True
