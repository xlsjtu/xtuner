"""Gated Residual (GR) for dense Qwen models."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from xtuner.v1.optim.param_policy import AdamWPolicy
from xtuner.v1.utils import init_params


@dataclass(frozen=True)
class _GRFunctions:
    read_full: Callable
    read_only: Callable
    read_cached_flat: Callable
    read_cached_scales: Callable
    write_cached: Callable
    write_scales: Callable
    write_recompute: Callable


_CompiledGR = _GRFunctions
_GR_COMPILED_CACHE: dict[tuple[int, int, float, str, bool], _CompiledGR] = {}


@dataclass(frozen=True)
class GRConfig:
    """Configuration shared by all GR blocks in one dense stack."""

    num_branches: int = 4
    eps: float = 1e-6
    init_std: float = 0.02
    compile_route: bool = False
    allow_eager_fallback: bool = True
    checkpoint_route: bool = True
    checkpoint_write: bool = True
    checkpoint_cache_flat: bool = False
    checkpoint_cache_scales: bool = False
    compile_mode: str = "default"
    fused_read: bool = False

    def __post_init__(self) -> None:
        if self.compile_mode not in ("default", "max-autotune-no-cudagraphs"):
            raise ValueError("Unsupported GR compile_mode: " + self.compile_mode)
        if self.num_branches < 1 or self.eps <= 0 or self.init_std <= 0:
            raise ValueError("GR requires positive branch count, normalization epsilon and initialization scale")
        if self.checkpoint_cache_flat and self.checkpoint_cache_scales:
            raise ValueError("checkpoint_cache_flat and checkpoint_cache_scales are mutually exclusive")


@dataclass
class GRContext:
    """Route context retained between one read and its matching write."""

    flat: Tensor | None = None
    scales: Tensor | None = None
    source: Tensor | None = None
    skip: Tensor | None = None


def _normalize_branches(
    branches: Tensor,
    branch_norm: Tensor,
    *,
    num_branches: int,
    eps: float,
    tile_read_gain: bool = False,
) -> tuple[Tensor, Tensor]:
    inv_rms = torch.rsqrt(branches.float().square().mean(dim=-1, keepdim=True) + eps)
    unit = branches.float() * inv_rms
    gain = branch_norm + 1.0
    if (
        tile_read_gain
        and branches.ndim == 4
        and branches.shape[0] == 1
        and branches.shape[1] in (8192, 16384, 32768, 65536)
        and branches.shape[2:] == (4, 2048)
        and branches.dtype == torch.bfloat16
        and branch_norm.dtype in (torch.bfloat16, torch.float32)
    ):
        # Broadcast across token tiles first, then across the 128 tokens in each
        # tile. Autograd reduces dGain within each tile before summing the tiles.
        # Promote after the native-dtype +1 so partial sums stay in FP32.
        tiled = unit.unflatten(1, (-1, 128))
        tile_gain = gain.float().expand(tiled.shape[1], -1, -1).unsqueeze(1)
        normalized = (tiled * tile_gain).flatten(1, 2).to(branches.dtype)
    else:
        normalized = (unit * gain).to(branches.dtype)
    flat = normalized.reshape(*normalized.shape[:-2], num_branches * branches.shape[-1])
    return normalized, flat


def _make_gr_functions(
    hidden_size: int, num_branches: int, eps: float, *, tile_read_gain: bool = False
) -> _CompiledGR:
    """Create closures with equivalent GR tensor operations."""

    def read_full(
        branches: Tensor, branch_norm: Tensor, read_down: Tensor, read_up: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        normalized, flat = _normalize_branches(
            branches, branch_norm, num_branches=num_branches, eps=eps, tile_read_gain=tile_read_gain
        )
        route_hidden = F.silu(F.linear(flat, read_down) / num_branches)
        gates = torch.sigmoid(F.linear(route_hidden, read_up)).reshape(
            *normalized.shape[:-2], 1, num_branches, hidden_size
        )
        values = (gates * normalized.unsqueeze(-3)).sum(dim=-2) / num_branches
        return values[..., 0, :], normalized, flat

    def read_only(branches: Tensor, branch_norm: Tensor, read_down: Tensor, read_up: Tensor) -> Tensor:
        return read_full(branches, branch_norm, read_down, read_up)[0]

    def read_cached_flat(
        branches: Tensor, branch_norm: Tensor, read_down: Tensor, read_up: Tensor
    ) -> tuple[Tensor, Tensor]:
        values, _, flat = read_full(branches, branch_norm, read_down, read_up)
        return values, flat

    def read_cached_scales(
        branches: Tensor,
        branch_norm: Tensor,
        read_down: Tensor,
        read_up: Tensor,
        write_weight: Tensor,
    ) -> tuple[Tensor, Tensor]:
        values, _, flat = read_full(branches, branch_norm, read_down, read_up)
        scales = 2.0 * torch.sigmoid(F.linear(flat, write_weight) / num_branches)
        return values, scales

    def write_cached(
        branches: Tensor,
        layer_output: Tensor,
        flat: Tensor,
        write_weight: Tensor,
    ) -> Tensor:
        scales = 2.0 * torch.sigmoid(F.linear(flat, write_weight) / num_branches)
        return branches + scales.unsqueeze(-1) * layer_output.unsqueeze(-2)

    def write_scales(
        branches: Tensor,
        layer_output: Tensor,
        scales: Tensor,
    ) -> Tensor:
        return branches + scales.unsqueeze(-1) * layer_output.unsqueeze(-2)

    def write_recompute(
        branches: Tensor,
        layer_output: Tensor,
        branch_norm: Tensor,
        write_weight: Tensor,
    ) -> Tensor:
        _, flat = _normalize_branches(branches, branch_norm, num_branches=num_branches, eps=eps)
        return write_cached(branches, layer_output, flat, write_weight)

    return _GRFunctions(
        read_full=read_full,
        read_only=read_only,
        read_cached_flat=read_cached_flat,
        read_cached_scales=read_cached_scales,
        write_cached=write_cached,
        write_scales=write_scales,
        write_recompute=write_recompute,
    )


def _configure_dynamo_cache() -> None:
    try:
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 64)
        # ``recompute_limit`` was removed in newer PyTorch configurations.
        # Cache-size limiting alone is sufficient for GR's static graph keys.
    except Exception:
        # Compilation is optional; eager GR remains usable on older torch builds.
        pass


def _get_functions(
    hidden_size: int,
    num_branches: int,
    eps: float,
    compile_route: bool,
    compile_mode: str = "default",
) -> _CompiledGR:
    if not compile_route:
        return _make_gr_functions(hidden_size, num_branches, eps)

    tile_read_gain = os.environ.get("XTUNER_GR_TILE_READ_GAIN") == "1"

    key = (int(hidden_size), int(num_branches), float(eps), compile_mode, tile_read_gain)
    cached = _GR_COMPILED_CACHE.get(key)
    if cached is not None:
        return cached

    eager = _make_gr_functions(hidden_size, num_branches, eps, tile_read_gain=tile_read_gain)
    _configure_dynamo_cache()

    def compile_fn(fn: Callable) -> Callable:
        # These pure tensor functions must stay in one graph so the FP32
        # normalization intermediates can be fused instead of materialized.
        if compile_mode == "default":
            return torch.compile(fn, fullgraph=True, dynamic=False)
        return torch.compile(fn, fullgraph=True, dynamic=False, mode=compile_mode)

    cached = _GRFunctions(
        read_full=compile_fn(eager.read_full),
        read_only=compile_fn(eager.read_only),
        read_cached_flat=compile_fn(eager.read_cached_flat),
        read_cached_scales=compile_fn(eager.read_cached_scales),
        write_cached=compile_fn(eager.write_cached),
        write_scales=compile_fn(eager.write_scales),
        write_recompute=compile_fn(eager.write_recompute),
    )
    _GR_COMPILED_CACHE[key] = cached
    return cached


class GatedResidualBlock(nn.Module):
    """One attention or MLP GR controller.

    ``use_combine=False`` constructs the final read-only mixer and therefore
    has no write gate.
    """

    def __init__(
        self,
        hidden_size: int,
        config: GRConfig,
        *,
        use_combine: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_branches = int(config.num_branches)
        self.eps = float(config.eps)
        self.init_std = float(config.init_std)
        self.compile_route = bool(config.compile_route)
        self.compile_mode = config.compile_mode
        self.fused_read = config.fused_read
        self.allow_eager_fallback = bool(config.allow_eager_fallback)
        self.checkpoint_route = bool(config.checkpoint_route)
        self.checkpoint_write = bool(config.checkpoint_write)
        self.checkpoint_cache_flat = bool(config.checkpoint_cache_flat)
        self.checkpoint_cache_scales = bool(config.checkpoint_cache_scales)
        self.controller = max(self.hidden_size // 8, 1)
        self._compile_failed = False

        # Effective gain is 1 + gamma.  Zero initialization makes the initial
        # normalized branch independent of this learnable gain.
        self.norm = nn.Parameter(torch.zeros(self.num_branches, self.hidden_size))
        self.norm.use_muon = False  # type: ignore[attr-defined]
        self.norm._no_weight_decay = True  # type: ignore[attr-defined]
        self.down = nn.Linear(self.num_branches * self.hidden_size, self.controller, bias=False)
        self.up = nn.Linear(self.controller, self.num_branches * self.hidden_size, bias=False)
        self.write_gate = (
            nn.Linear(
                self.num_branches * self.hidden_size,
                self.num_branches,
                bias=False,
            )
            if use_combine
            else None
        )
        for module in (self.down, self.up, self.write_gate):
            if module is not None:
                module.weight.use_muon = False  # type: ignore[attr-defined]
        self.reset_parameters()
        if self.compile_route:
            # Populate the compiled-function cache before the outer decoder
            # fullgraph is traced. Lazy initialization inside a compiled forward
            # makes Dynamo inspect the closure container.
            self._functions()

    @property
    def use_combine(self) -> bool:
        return self.write_gate is not None

    def get_optimizer_param_options(self) -> dict[nn.Parameter, AdamWPolicy]:
        """Declare GR's AdamW policy using live parameters, including after
        FSDP.

        Returns:
            dict[nn.Parameter, AdamWPolicy]: Live parameter policies with explicit group selection.
        """
        return {
            parameter: AdamWPolicy(group="explicit_decay", weight_decay=0.0)
            if parameter is self.norm
            else AdamWPolicy(group="default")
            for parameter in self.parameters()
        }

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.norm)
        for module in (self.down, self.up, self.write_gate):
            if module is not None:
                nn.init.normal_(module.weight, mean=0.0, std=self.init_std)

    @torch.no_grad()
    def init_extra_weights(self) -> set[str]:
        """Initialize GR parameters and report them to the model
        initializer."""

        init_params(self.norm, nn.init.zeros_)
        initialized = {"norm"}
        for name in ("down", "up", "write_gate"):
            module = getattr(self, name)
            if module is not None:
                init_params(
                    module.weight,
                    lambda weight: nn.init.normal_(weight, mean=0.0, std=self.init_std),
                )
                initialized.add(f"{name}.weight")
        return initialized

    def _functions(self) -> _CompiledGR:
        try:
            return _get_functions(
                self.hidden_size,
                self.num_branches,
                self.eps,
                self.compile_route and not self._compile_failed,
                self.compile_mode,
            )
        except Exception as exc:
            if not self.allow_eager_fallback:
                raise
            self._compile_failed = True
            warnings.warn(
                f"GR compiled route initialization failed; using eager route: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return _make_gr_functions(self.hidden_size, self.num_branches, self.eps)

    def read(
        self,
        branches: Tensor,
        write_weight: Tensor | None = None,
    ) -> tuple[Tensor, GRContext]:
        """Read one sub-layer input from all residual branches."""

        context = GRContext()
        if write_weight is None and self.write_gate is not None:
            write_weight = self.write_gate.weight
        try:
            if (
                self.fused_read
                and not self._compile_failed
                and not self.checkpoint_cache_flat
                and (self.write_gate is None or self.checkpoint_cache_scales)
                and branches.is_cuda
                and not torch.is_autocast_enabled()
                and branches.dtype in (torch.bfloat16, torch.float32)
                and branches.is_contiguous()
                and branches.numel() > 0
                and self.num_branches == 4
                and self.hidden_size <= 4096
            ):
                from .gr_read import FusedGRRead

                context.source = branches
                values, context.scales, context.skip = FusedGRRead.apply(
                    branches,
                    self.norm,
                    self.down.weight,
                    self.up.weight,
                    write_weight,
                    self.eps,
                    not self.checkpoint_route,
                )
                return values, context
            functions = self._functions()
            if self.checkpoint_route and os.environ.get("XTUNER_GR_NESTED_REPLAY_DIRECT") == "1":
                from xtuner.v1.model.utils.checkpointing import _activation_checkpoint_replaying

                if _activation_checkpoint_replaying():
                    values, _, context.flat = functions.read_full(
                        branches,
                        self.norm,
                        self.down.weight,
                        self.up.weight,
                    )
                    return values, context

            if not self.checkpoint_route:
                if self.write_gate is None:
                    values, _, _ = functions.read_full(
                        branches,
                        self.norm,
                        self.down.weight,
                        self.up.weight,
                    )
                elif self.checkpoint_cache_scales and write_weight is not None:
                    values, context.scales = functions.read_cached_scales(
                        branches,
                        self.norm,
                        self.down.weight,
                        self.up.weight,
                        write_weight,
                    )
                elif self.checkpoint_write and not self.checkpoint_cache_flat:
                    if os.environ.get("XTUNER_GR_NESTED_REPLAY_DIRECT") == "1":
                        from xtuner.v1.model.utils.checkpointing import _activation_checkpoint_replaying

                        if _activation_checkpoint_replaying():
                            values, _, context.flat = functions.read_full(
                                branches,
                                self.norm,
                                self.down.weight,
                                self.up.weight,
                            )
                            return values, context
                    values = functions.read_only(
                        branches,
                        self.norm,
                        self.down.weight,
                        self.up.weight,
                    )
                else:
                    values, _, context.flat = functions.read_full(
                        branches,
                        self.norm,
                        self.down.weight,
                        self.up.weight,
                    )
                return values, context

            if self.checkpoint_cache_scales and write_weight is not None:
                values, scales = checkpoint(
                    functions.read_cached_scales,
                    branches,
                    self.norm,
                    self.down.weight,
                    self.up.weight,
                    write_weight,
                    use_reentrant=False,
                )
                context.scales = scales
            elif self.checkpoint_cache_flat:
                values, flat = checkpoint(
                    functions.read_cached_flat,
                    branches,
                    self.norm,
                    self.down.weight,
                    self.up.weight,
                    use_reentrant=False,
                )
                context.flat = flat
            else:
                values = checkpoint(
                    functions.read_only,
                    branches,
                    self.norm,
                    self.down.weight,
                    self.up.weight,
                    use_reentrant=False,
                )
            return values, context
        except Exception as exc:
            if not self.compile_route or self._compile_failed or not self.allow_eager_fallback:
                raise
            self._compile_failed = True
            warnings.warn(
                f"GR compiled read failed; using eager route: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return self.read(branches, write_weight)

    def write(
        self,
        branches: Tensor,
        layer_output: Tensor,
        context: GRContext | None = None,
    ) -> Tensor:
        """Write one pure sub-layer delta back to every residual branch."""

        if self.write_gate is None:
            raise RuntimeError("The final GR mixer has no write gate")

        functions = self._functions()
        try:
            if context is not None and context.scales is not None:
                return functions.write_scales(
                    context.skip if context.source is branches and context.skip is not None else branches,
                    layer_output,
                    context.scales,
                )

            if (
                context is not None
                and context.flat is not None
                and os.environ.get("XTUNER_GR_NESTED_REPLAY_DIRECT") == "1"
            ):
                from xtuner.v1.model.utils.checkpointing import _activation_checkpoint_replaying

                if _activation_checkpoint_replaying():
                    return functions.write_cached(
                        branches,
                        layer_output,
                        context.flat,
                        self.write_gate.weight,
                    )

            if context is not None and context.flat is not None and not self.checkpoint_write:
                return functions.write_cached(
                    branches,
                    layer_output,
                    context.flat,
                    self.write_gate.weight,
                )

            if self.checkpoint_write:
                return checkpoint(
                    functions.write_recompute,
                    branches,
                    layer_output,
                    self.norm,
                    self.write_gate.weight,
                    use_reentrant=False,
                )

            return functions.write_recompute(
                branches,
                layer_output,
                self.norm,
                self.write_gate.weight,
            )
        except Exception as exc:
            if not self.compile_route or self._compile_failed or not self.allow_eager_fallback:
                raise
            self._compile_failed = True
            warnings.warn(
                f"GR compiled write failed; using eager route: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return self.write(branches, layer_output, context)

    def forward(self, branches: Tensor) -> Tensor:
        """Read-only forward, used by the final stack mixer."""

        values, _ = self.read(branches)
        return values


def gr_input_expand(hidden_states: Tensor, num_branches: int) -> Tensor:
    """Expand one embedding stream into independent residual branches."""

    return (
        hidden_states.unsqueeze(-2)
        .expand(
            *hidden_states.shape[:-1],
            num_branches,
            hidden_states.shape[-1],
        )
        .clone()
    )


def gr_observed_contract(branches: Tensor) -> Tensor:
    """Return a stable single-stream observation without affecting training."""

    return branches.mean(dim=-2)
