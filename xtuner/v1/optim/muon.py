# ================================================================
# Copyright (c) 2026 InternLM. All rights reserved.
#
# This file is developed based on and inspired by the following projects:
#
# 1. Muon Optimizer
#    Author: Keller Jordan
#    Blog: https://kellerjordan.github.io/posts/muon/
#
# 2. Moonlight
#    https://github.com/MoonshotAI/Moonlight
#    Licensed under the MIT License
#    Copyright (c) 2025 Moonshot AI
#
# 3. DION
#    https://github.com/microsoft/dion
#    Licensed under the MIT License
#    Copyright (c) 2025 Microsoft
#
# Portions of this code are adapted from the above projects.
# All rights and licenses of the original works are respected.
# ================================================================


import logging
import math
from collections import defaultdict
from functools import partial
from itertools import chain, product
from typing import Any, Callable, Generator, Iterator, Literal, Sequence, cast, overload

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Shard
from torch.optim.optimizer import Optimizer, ParamsT

from xtuner.v1.utils import get_torch_device_module, log_rank0
from xtuner.v1.utils.device import get_device
from xtuner.v1.utils.dtensor import group_tensors_by_device_mesh_and_placements


DEVICE_MODULE = get_torch_device_module()


def maybe_to_local(tensor: list[Tensor]) -> list[Tensor]:
    return [t.to_local() if isinstance(t, DTensor) else t for t in tensor]


def _to_pinned_host(tensor: Tensor) -> Tensor:
    if isinstance(tensor, DTensor):
        # Preserve the DTensor wrapper and placements for optimizer checkpoints.
        host = cast(DTensor, tensor.to("cpu"))
        host._local_tensor = host._local_tensor.pin_memory()
        return host
    return tensor.to("cpu").pin_memory()


def create_param_batches(
    params: Sequence[Tensor],
    batch_size: int,
    extra_group_key: Callable[[Tensor], object] | None = None,
) -> Generator[list[Tensor], None, None]:
    """Batch parameters into groups of size `batch_size`.

    Tensors in each batch will have identical shape, sharding, and dtype.
    """
    # Group parameters by shape, sharding, and dtype
    groups = defaultdict(list)
    for p in params:
        sharding = p.placements if isinstance(p, DTensor) else None
        extra_key = extra_group_key(p) if extra_group_key is not None else None
        groups[(p.shape, sharding, p.dtype, extra_key)].append(p)

    # Create batches from grouped parameters
    for group in groups.values():
        for i in range(0, len(group), batch_size):
            batch = group[i : i + batch_size]
            yield batch


def _get_muon_lr_ratio(
    fan_out: int,
    fan_in: int,
    adjust_lr: Literal["rms_norm", "spectral_norm", "none"],
    extra_scale_factor: float = 0.2,
) -> float:
    if adjust_lr == "none":
        return 1.0
    if adjust_lr == "spectral_norm":
        return math.sqrt(fan_out / fan_in)
    return extra_scale_factor * math.sqrt(max(fan_out, fan_in))


def pad_batch(batch: list[Tensor], batch_size: int) -> list[Tensor]:
    """Insert dummy tensors so the batch has exactly `batch_size` elements."""
    assert len(batch) > 0
    assert len(batch) <= batch_size
    while len(batch) < batch_size:
        batch.append(torch.zeros_like(batch[0]))
    return batch


class AsyncTask:
    """AsyncTask wraps a Python generator to run until the next yield
    statement.

    This is used to allow other tasks to run while waiting for distributed operations.
    """

    def __init__(self, generator: Generator[None, None, None]):
        self._generator = generator
        self.run()  # Start running the generator

    def run(self) -> bool:
        # Run the next step of the async task.
        # Returns True if the task is still running and False if completed.
        try:
            next(self._generator)
            return True
        except StopIteration:
            pass
        return False


class AsyncRuntime:
    """Event loop for running multiple async tasks concurrently."""

    def __init__(self, task_gen: Iterator["AsyncTask"], max_concurrent_tasks: int):
        # Initialize runtime with a generator that produces AsyncTask objects
        if max_concurrent_tasks <= 0:
            raise ValueError(f"{max_concurrent_tasks=} cannot be <= 0")
        self._task_gen = task_gen
        self._max_concurrent_tasks = max_concurrent_tasks

    def _get_next_task(self) -> "AsyncTask | None":
        try:
            task = next(self._task_gen)
            return task
        except StopIteration:
            return None

    def run(self):
        # Run the event loop until all tasks are completed
        have_new_tasks = True
        previous_tasks: list["AsyncTask"] = []

        while have_new_tasks or previous_tasks:
            # See if we can add another task
            running_tasks = []
            if have_new_tasks and len(previous_tasks) < self._max_concurrent_tasks:
                new_task = self._get_next_task()
                if new_task is not None:
                    # Add new task to the queue
                    running_tasks.append(new_task)
                else:
                    # No more tasks left
                    have_new_tasks = False

            # Run all previous tasks for one step
            for task in previous_tasks:
                still_running = task.run()
                if still_running:
                    running_tasks.append(task)

            # Update task list for next iteration
            previous_tasks = running_tasks


def adamw_update(
    X: Tensor,  # Model weights (modified in place)
    G: Tensor,  # Gradient
    M: Tensor,  # Momentum buffer (modified in place)
    V: Tensor,  # Variance buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    beta1: Tensor,  # Beta 1 (scalar tensor)
    beta2: Tensor,  # Beta 2 (scalar tensor)
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    step: int,
    epsilon: float,
):
    """AdamW optimizer algorithm."""
    assert X.shape == G.shape
    assert X.shape == M.shape

    # Update momentum and variance
    # M = beta1 * M + (1 - beta1) * G
    M.lerp_(G.to(M.dtype), 1 - beta1)
    # V = beta2 * V + (1 - beta2) * G * G
    V.mul_(beta2).addcmul_(G, G, value=1 - beta2)

    # Bias correction
    bias_correction1 = 1 - beta1**step
    bias_correction2 = 1 - beta2**step
    bias_correction2_sqrt = bias_correction2.sqrt()

    # The goal is to compute the following in-place:
    # M = M / bias_correction1
    # V = V / bias_correction2
    # X = X - lr * M / (sqrt(V) + epsilon)

    # sqrt(V / bias_correction2) = sqrt(V) / sqrt(bias_correction2)
    denom = V.sqrt().div_(bias_correction2_sqrt).add_(epsilon)

    # Adjust learning rate to include bias correction 1
    adj_lr = lr / bias_correction1

    # Apply weight decay
    X.mul_(1 - lr * weight_decay)

    # Weight update
    # X = X - adj_lr * M / denom
    X.addcdiv_(M, denom, value=-adj_lr)


def adamw_update_foreach(  # type: ignore
    X: list[Tensor],  # Model weights (modified in place)
    G: list[Tensor],  # Gradient
    M: list[Tensor],  # Momentum buffer (modified in place)
    V: list[Tensor],  # Variance buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    beta1: Tensor,  # Beta 1 (scalar tensor)
    beta2: Tensor,  # Beta 2 (scalar tensor)
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    step: int,
    epsilon: float,
):
    """AdamW optimizer algorithm (foreach implementation)."""
    batch_size = len(X)
    assert batch_size == len(G)
    assert batch_size == len(M)
    assert batch_size == len(V)

    M_dtype = M[0].dtype
    V_dtype = V[0].dtype

    # Update momentum and variance
    # M = beta1 * M + (1 - beta1) * G
    G = [g.to(dtype=M_dtype) for g in G]
    torch._foreach_lerp_(M, G, [1 - beta1] * batch_size)

    # V = beta2 * V + (1 - beta2) * G * G
    G_square = torch._foreach_mul(G, G)
    G_square_v = [g.to(dtype=V_dtype) for g in G_square]
    torch._foreach_lerp_(V, G_square_v, [1 - beta2] * batch_size)

    # Bias correction
    bias_correction1 = 1 - beta1**step
    bias_correction2 = 1 - beta2**step
    bias_correction2_sqrt = bias_correction2.sqrt()

    # The goal is to compute the following in-place:
    # M = M / bias_correction1
    # V = V / bias_correction2
    # X = X - lr * M / (sqrt(V) + epsilon)

    # Compute the denominator for the weight update
    # sqrt(V / bias_correction2) = sqrt(V) / sqrt(bias_correction2)
    denom = torch._foreach_sqrt(V)
    torch._foreach_div_(denom, bias_correction2_sqrt)
    torch._foreach_add_(denom, [epsilon] * batch_size)

    # Adjust learning rate to include bias correction 1
    adj_lr = lr / bias_correction1

    # Apply weight decay
    torch._foreach_mul_(X, 1 - lr * weight_decay)

    # Weight update
    # X = X - adj_lr * M / denom
    M_div = torch._foreach_div(M, denom)
    torch._foreach_mul_(M_div, adj_lr)
    torch._foreach_sub_(X, M_div)


class Muon(Optimizer):
    """Distributed Muon optimizer for PyTorch FSDP2.

    All parameters must be DTensors. The optimizer extracts device mesh and process group
    information directly from DTensor metadata.

    Args:
        params (ParamsT): Parameters for the optimizer. Can be a list of parameters or a list
            of parameter groups. Each parameter group can specify 'num_experts' to enable
            per-expert orthogonalization for MoE models.
        lr (float): Base learning rate. For Muon, this will be scaled based on the matrix dimensions.
            For element-wise update rules, this is the actual learning rate and no additional scaling is done.
        mu (float): Momentum factor for Muon algorithm.
        betas (tuple[float, float]): tuple of (beta1, beta2) for AdamW algorithms.
        weight_decay (float): Weight decay factor.
        epsilon (float): Small value to avoid division by zero.
        nesterov (bool): Whether to use Nesterov momentum.
        adjust_lr (str): How to adjust the learning rate for Muon updates ("spectral_norm", "rms_norm", or "none").
            "spectral_norm": sqrt(fan_out / fan_in). A square matrix keeps ratio 1.
            "rms_norm": extra_scale_factor * sqrt(max(fan_out, fan_in)).
            "none": Do not adjust the learning rate.
        extra_scale_factor (float): Multiplier for rms_norm only. Default 0.2 keeps the historical RMS ratio.
        flatten (bool): Whether to flatten 3D+ tensors to 2D for Muon updates.
            True: Tensors with 3+ dimensions are flattened to 2D. Use this for convolutional layers.
            False: Tensors are not flattened. 3D+ tensors are treated as batches of 2D matrices.
        use_triton (bool): Whether to use Triton kernel for Newton-Schulz. Ignored if custom function is provided.
        newton_schulz_func (Callable | None): Use a custom Newton-Schulz function for orthogonalization.
            Signature is `func(input: Tensor, epsilon: float, num_experts: int) -> Tensor`.
        enable_all2all (bool): Whether to allow the all-to-all communication strategy. Set to False to
            force the all-gather + reduce-scatter (AGRS) path for all sharded batches. Useful on cluster
            topologies where all-to-all is unreliable.
        remainder_strategy (str): Communication strategy for parameter batches smaller than world size.
            ``"pad_all2all"`` (default) zero-pads the batch to world size and uses all-to-all; its time
            and peak memory stay flat in the remainder size. ``"agrs"`` uses all-gather + reduce-scatter
            without batch padding: it all-gathers every matrix of the batch onto every rank while each
            rank orthogonalizes only R/W of them, so both its time and its peak memory grow linearly
            with the batch size (measured upstream at world size 8: 2.0GB vs 0.66GB at R=7).
        muon_split_sizes (dict[Tensor, tuple[int, ...]] | None): Logical row blocks that Muon should
            orthogonalize and scale independently. Used by GLM MuonSplit attention projections.
        muon_qkv_split_shapes (dict[Tensor, tuple[int, int, int]] | None): Per query-group
            ``(q_rows, k_rows, v_rows)`` for head-interleaved fused QKV. Every group's Q is
            gathered into one matrix (and likewise K and V) before Newton-Schulz.
        swap_optimizer (bool): Keep Muon momentum and AdamW momentum and variance in pinned host memory.
            Copy states to the device for each step and write updated states back before the step returns.
        optim_state_dtype (torch.dtype | None): Dtype for momentum/variance buffers. ``None``
            follows each parameter's dtype; pass ``torch.float32`` to keep optimizer state in
            full precision while parameters stay low-precision.
        momentum_type (str): "classical" keeps accumulated momentum and communicates BF16 directions before NS;
            "ema" uses exponential moving averages with FP32 state and directions. Post-NS communication follows
            the selected kernel/layout output dtype.
        ns_coeff_type (str): "bf16_quintic_5" keeps the existing five-step polynomial; "fp16_polar_express_5" selects
            the five-step FP16 Polar Express coefficients, independently of momentum and scaling.
        fp32_update_scaling (bool): Apply shape, extra scale and learning rate sequentially in FP32. False preserves
            the existing multiplication grouping in the orthogonalizer output dtype.
        ns_epsilon (float | None): NS normalization floor. None inherits epsilon for bf16_quintic_5 and uses 1e-7
            for fp16_polar_express_5. AdamW always uses epsilon.
        legacy_momentum_policy (str): "convert" explicitly permits loading classical momentum into EMA.

    Muon optimizer algorithm by Keller Jordan: https://kellerjordan.github.io/posts/muon/
    FSDP2 Muon uses all-to-all communications: https://www.essential.ai/blog/infra
    """

    _update_observer: Callable | None = None

    def __init__(
        self,
        params: ParamsT,
        lr: float = 0.01,
        mu: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        epsilon: float = 1e-8,
        nesterov: bool = False,
        adjust_lr: Literal["rms_norm", "spectral_norm", "none"] = "rms_norm",
        extra_scale_factor: float = 0.2,
        flatten: bool = False,
        use_triton: bool = False,
        newton_schulz_func: Callable | None = None,
        enable_all2all: bool = True,
        remainder_strategy: Literal["agrs", "pad_all2all"] = "pad_all2all",
        muon_split_sizes: dict[Tensor, tuple[int, ...]] | None = None,
        muon_qkv_split_shapes: dict[Tensor, tuple[int, int, int]] | None = None,
        pre_orthogonalize_fn: Callable | None = None,
        optim_state_dtype: torch.dtype | None = None,
        momentum_type: Literal["classical", "ema"] = "classical",
        ns_coeff_type: Literal["bf16_quintic_5", "fp16_polar_express_5"] = "bf16_quintic_5",
        fp32_update_scaling: bool = False,
        ns_epsilon: float | None = None,
        legacy_momentum_policy: Literal["error", "convert"] = "error",
        ns_cuda_graph: bool = False,
        swap_optimizer: bool = False,
    ):
        if momentum_type not in ("classical", "ema"):
            raise ValueError(f"Unknown Muon momentum type: {momentum_type!r}")
        if ns_coeff_type not in ("bf16_quintic_5", "fp16_polar_express_5"):
            raise ValueError(f"Unknown Muon NS coefficient type: {ns_coeff_type!r}")
        if not isinstance(fp32_update_scaling, bool):
            raise ValueError("fp32_update_scaling must be a boolean")
        if ns_epsilon is not None and (not math.isfinite(ns_epsilon) or ns_epsilon <= 0):
            raise ValueError("ns_epsilon must be finite and positive")
        if legacy_momentum_policy not in ("error", "convert"):
            raise ValueError(f"Unknown legacy momentum policy: {legacy_momentum_policy!r}")
        self._muon_options = (momentum_type, ns_coeff_type, fp32_update_scaling)
        # AGRS idle ranks need the output dtype before any matrix is orthogonalized.
        # Custom hooks retain their existing input-dtype communication contract.
        self._newton_schulz_output_dtype = (
            None
            if pre_orthogonalize_fn is not None or newton_schulz_func is not None
            else torch.float32
            if ns_coeff_type == "fp16_polar_express_5"
            else torch.bfloat16
        )
        # Existing custom hooks, including ConceptMuon, own their numerical recipe.
        if (pre_orthogonalize_fn is not None or newton_schulz_func is not None) and self._muon_options != (
            "classical",
            "bf16_quintic_5",
            False,
        ):
            raise ValueError("Named Muon options cannot be combined with custom numerical hooks")
        if momentum_type == "ema":
            if not 0 <= mu < 1:
                raise ValueError("EMA momentum requires 0 <= mu < 1")
            if optim_state_dtype not in (None, torch.float32):
                raise ValueError("EMA momentum requires FP32 optimizer state")
            optim_state_dtype = torch.float32
            pre_orthogonalize_fn = ema_momentum
        if ns_coeff_type == "fp16_polar_express_5":
            if use_triton:
                raise ValueError("fp16_polar_express_5 does not support the BF16 Triton kernel")
            newton_schulz_func = fp16_polar_express_5
        self._legacy_momentum_policy = legacy_momentum_policy
        # Check hyperparameters
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if mu < 0.0:
            raise ValueError(f"Invalid momentum factor (mu): {mu}")
        if len(betas) != 2 or betas[0] < 0.0 or betas[1] < 0.0:
            raise ValueError(f"Invalid betas: {betas}")
        if adjust_lr not in ("spectral_norm", "rms_norm", "none"):
            raise ValueError(f"Invalid adjust_lr value: {adjust_lr}. Must be 'spectral_norm', 'rms_norm', or 'none'.")
        if remainder_strategy not in ("agrs", "pad_all2all"):
            raise ValueError(f"Invalid remainder_strategy: {remainder_strategy!r}; expected 'agrs' or 'pad_all2all'.")
        if not enable_all2all and remainder_strategy == "pad_all2all":
            # Without all-to-all AGRS is the only remainder path, so coerce the
            # strategy instead of rejecting the default combination.
            remainder_strategy = "agrs"

        # Default arguments for each param group
        defaults = dict(
            lr=lr,
            mu=mu,
            beta1=betas[0],
            beta2=betas[1],
            weight_decay=weight_decay,
            algorithm="muon",
            step=0,
            epsilon=epsilon,
            nesterov=nesterov,
            flatten=flatten,
            adjust_lr=adjust_lr,
            extra_scale_factor=extra_scale_factor,
            num_experts=1,  # Default: no MoE expert handling
        )
        # Omit default metadata so existing Muon/ConceptMuon checkpoints keep their layout.
        if self._muon_options != ("classical", "bf16_quintic_5", False):
            defaults.update(
                momentum_type=momentum_type, ns_coeff_type=ns_coeff_type, fp32_update_scaling=fp32_update_scaling
            )
        if ns_epsilon is not None or ns_coeff_type == "fp16_polar_express_5":
            defaults["ns_epsilon"] = 1e-7 if ns_epsilon is None else ns_epsilon
        super().__init__(params, defaults)
        for group in self.param_groups:
            if self._checkpoint_options(group) != self._muon_options:
                raise ValueError("All Muon parameter groups must use the selected numerical options")
            if momentum_type == "ema" and not 0 <= float(group["mu"]) < 1:
                raise ValueError("EMA momentum requires each group beta in [0, 1)")
            if "ns_epsilon" in group and (not math.isfinite(float(group["ns_epsilon"])) or group["ns_epsilon"] <= 0):
                raise ValueError("Each group ns_epsilon must be finite and positive")
        self._enable_all2all = enable_all2all
        self._pre_orthogonalize_fn = pre_orthogonalize_fn
        self._remainder_strategy = remainder_strategy
        self._muon_split_sizes = muon_split_sizes or {}
        self._muon_qkv_split_shapes = muon_qkv_split_shapes or {}
        self._optim_state_dtype = optim_state_dtype
        self._swap_optimizer = swap_optimizer
        self.register_state_dict_post_hook(self._remove_clip_grad_policy)
        self.register_load_state_dict_pre_hook(self._restore_clip_grad_policy)

        # Keep fresh state empty so DCP can initialize it through its zero-gradient step.
        # Cache ratios separately until the first update; retain the existing checkpoint schema.
        self._initial_lr_ratios: dict[Tensor, float] = {}
        # Pre-compute lr adjustment ratios for each Muon parameter based on global shape.
        # This must happen at init time because DTensor.shape here is guaranteed to be
        # the global (unsharded) shape, whereas inside the async task the shape may
        # reflect a local shard after distributed communication.
        for group in self.param_groups:
            if group["algorithm"] != "muon":
                continue
            adj = group["adjust_lr"]
            scale = group.get("extra_scale_factor", 0.2)
            ne = group.get("num_experts", 1)
            for p in group["params"]:
                split_sizes = self._muon_split_sizes.get(p)
                qkv_split_shapes = self._muon_qkv_split_shapes.get(p)
                if split_sizes is not None and qkv_split_shapes is not None:
                    raise ValueError("A parameter cannot use both MuonSplit and QKV split.")
                if split_sizes is not None:
                    if p.ndim != 2 or ne != 1:
                        raise ValueError("MuonSplit only supports regular 2D Muon parameters.")
                    if not split_sizes or any(size <= 0 for size in split_sizes):
                        raise ValueError(f"Invalid MuonSplit sizes: {split_sizes}")
                    if sum(split_sizes) > p.shape[-2]:
                        raise ValueError(f"MuonSplit sizes {split_sizes} exceed parameter shape {tuple(p.shape)}")
                    # Each logical block applies its own ratio inside the orthogonalization callback.
                    self._initial_lr_ratios[p] = 1.0
                elif qkv_split_shapes is not None:
                    if p.ndim != 2 or ne != 1:
                        raise ValueError("QKV Muon split only supports regular 2D Muon parameters.")
                    if len(qkv_split_shapes) != 3 or any(size <= 0 for size in qkv_split_shapes):
                        raise ValueError(f"Invalid QKV split shapes: {qkv_split_shapes}")
                    group_rows = sum(qkv_split_shapes)
                    if p.shape[-2] % group_rows != 0:
                        raise ValueError(
                            f"QKV split {qkv_split_shapes} does not tile parameter shape {tuple(p.shape)}"
                        )
                    # Gathered Q, K, and V apply their own ratio inside the orthogonalization callback.
                    self._initial_lr_ratios[p] = 1.0
                else:
                    if group["flatten"] and p.ndim >= 3:
                        # Flattened to (shape[0], numel // shape[0]) before Newton-Schulz;
                        # the ratio must use the flattened matrix, not the trailing dims.
                        self._initial_lr_ratios[p] = _get_muon_lr_ratio(
                            p.shape[0], p.numel() // p.shape[0], adj, scale
                        )
                    else:
                        self._initial_lr_ratios[p] = _get_muon_lr_ratio(p.shape[-2] // ne, p.shape[-1], adj, scale)
                    if p.ndim != 2 and ne == 1:
                        # A non-matrix parameter (e.g. depthwise conv1d with shape
                        # (C, 1, K)) lands in a Muon group and gets orthogonalized as a
                        # flattened matrix. That is semantically valid, but such params
                        # are often better served by element-wise AdamW; warn so the
                        # routing can be revisited (param_options / get_muon_metadata).
                        log_rank0.warning(
                            f"Muon received a {p.ndim}D parameter of shape {tuple(p.shape)}; "
                            "it will be flattened to 2D for orthogonalization. If this parameter "
                            "should not be Muon-optimized, route it to AdamW explicitly."
                        )

        # Newton-Schulz configuration
        if ns_cuda_graph and (use_triton or newton_schulz_func is not None):
            raise ValueError("ns_cuda_graph requires the native BF16 Newton-Schulz implementation")
        if newton_schulz_func is not None:
            if not callable(newton_schulz_func):
                raise TypeError(f"newton_schulz_func must be a callable function, got {type(newton_schulz_func)}")
            self._newton_schulz_func = newton_schulz_func
        elif use_triton:
            from .newton_schulz_triton import newton_schulz_triton

            self._newton_schulz_func = newton_schulz_triton
        elif ns_cuda_graph:
            self._newton_schulz_func = _CUDAGraphNewtonSchulz()
        else:
            self._newton_schulz_func = zeropower_via_newtonschulz5

        # Pre-create sub-group process groups for MoE sub-group all-gather optimization.
        # This must happen in __init__ so that all ranks call dist.new_group collectively.
        self._subgroup_cache: dict[tuple[int, int, int], ProcessGroup] = {}
        self._init_moe_subgroups()

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        param_group.setdefault("clip_grad", param_group.get("algorithm", "muon") != "muon")
        super().add_param_group(param_group)

    @staticmethod
    def _remove_clip_grad_policy(_optimizer: Optimizer, state_dict: dict[str, Any]) -> dict[str, Any]:
        for group in state_dict["param_groups"]:
            group.pop("clip_grad", None)
        return state_dict

    @staticmethod
    def _restore_clip_grad_policy(optimizer: Optimizer, state_dict: dict[str, Any]) -> dict[str, Any]:
        if len(state_dict["param_groups"]) != len(optimizer.param_groups):
            return state_dict

        state_dict = state_dict.copy()
        state_dict["param_groups"] = [group.copy() for group in state_dict["param_groups"]]
        for loaded_group, current_group in zip(state_dict["param_groups"], optimizer.param_groups):
            loaded_group["clip_grad"] = current_group.get("clip_grad", True)
        return state_dict

    def _muon_layout_key(self, param: Tensor) -> tuple[tuple[int, ...] | None, tuple[int, int, int] | None]:
        return (self._muon_split_sizes.get(param), self._muon_qkv_split_shapes.get(param))

    def _uses_internal_lr_ratio(self, param: Tensor) -> bool:
        return param in self._muon_split_sizes or param in self._muon_qkv_split_shapes

    @staticmethod
    def _checkpoint_options(group: dict[str, Any]) -> tuple[str, str, bool]:
        # Read the old bundled recipe only at the checkpoint boundary.
        version = group.get("numerical_version")
        fmt = group.get("momentum_format")
        if version not in (None, "legacy", "qwen3_v2") or fmt not in (None, "ema_v1"):
            raise ValueError("Unknown saved Muon numerical metadata")
        if (version == "legacy" and fmt is not None) or (version == "qwen3_v2" and fmt != "ema_v1"):
            raise ValueError("Inconsistent saved Muon numerical metadata")
        old_options = (
            ("ema", "fp16_polar_express_5", True) if fmt == "ema_v1" else ("classical", "bf16_quintic_5", False)
        )
        keys = ("momentum_type", "ns_coeff_type", "fp32_update_scaling")
        if not any(key in group for key in keys):
            return old_options
        if not all(key in group for key in keys):
            raise ValueError("Incomplete saved Muon numerical options")
        options = (group["momentum_type"], group["ns_coeff_type"], group["fp32_update_scaling"])
        if (
            options[0] not in ("classical", "ema")
            or options[1] not in ("bf16_quintic_5", "fp16_polar_express_5")
            or not isinstance(options[2], bool)
        ):
            raise ValueError("Unknown saved Muon numerical options")
        if (version is not None and options != old_options) or (fmt == "ema_v1" and options[0] != "ema"):
            raise ValueError("Inconsistent saved Muon numerical metadata")
        return options

    def prepare_checkpoint_load(self, state_dict: dict[str, Any], *, load_args: bool = True) -> dict[str, Any]:
        """Validate saved options and explicitly convert classical momentum to
        EMA.

        Conversion uses the saved beta, preserves the source tensors, and is idempotent for both integer-keyed
        Optimizer state and FQN-keyed DCP state. With ``load_args=False``, coefficient/scaling choices come from the
        current configuration; changing the momentum representation still requires explicit conversion.
        """
        if len(state_dict["param_groups"]) != len(self.param_groups):
            raise ValueError("Muon checkpoint parameter-group count differs from the current optimizer")
        result = {**state_dict, "state": dict(state_dict["state"]), "param_groups": []}
        for source, current in zip(state_dict["param_groups"], self.param_groups):
            group = dict(source)
            if len(source["params"]) != len(current["params"]):
                raise ValueError("Muon checkpoint parameter-group membership differs from the current optimizer")
            if source.get("algorithm", "muon") != current["algorithm"]:
                raise ValueError("Muon checkpoint parameter-group algorithm differs from the current optimizer")
            saved_options = self._checkpoint_options(source)
            converting = saved_options[0] != self._muon_options[0]
            if converting:
                if not (
                    saved_options[0] == "classical"
                    and self._muon_options[0] == "ema"
                    and self._legacy_momentum_policy == "convert"
                ):
                    raise ValueError(
                        "Muon momentum type mismatch; classical-to-EMA migration requires "
                        "momentum_type='ema' and legacy_momentum_policy='convert'"
                    )
                if current["algorithm"] == "muon":
                    saved_beta = float(source.get("mu", float("nan")))
                    if not 0 <= saved_beta < 1:
                        raise ValueError(f"Invalid saved Muon beta for migration: {saved_beta}")
                    for key in source["params"]:
                        state = result["state"].get(key, {})
                        if "momentum" in state:
                            result["state"][key] = {**state, "momentum": state["momentum"].float() * (1 - saved_beta)}
                    logging.getLogger(__name__).warning(
                        "Converted classical Muon momentum to EMA with saved beta=%s", saved_beta
                    )
            elif load_args and saved_options[1:] != self._muon_options[1:]:
                raise ValueError(
                    "Muon coefficient/scaling options mismatch; use load_args=False to select new options"
                )
            for key in (
                "numerical_version",
                "momentum_format",
                "momentum_type",
                "ns_coeff_type",
                "fp32_update_scaling",
            ):
                group.pop(key, None)
            if self._muon_options != ("classical", "bf16_quintic_5", False):
                group.update(zip(("momentum_type", "ns_coeff_type", "fp32_update_scaling"), self._muon_options))
            if not load_args or converting:
                if "ns_epsilon" in current:
                    group["ns_epsilon"] = current["ns_epsilon"]
                else:
                    group.pop("ns_epsilon", None)
            if not load_args:
                for key in ("mu", "nesterov"):
                    group[key] = current[key]
            if self._muon_options[0] == "ema" and not 0 <= float(group["mu"]) < 1:
                raise ValueError("EMA momentum checkpoint beta must be in [0, 1)")
            if "ns_epsilon" in group and (not math.isfinite(float(group["ns_epsilon"])) or group["ns_epsilon"] <= 0):
                raise ValueError("Muon checkpoint ns_epsilon must be finite and positive")
            result["param_groups"].append(group)
        return result

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state_dict = self.prepare_checkpoint_load(state_dict)
        preserved: dict[tuple[Any, str], Tensor] = {}
        if self._optim_state_dtype is not None:
            # load_state_dict casts state tensors to the parameter dtype, which
            # would destroy full-precision buffers for low-precision params.
            # Stash the originals and put them back afterwards. Stash regardless
            # of the checkpoint dtype: matching buffers are protected from the
            # cast, lower-precision ones (e.g. BF16 momentum under an FP32
            # config) are promoted to `optim_state_dtype` below.
            for state_key, state in state_dict["state"].items():
                for name in ("momentum", "variance", "gate_momentum", "gate_variance"):
                    value = state.get(name)
                    if isinstance(value, Tensor):
                        preserved[(state_key, name)] = value
        super().load_state_dict(state_dict)
        if not preserved:
            if self._swap_optimizer:
                self._swap_loaded_states_to_host()
            return
        params_by_key = {
            key: param
            for saved_group, group in zip(state_dict["param_groups"], self.param_groups)
            for key, param in zip(saved_group["params"], group["params"])
        }
        for (state_key, name), value in preserved.items():
            # torch.optim uses integer IDs; DCP passes FQNs in the same group order.
            param = state_key if isinstance(state_key, Tensor) else params_by_key[state_key]
            # The preserved tensors come straight from the checkpoint dict and may
            # still live on CPU (DCP cpu_offload); rebuild them on the parameter's
            # device with the parameter's own sharding layout. Judge the expected
            # layout from the parameter, not from the post-load state: torch's
            # casting can demote a state to a plain tensor when the checkpoint
            # value is unsharded, which would silently corrupt the state.
            if isinstance(param, DTensor):
                if not isinstance(value, DTensor):
                    raise ValueError(
                        f"Optimizer state {name!r} belongs to a sharded parameter but the checkpoint holds an "
                        f"unsharded tensor of shape {tuple(value.shape)}; cross-topology checkpoint migration "
                        "is unsupported. Restore with the same world layout (e.g. via DCP)."
                    )
                local = value.to_local()
                param_local = param.to_local()
                if local.shape != param_local.shape:
                    raise ValueError(
                        f"Optimizer state {name!r} checkpoint shard {tuple(local.shape)} does not match the "
                        f"parameter's local shard {tuple(param_local.shape)}; cross-topology checkpoint "
                        "migration is unsupported. Restore with the same world layout."
                    )
                local = local.to(device=param_local.device, dtype=self._optim_state_dtype)
                # from_local infers the global shape as local*world (even
                # sharding); pass the parameter's global shape/stride so uneven
                # shards keep the true global shape.
                self.state[param][name] = DTensor.from_local(
                    local,
                    param.device_mesh,
                    param.placements,
                    run_check=False,
                    shape=param.shape,
                    stride=param.stride(),
                )
            else:
                if isinstance(value, DTensor):
                    raise ValueError(
                        f"Optimizer state {name!r} belongs to an unsharded parameter but the checkpoint holds a "
                        "sharded DTensor; cross-topology checkpoint migration is unsupported. Restore with "
                        "the same world layout."
                    )
                if value.shape != param.shape:
                    raise ValueError(
                        f"Optimizer state {name!r} checkpoint shape {tuple(value.shape)} does not match the "
                        f"parameter shape {tuple(param.shape)}."
                    )
                self.state[param][name] = value.to(device=param.device, dtype=self._optim_state_dtype)

        # Run after the local FP32 restoration, which otherwise moves states back to the device.
        if self._swap_optimizer:
            self._swap_loaded_states_to_host()

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        muon_groups = []
        adamw_groups = []

        for group in self.param_groups:
            # Increment step
            group["step"] += 1

            # Split parameter groups by algorithm
            algo = group["algorithm"]
            if algo == "muon":
                muon_groups.append(group)
            elif algo == "adamw":
                adamw_groups.append(group)
            else:
                raise ValueError(f"Unknown algorithm: {algo}")

        # Create async tasks for each algorithm
        muon_tasks = self._create_muon_tasks(muon_groups)
        adamw_tasks = self._create_adamw_tasks(adamw_groups)

        all_tasks = chain(muon_tasks, adamw_tasks)
        runtime = AsyncRuntime(all_tasks, max_concurrent_tasks=3)
        runtime.run()

        if self._swap_optimizer:
            # Non-blocking device-to-host copies must finish before checkpointing or the next step.
            DEVICE_MODULE.synchronize()

        return loss

    def initialize_state_for_checkpoint(self) -> None:
        """Materialize DCP destinations without advancing the optimizer.

        Precomputed LR ratios make state nonempty before the first update, so DCP otherwise skips its lazy
        initialization and omits momentum/variance. Reuse the normal initializer to preserve state dtype and DTensor
        layout.
        """
        for group in self.param_groups:
            for param in group["params"]:
                if param.requires_grad:
                    self._get_or_initialize_state(param, group["algorithm"])

    def _get_or_initialize_state(self, param: Tensor, algo: str) -> dict:
        """Get optimizer state for the given parameter tensor, or lazy-
        initialize it if it doesn't exist."""
        state = self.state[param]
        if algo == "muon":
            state.setdefault("lr_ratio", self._initial_lr_ratios[param])
        if "momentum" not in state:
            dtype = self._optim_state_dtype or param.dtype
            state["momentum"] = torch.zeros_like(param, dtype=dtype)
            if algo == "adamw":
                state["variance"] = torch.zeros_like(param, dtype=dtype)
            if self._swap_optimizer:
                state["momentum"] = _to_pinned_host(state["momentum"])
                if algo == "adamw":
                    state["variance"] = _to_pinned_host(state["variance"])
        return state

    def _swap_loaded_states_to_host(self) -> None:
        for state in self.state.values():
            for key in ("momentum", "variance", "gate_momentum", "gate_variance"):
                value = state.get(key)
                if isinstance(value, Tensor):
                    state[key] = _to_pinned_host(value)

    @staticmethod
    def _find_fsdp_mesh_dim(device_mesh: DeviceMesh) -> int | None:
        # NOTE: When Expert Parallelism (EP) is enabled, the mesh dimension name
        # is expected to contain "fsdp" (e.g., "default.fsdp").
        # TODO:@nil0x9 Consider refactoring this to make the FSDP mesh dimension
        # identification more generic and less reliant on string matching.
        for dim, name in enumerate(device_mesh.mesh_dim_names or ()):
            if "fsdp" in name:
                return dim
        return None

    def _init_moe_subgroups(self) -> None:
        """Pre-create sub-group process groups for MoE parameters needing sub-
        group all-gather.

        When ``fsdp_size % ns_num_experts == 0``, each expert is split across
        ``fsdp_size // ns_num_experts`` FSDP ranks.  Instead of a padded all-to-all
        over all FSDP ranks, we can do a small all-gather within the sub-group that
        shares each expert, dramatically reducing communication volume.

        This method is called once in ``__init__`` so that all ranks participate in
        the collective ``dist.new_group`` calls together.
        """
        for group in self.param_groups:
            if group["algorithm"] != "muon":
                continue

            num_experts = group.get("num_experts", 1)

            if num_experts <= 1:
                continue

            mesh_groups = group_tensors_by_device_mesh_and_placements(group["params"])

            for (device_mesh, placements), _ in mesh_groups.items():
                shard_placements = [
                    (i, p) for i, p in enumerate(placements) if p.is_shard() and device_mesh.size(i) > 1
                ]

                if not shard_placements:
                    continue

                ns_num_experts = num_experts
                sharded_mesh_dim: int

                if len(shard_placements) == 1:
                    sharded_mesh_dim = shard_placements[0][0]

                elif len(shard_placements) == 2:
                    fsdp_mesh_dim = self._find_fsdp_mesh_dim(device_mesh)

                    if fsdp_mesh_dim is None:
                        continue

                    sharded_mesh_dim = fsdp_mesh_dim
                    sharded_tensor_dim = cast(Shard, placements[fsdp_mesh_dim]).dim

                    for i, p in shard_placements:
                        if i != fsdp_mesh_dim and cast(Shard, p).dim == sharded_tensor_dim:
                            assert ns_num_experts % device_mesh.size(i) == 0
                            ns_num_experts = ns_num_experts // device_mesh.size(i)
                else:
                    # >2 shard dims will be caught as error in _create_muon_tasks
                    continue

                fsdp_size = device_mesh.size(sharded_mesh_dim)

                # Case A: each rank holds complete experts → no sub-groups needed
                if ns_num_experts % fsdp_size == 0:
                    continue

                # Case B: sub-group all-gather
                if fsdp_size % ns_num_experts == 0:
                    subgroup_size = fsdp_size // ns_num_experts
                    self._create_subgroup_pgs(device_mesh, sharded_mesh_dim, subgroup_size)

    def _create_subgroup_pgs(
        self,
        device_mesh: DeviceMesh,
        sharded_mesh_dim: int,
        subgroup_size: int,
    ) -> None:
        """Create and cache sub-group process groups for a given mesh
        dimension.

        Every rank in the world must participate in ``dist.new_group`` calls, so
        this iterates over *all* sub-groups across all non-FSDP dimension
        combinations and creates them collectively.
        """
        cache_key = (id(device_mesh), sharded_mesh_dim, subgroup_size)

        if cache_key in self._subgroup_cache:
            return

        fsdp_size = device_mesh.size(sharded_mesh_dim)
        mesh_tensor = device_mesh.mesh
        ndim = mesh_tensor.ndim

        other_dims = [d for d in range(ndim) if d != sharded_mesh_dim]
        other_dim_ranges = [range(mesh_tensor.size(d)) for d in other_dims]

        current_rank = dist.get_rank()
        my_pg: ProcessGroup | None = None

        for combo in product(*other_dim_ranges):
            idx: list[int | slice] = [slice(None)] * ndim
            for d, c in zip(other_dims, combo):
                idx[d] = c
            fsdp_ranks = mesh_tensor[tuple(idx)].tolist()

            for base in range(0, fsdp_size, subgroup_size):
                sg_ranks = fsdp_ranks[base : base + subgroup_size]
                pg = dist.new_group(sg_ranks)
                if current_rank in sg_ranks:
                    my_pg = pg

        assert my_pg is not None, f"Rank {current_rank} not found in any sub-group"

        self._subgroup_cache[cache_key] = my_pg

    def _create_muon_tasks(
        self,
        param_groups: list[dict],
        algo_name: str = "muon",
    ) -> Generator["AsyncTask", None, None]:
        """Helper function to create batches of Muon matrices and generate
        AsyncTask objects so we can process multiple batches concurrently."""
        for group in param_groups:
            assert group["algorithm"] == algo_name
            assert all(p.ndim >= 2 for p in group["params"]), "Muon optimizer only supports matrix parameters."

            group_params = [p for p in group["params"] if p.grad is not None]
            if not group_params:
                continue

            lr = torch.tensor(group["lr"])
            fp32_update_scaling = self._muon_options[2]
            mu = float(group["mu"]) if self._muon_options[0] == "ema" else torch.tensor(group["mu"])
            weight_decay = torch.tensor(group["weight_decay"])
            # Newton-Schulz normalises with clamp_min(epsilon), which rejects a CPU
            # scalar tensor; keep it a float the way the AdamW batch path does.
            epsilon = float(group.get("ns_epsilon", group["epsilon"]))

            nesterov = group["nesterov"]
            flatten = group["flatten"]

            num_experts = group.get("num_experts", 1)

            # Process DTensor parameters grouped by (device_mesh, placements)
            mesh_groups = group_tensors_by_device_mesh_and_placements(group_params)

            for (device_mesh, placements), mesh_params in mesh_groups.items():
                # Extract communication primitives from the group's device_mesh
                # Find the sharded placement and get its mesh and tensor dimensions
                # Skip any Shard() placements on size-1 mesh dimension = Replicate()
                shard_placements = [
                    (i, p) for i, p in enumerate(placements) if p.is_shard() and device_mesh.size(i) > 1
                ]

                sharded_mesh_dim = None
                sharded_tensor_dim = None
                ns_num_experts = num_experts

                if len(shard_placements) == 1:
                    # Standard case: single shard dim (FSDP only, or FSDP+EP with Replicate on EP)
                    sharded_mesh_dim = shard_placements[0][0]
                    sharded_tensor_dim = cast(Shard, shard_placements[0][1]).dim

                elif len(shard_placements) > 1:
                    if len(shard_placements) > 2:
                        raise NotImplementedError(
                            f"Muon optimizer supports at most 2 active shard dimensions (EP + FSDP), "
                            f"got {len(shard_placements)}. Tensor parallelism is not yet supported."
                        )
                    # Multi-shard case: FSDP + EP for MoE params
                    # Identify FSDP mesh dim by name and use it for all-to-all
                    fsdp_mesh_dim = self._find_fsdp_mesh_dim(device_mesh)

                    if fsdp_mesh_dim is None:
                        raise RuntimeError(
                            "Could not identify FSDP mesh dimension for multi-shard DTensor. "
                            "Ensure the DTensor device mesh has a dimension named 'fsdp'."
                        )

                    fsdp_placement = placements[fsdp_mesh_dim]
                    sharded_mesh_dim = fsdp_mesh_dim
                    sharded_tensor_dim = cast(Shard, fsdp_placement).dim

                    # Newton-Schulz needs the LOCAL number of experts after EP sharding,
                    # so each block corresponds to one complete expert.
                    for i, p in shard_placements:
                        if i != fsdp_mesh_dim and cast(Shard, p).dim == sharded_tensor_dim:
                            assert ns_num_experts % device_mesh.size(i) == 0
                            ns_num_experts = ns_num_experts // device_mesh.size(i)

                # Optimization: if each FSDP rank already holds complete experts,
                # we can skip all-to-all and orthogonalize locally.
                skip_communication = False
                use_subgroup_allgather = False
                subgroup_process_group: ProcessGroup | None = None

                if sharded_mesh_dim is not None and ns_num_experts > 1:
                    fsdp_size = device_mesh.size(sharded_mesh_dim)

                    if ns_num_experts % fsdp_size == 0:
                        # Case A: each rank holds complete experts → zero communication
                        ns_num_experts = ns_num_experts // fsdp_size
                        sharded_mesh_dim = None
                        sharded_tensor_dim = None
                        skip_communication = True

                    elif fsdp_size % ns_num_experts == 0:
                        # Case B: each expert spans a sub-group of ranks → sub-group all-gather.
                        # No len(mesh_params) guard: a deep MoE whose expert params fill a whole
                        # batch must not fall back to the full-group all-to-all + AGRS remainder,
                        # which reconstructs the whole multi-expert matrix on every rank and blows
                        # up memory (upstream measured on GLM-5.2: 76 fused expert weights over a
                        # 64-rank FSDP mesh). The sub-group path orthogonalizes per param
                        # (batch_size=1), trading extra kernel launches for bounded memory.
                        sg_size = fsdp_size // ns_num_experts
                        ns_num_experts = 1  # After all-gather each rank has 1 complete expert
                        use_subgroup_allgather = True
                        cache_key = (id(device_mesh), sharded_mesh_dim, sg_size)
                        subgroup_process_group = self._subgroup_cache[cache_key]

                # Derive process_group from the group's device_mesh
                if skip_communication or use_subgroup_allgather:
                    group_process_group = None

                elif sharded_mesh_dim is not None:
                    group_process_group = device_mesh.get_group(sharded_mesh_dim)

                else:
                    # Not sharded on any active mesh dim; fall back to FSDP mesh dim
                    fsdp_dim = self._find_fsdp_mesh_dim(device_mesh)

                    if fsdp_dim is not None:
                        group_process_group = device_mesh.get_group(fsdp_dim)

                    else:
                        group_process_group = None

                group_world_size = group_process_group.size() if group_process_group is not None else 1

                # Create batches within this mesh group
                for params in create_param_batches(
                    mesh_params,
                    batch_size=group_world_size,
                    extra_group_key=self._muon_layout_key,
                ):
                    gradients: list[Tensor] = [g for p in params if (g := p.grad) is not None]
                    assert len(gradients) == len(params), "Some gradients became None after filtering"

                    states = [self._get_or_initialize_state(p, algo_name) for p in params]

                    momentums = [s["momentum"] for s in states]
                    host_momentums = None
                    if self._swap_optimizer:
                        host_momentums = maybe_to_local(momentums)
                        momentums = [m.to(g.device, non_blocking=True) for m, g in zip(host_momentums, gradients)]
                    lr_ratios = [
                        1.0 if self._uses_internal_lr_ratio(p) else s["lr_ratio"] for p, s in zip(params, states)
                    ]
                    assert len(set(lr_ratios)) == 1, f"Found different lr_ratios: {set(lr_ratios)}"
                    update_extra_scale = 1.0
                    if (
                        fp32_update_scaling
                        and group["adjust_lr"] == "rms_norm"
                        and not self._uses_internal_lr_ratio(params[0])
                    ):
                        shape = params[0].shape
                        rows, cols = (
                            (shape[0], params[0].numel() // shape[0])
                            if flatten and len(shape) >= 3
                            else (shape[-2] // num_experts, shape[-1])
                        )
                        lr_ratios = [math.sqrt(max(rows, cols))] * len(params)
                        update_extra_scale = group["extra_scale_factor"]

                    split_sizes = self._muon_split_sizes.get(params[0])
                    qkv_split_shapes = self._muon_qkv_split_shapes.get(params[0])
                    assert all(self._muon_split_sizes.get(p) == split_sizes for p in params)
                    assert all(self._muon_qkv_split_shapes.get(p) == qkv_split_shapes for p in params)
                    newton_schulz_func = self._newton_schulz_func
                    if split_sizes is not None:
                        newton_schulz_func = partial(
                            _muonsplit_newton_schulz,
                            newton_schulz_func=self._newton_schulz_func,
                            split_sizes=split_sizes,
                            fp32_scaling=fp32_update_scaling,
                            adjust_lr=group["adjust_lr"],
                            extra_scale_factor=group.get("extra_scale_factor", 0.2),
                        )
                    elif qkv_split_shapes is not None:
                        newton_schulz_func = partial(
                            _muon_qkv_newton_schulz,
                            newton_schulz_func=self._newton_schulz_func,
                            qkv_split_shapes=qkv_split_shapes,
                            fp32_scaling=fp32_update_scaling,
                            adjust_lr=group["adjust_lr"],
                            extra_scale_factor=group.get("extra_scale_factor", 0.2),
                        )

                    ns_output_dtype = self._newton_schulz_output_dtype
                    if ns_output_dtype is not None:
                        if fp32_update_scaling and (split_sizes is not None or qkv_split_shapes is not None):
                            ns_output_dtype = torch.float32
                        if split_sizes is not None and sum(split_sizes) < params[0].shape[-2]:
                            # Split control-row padding retains the pre-NS dtype.
                            input_dtype = torch.float32 if self._muon_options[0] == "ema" else torch.bfloat16
                            ns_output_dtype = torch.promote_types(ns_output_dtype, input_dtype)

                    is_remainder = len(params) < group_world_size
                    # When all-to-all is disabled, every sharded batch uses AGRS. Otherwise remainder
                    # batches follow the configured strategy: current AGRS behavior or the original
                    # zero-padded all-to-all behavior.
                    use_agrs = (
                        (not self._enable_all2all or (is_remainder and self._remainder_strategy == "agrs"))
                        and sharded_tensor_dim is not None
                        and group_process_group is not None
                    )

                    if use_agrs:
                        # AG+RS path: handles remainder batches and all-to-all-disabled clusters
                        yield AsyncTask(
                            muon_update_batch_async(
                                X=params,
                                G=gradients,
                                M=momentums,
                                M_host=host_momentums,
                                lr=lr,
                                lr_ratio=lr_ratios[0],
                                momentum=mu,
                                weight_decay=weight_decay,
                                epsilon=epsilon,
                                nesterov=nesterov,
                                flatten=flatten,
                                newton_schulz_func=newton_schulz_func,
                                comm_strategy="agrs",
                                ns_output_dtype=ns_output_dtype,
                                shard_dim=sharded_tensor_dim,
                                process_group=group_process_group,
                                num_experts=ns_num_experts,
                                pre_orthogonalize_fn=self._pre_orthogonalize_fn,
                                fp32_update_scaling=fp32_update_scaling,
                                extra_scale_factor=update_extra_scale,
                                update_observer=getattr(self, "_update_observer", None),
                            )
                        )

                    else:
                        # Non-AGRS path. Remainder batches using ``pad_all2all`` are padded to
                        # ``group_world_size`` by ``muon_update_batch_async``.
                        if skip_communication:
                            comm_strategy: Literal["agrs", "subgroup_allgather", "all_to_all", "local"] = "local"
                            comm_pg: ProcessGroup | None = None
                        elif use_subgroup_allgather:
                            comm_strategy = "subgroup_allgather"
                            comm_pg = subgroup_process_group
                        elif sharded_tensor_dim is not None:
                            comm_strategy = "all_to_all"
                            comm_pg = group_process_group
                        else:
                            comm_strategy = "local"
                            comm_pg = group_process_group

                        yield AsyncTask(
                            muon_update_batch_async(
                                X=params,
                                G=gradients,
                                M=momentums,
                                M_host=host_momentums,
                                batch_size=group_world_size,
                                lr=lr,
                                lr_ratio=lr_ratios[0],
                                momentum=mu,
                                weight_decay=weight_decay,
                                epsilon=epsilon,
                                nesterov=nesterov,
                                flatten=flatten,
                                newton_schulz_func=newton_schulz_func,
                                comm_strategy=comm_strategy,
                                shard_dim=sharded_tensor_dim,
                                process_group=comm_pg,
                                num_experts=ns_num_experts,
                                pre_orthogonalize_fn=self._pre_orthogonalize_fn,
                                fp32_update_scaling=fp32_update_scaling,
                                extra_scale_factor=update_extra_scale,
                                update_observer=getattr(self, "_update_observer", None),
                            )
                        )

    def _create_adamw_tasks(
        self,
        param_groups: list[dict],
        algo_name: str = "adamw",
    ) -> Generator["AsyncTask", None, None]:
        """Helper function to generate AsyncTask objects for AdamW updates."""
        for group in param_groups:
            assert group["algorithm"] == algo_name

            # Get parameters and optimizer states
            params = [p for p in group["params"] if p.grad is not None]

            if not params:
                continue

            gradients = [p.grad for p in params]
            states = [self._get_or_initialize_state(p, algo_name) for p in params]

            local_params = maybe_to_local(params)
            momentums = maybe_to_local([s["momentum"] for s in states])
            variances = maybe_to_local([s["variance"] for s in states])
            host_momentums = None
            host_variances = None
            if self._swap_optimizer:
                host_momentums = momentums
                host_variances = variances
                momentums = [m.to(p.device, non_blocking=True) for m, p in zip(momentums, local_params)]
                variances = [v.to(p.device, non_blocking=True) for v, p in zip(variances, local_params)]

            # Scalar hyperparameters: NPU requires them on the parameter
            # device (a CPU scalar tensor trips the NPU device check);
            # CUDA keeps the base CPU-scalar semantics unchanged.
            _scalar_device = local_params[0].device if get_device() == "npu" else None
            lr = torch.tensor(group["lr"], device=_scalar_device)
            beta1 = torch.tensor(group["beta1"], device=_scalar_device)
            beta2 = torch.tensor(group["beta2"], device=_scalar_device)
            weight_decay = torch.tensor(group["weight_decay"], device=_scalar_device)
            epsilon = group["epsilon"]  # Keep as float

            step = group["step"]  # Keep as int

            update_fn = adamw_update_foreach_async if group.get("adamw_foreach", True) else adamw_update_serial_async
            yield AsyncTask(
                update_fn(
                    X=local_params,
                    G=maybe_to_local(gradients),
                    M=momentums,
                    V=variances,
                    M_host=host_momentums,
                    V_host=host_variances,
                    lr=lr,
                    beta1=beta1,
                    beta2=beta2,
                    weight_decay=weight_decay,
                    step=step,
                    epsilon=epsilon,
                )
            )


def muon_update_batch_async(
    X: list[Tensor],  # Model weights (modified in place)
    G: list[Tensor],  # Gradient
    M: list[Tensor],  # Momentum buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    lr_ratio: float,  # Pre-computed lr adjustment ratio
    momentum: float | Tensor,  # Momentum factor
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    epsilon: float,  # Epsilon (scalar; Newton-Schulz uses clamp_min, which rejects a CPU tensor)
    nesterov: bool,  # Whether to use Nesterov momentum
    flatten: bool,  # Whether to flatten 3D+ tensors to 2D
    newton_schulz_func: Callable,  # Newton-Schulz function for orthogonalization
    comm_strategy: Literal["agrs", "subgroup_allgather", "all_to_all", "local"],
    shard_dim: int | None = None,  # Shard dimension for DTensor (if applicable)
    process_group: ProcessGroup | None = None,  # Unified process group for communication
    num_experts: int = 1,  # Number of experts for MoE models
    batch_size: int | None = None,  # If set, pad X/G/M to this size with zeros
    pre_orthogonalize_fn: Callable | None = None,
    fp32_update_scaling: bool = False,
    extra_scale_factor: float = 1.0,
    ns_output_dtype: torch.dtype | None = None,
    update_observer: Callable | None = None,
    M_host: list[Tensor] | None = None,
) -> Generator[None, None, None]:
    """Batched version of Muon update.

    Batch size should be equal to number of GPUs. All tensors in a batch should have identical shape, sharding, and
    dtype. Identical hyperparameters are used for all tensors in the batch.

    The ``comm_strategy`` parameter determines the communication pattern:
    - ``"agrs"``: All-Gather + Reduce-Scatter. Handles partial batches (fewer params than ranks) and
      full batches when all-to-all is disabled (``enable_all2all=False``).
    - ``"subgroup_allgather"``: Sub-group all-gather for MoE experts spanning a sub-group of ranks.
    - ``"all_to_all"``: All-to-all exchange for evenly/unevenly sharded tensors.
    - ``"local"``: No sharding; each rank orthogonalizes locally and optionally all-gathers.
    """
    if batch_size is not None:
        X = pad_batch(X, batch_size)
        G = pad_batch(G, batch_size)
        M = pad_batch(M, batch_size)

    world_size = process_group.size() if process_group is not None else 1

    assert len(X) == len(G)
    assert len(X) == len(M)
    if comm_strategy == "agrs":
        assert len(X) <= world_size, f"AGRS requires batch size <= world_size, got {len(X)} > {world_size}"
    elif comm_strategy == "subgroup_allgather":
        assert len(X) == 1, "subgroup_allgather expects a single-element batch"
    else:
        assert len(X) == world_size

    # Update momentum and compute the inputs for orthogonalization
    prepare_update = muon_update_pre_orthogonalize if pre_orthogonalize_fn is None else pre_orthogonalize_fn
    U = prepare_update(
        G=maybe_to_local(G),
        M=maybe_to_local(M),
        momentum=momentum,
        nesterov=nesterov,
    )

    if M_host is not None:
        for host, updated in zip(M_host, maybe_to_local(M)):
            host.copy_(updated, non_blocking=True)

    # Orthogonalize — dispatch to the appropriate communication strategy
    if comm_strategy == "agrs":
        assert shard_dim is not None, "shard_dim must be provided for AGRS path"
        assert process_group is not None, "process_group must be provided for AGRS path"
        assert isinstance(X[0], DTensor), "X should contain DTensors"
        assert not isinstance(U[0], DTensor), "U should contain local shards"
        U = yield from _agrs_orthogonalize(
            U,
            shard_dim,
            X[0].size(shard_dim),
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
            ns_output_dtype,
        )
    elif comm_strategy == "subgroup_allgather":
        assert shard_dim is not None, "shard_dim must be provided for subgroup_allgather path"
        assert process_group is not None, "process_group must be provided for subgroup_allgather path"
        assert isinstance(X[0], DTensor), "X should contain DTensors"
        assert not isinstance(U[0], DTensor), "U should contain local shards"
        U = yield from _subgroup_orthogonalize(
            U,
            shard_dim,
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
        )
    elif comm_strategy == "all_to_all":
        assert shard_dim is not None, "shard_dim must be provided for all_to_all path"
        assert process_group is not None, "process_group must be provided for all_to_all path"
        assert isinstance(X[0], DTensor), "X should contain DTensors"
        assert not isinstance(U[0], DTensor), "U should contain local shards"
        U = yield from _all_to_all_orthogonalize(
            U,
            X[0].size(shard_dim),
            shard_dim,
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
        )
    else:  # "local"
        U = yield from _local_orthogonalize(
            U,
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
        )

    if fp32_update_scaling:
        observe = None if update_observer is None else lambda values, quantity: update_observer(X, values, quantity)
        muon_update_post_orthogonalize_fp32(
            maybe_to_local(X), U, lr, lr_ratio, extra_scale_factor, weight_decay, update_observer=observe
        )
        return

    # Compute adjusted learning rate
    adjusted_lr = lr * lr_ratio

    # Update model parameters with orthogonalized output
    muon_update_post_orthogonalize(
        X=maybe_to_local(X),
        U=U,
        base_lr=lr,
        adjusted_lr=adjusted_lr,
        weight_decay=weight_decay,
    )


def _agrs_orthogonalize(
    U: list[Tensor],
    shard_dim: int,
    global_shard_dim_size: int,
    process_group: ProcessGroup,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: float,
    num_experts: int,
    ns_output_dtype: torch.dtype | None = None,
) -> Generator[None, None, list[Tensor]]:
    R = len(U)
    W = process_group.size()
    device_rank = process_group.rank()

    my_local_size = U[0].size(shard_dim)
    padded_shard_size = (global_shard_dim_size + W - 1) // W

    # Phase 1: All-Gather — pad local shards to uniform size, then gather.
    need_pad = my_local_size < padded_shard_size
    if need_pad:
        pad_amount = padded_shard_size - my_local_size
        pad_shape = list(U[0].shape)
        pad_shape[shard_dim] = pad_amount
        padding = torch.zeros(pad_shape, dtype=U[0].dtype, device=U[0].device)
        U_padded = [torch.cat([u, padding], dim=shard_dim) for u in U]
    else:
        U_padded = U

    padded_shard_shape = list(U[0].shape)
    padded_shard_shape[shard_dim] = padded_shard_size

    U_stacked = torch.stack(U_padded)  # (R, *padded_shard_shape)
    ag_output = torch.empty((W * R,) + tuple(padded_shard_shape), dtype=U[0].dtype, device=U[0].device)

    work = dist.all_gather_into_tensor(ag_output, U_stacked.contiguous(), group=process_group, async_op=True)
    yield  # Yield point 1: overlap with other async work
    work.wait()  # type: ignore[union-attr]
    del U_stacked, U_padded

    # Reconstruct R full parameters from gathered shards.
    ag_reshaped = ag_output.view(W, R, *padded_shard_shape)

    if shard_dim == 0:
        # (W, R, padded_shard_size, ...) → (R, W, padded_shard_size, ...) → (R, W*padded_shard_size, ...)
        full_params = ag_reshaped.permute(1, 0, *range(2, ag_reshaped.ndim)).flatten(1, 2)
    else:
        perm = list(range(ag_reshaped.ndim))
        perm.remove(0)
        perm.insert(shard_dim + 1, 0)
        full_params = ag_reshaped.permute(perm).flatten(shard_dim + 1, shard_dim + 2)
    # full_params shape: (R, *full_padded_shape) — may include trailing padding

    # Strip padding to get the true global size
    full_params = full_params.narrow(shard_dim + 1, 0, global_shard_dim_size)
    del ag_reshaped, ag_output

    # Phase 2: Selective Newton-Schulz — each rank orthogonalizes a subset.
    ns_results = []
    for i in range(R):
        if i % W == device_rank:
            ns_results.append(
                muon_update_newton_schulz(
                    full_params[i],
                    newton_schulz_func=newton_schulz_func,
                    flatten=flatten,
                    epsilon=epsilon,
                    num_experts=num_experts,
                )
            )
        else:
            ns_results.append(torch.zeros_like(full_params[i], dtype=ns_output_dtype))

    del full_params

    # Phase 3: Reduce-Scatter — pad NS results back to W * padded_shard_size,
    # then reduce-scatter into equal chunks.
    ns_stacked = torch.stack(ns_results)  # (R, *full_shape)
    del ns_results

    # Pad back along shard_dim to make it divisible into W equal chunks
    pad_total = W * padded_shard_size - global_shard_dim_size
    if pad_total > 0:
        pad_shape = list(ns_stacked.shape)
        pad_shape[shard_dim + 1] = pad_total  # +1 because dim 0 is R
        padding = torch.zeros(pad_shape, dtype=ns_stacked.dtype, device=ns_stacked.device)
        ns_stacked = torch.cat([ns_stacked, padding], dim=shard_dim + 1)

    # Split the padded full dimension into (W, padded_shard_size) for reduce-scatter
    new_shape = list(ns_stacked.shape)
    new_shape[shard_dim + 1 : shard_dim + 2] = [W, padded_shard_size]
    rs_input = ns_stacked.view(new_shape)

    # Move the W dimension to front for reduce_scatter_tensor
    w_pos = shard_dim + 1
    perm = [w_pos] + list(range(0, w_pos)) + list(range(w_pos + 1, rs_input.ndim))
    rs_input = rs_input.permute(perm).contiguous()
    del ns_stacked

    # Flatten trailing dims: (W, R*padded_shard_numel) for reduce_scatter
    rs_flat_in = rs_input.reshape(W, -1)
    rs_flat_out = torch.empty(rs_flat_in.shape[1], dtype=rs_flat_in.dtype, device=rs_flat_in.device)

    work = dist.reduce_scatter_tensor(
        rs_flat_out,
        rs_flat_in.reshape(-1),
        op=dist.ReduceOp.SUM,
        group=process_group,
        async_op=True,
    )
    yield  # Yield point 2: overlap with other async work
    work.wait()  # type: ignore[union-attr]

    # Unpack and strip padding to get true local shards
    result = list(rs_flat_out.view(R, *padded_shard_shape).unbind(0))
    if need_pad:
        result = [r.narrow(shard_dim, 0, my_local_size) for r in result]
    return result


def _subgroup_orthogonalize(
    U: list[Tensor],
    shard_dim: int,
    process_group: ProcessGroup,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: float,
    num_experts: int,
) -> Generator[None, None, list[Tensor]]:
    # Sub-group all-gather path: reconstruct a complete expert from a small
    # group of FSDP ranks that together hold all shards of one expert, then
    # orthogonalize locally and slice back.  No global all-to-all needed.
    subgroup_size = process_group.size()
    subgroup_rank = process_group.rank()
    assert len(U) == 1, "Sub-group all-gather expects world_size=1 (no batch padding)"
    local_shard = U[0]

    # All-gather within sub-group to reconstruct full expert
    gathered = torch.empty(
        (subgroup_size,) + local_shard.shape,
        dtype=local_shard.dtype,
        device=local_shard.device,
    )

    work = dist.all_gather_into_tensor(gathered, local_shard.contiguous(), group=process_group, async_op=True)
    yield
    work.wait()  # type: ignore[union-attr]

    # Reconstruct full expert along shard_dim
    if shard_dim == 0:
        full_expert = gathered.flatten(0, 1)
    else:
        full_expert = torch.cat(gathered.unbind(0), dim=shard_dim)

    # Orthogonalize (num_experts=1: we reconstructed exactly one expert)
    full_expert = muon_update_newton_schulz(
        full_expert,
        newton_schulz_func=newton_schulz_func,
        flatten=flatten,
        epsilon=epsilon,
        num_experts=num_experts,
    )

    # Slice back to local shard — no reverse communication needed
    shard_size = full_expert.size(shard_dim) // subgroup_size
    return [full_expert.narrow(shard_dim, subgroup_rank * shard_size, shard_size)]


def _all_to_all_orthogonalize(
    U: list[Tensor],
    global_shard_dim_size: int,
    shard_dim: int,
    process_group: ProcessGroup,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: float,
    num_experts: int,
) -> Generator[None, None, list[Tensor]]:
    world_size = process_group.size()
    device_rank = process_group.rank()
    if global_shard_dim_size >= world_size and global_shard_dim_size % world_size == 0:
        # Standard path: use all-to-all for evenly sharded tensors
        # Pack the list of shards into a single contiguous tensor
        # U is currently [Shard_for_Rank0, Shard_for_Rank1, ...]
        # Stack creates shape: (World_Size, *Shard_Shape)
        U_packed = torch.stack(U)

        # Allocate buffer to receive parts of the "Single Matrix"
        # Shape: (World_Size, *Shard_Shape)
        single_matrix_parts = torch.empty_like(U_packed)

        # Perform optimized All-to-All
        # This sends one large contiguous buffer instead of many small ones
        work = dist.all_to_all_single(single_matrix_parts, U_packed, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]
        del U_packed

        # Reconstruct the full matrix
        # single_matrix_parts has shape (World_Size, D0, D1...)
        if shard_dim == 0:
            # Optimization: If sharded on dim 0, we can simply flatten the batch dim
            # to reconstruct the full matrix. This is a Zero-Copy View.
            single_matrix = single_matrix_parts.flatten(0, 1)
        else:
            # General case (e.g., Col-wise sharding): We must concatenate along shard_dim.
            # This requires a memory copy.
            single_matrix = torch.cat(single_matrix_parts.unbind(0), dim=shard_dim)

        # 5. Perform Newton-Schulz Orthogonalization
        single_matrix = muon_update_newton_schulz(
            single_matrix,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            num_experts=num_experts,
        )
        del single_matrix_parts

        # Prepare to scatter results back
        if shard_dim == 0:
            # Optimization: View back to (World_Size, Shard_Size, ...)
            # This is a Zero-Copy View.
            single_matrix_shards_packed = single_matrix.view(world_size, -1, *single_matrix.shape[1:])
        else:
            # General case: Split back into chunks and stack them.
            # We use stack to ensure the output is contiguous (World_Size, ...) for NCCL
            single_matrix_shards_packed = torch.stack(single_matrix.chunk(world_size, dim=shard_dim))

        # Ensure contiguity is preserved (crucial for NCCL)
        if not single_matrix_shards_packed.is_contiguous():
            single_matrix_shards_packed = single_matrix_shards_packed.contiguous()

        # Allocate buffer for receiving updated gradients
        U_packed_back = torch.empty_like(single_matrix_shards_packed)

        # Perform optimized All-to-All (Scatter back)
        work = dist.all_to_all_single(U_packed_back, single_matrix_shards_packed, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]

        # Unpack back to list form for the post-processing function
        # unbind(0) is a view operation (slicing)
        return list(U_packed_back.unbind(0))

    else:
        # Uneven sharding path: use all-to-all with padding to handle uneven shards.
        # Each rank still only orthogonalizes one matrix (no redundant computation).

        # Calculate padded shard size (ceil division) so all ranks have same-sized tensors
        padded_shard_size = (global_shard_dim_size + world_size - 1) // world_size

        # Compute true local sizes for each rank using DTensor's sharding logic
        local_sizes = []
        for r in range(world_size):
            start = r * padded_shard_size
            end = min((r + 1) * padded_shard_size, global_shard_dim_size)
            local_sizes.append(max(0, end - start))

        # Pad all local shards to the same size for uniform all-to-all
        U_padded = []
        for u in U:
            current_size = u.size(shard_dim)

            if current_size < padded_shard_size:
                pad_size = padded_shard_size - current_size
                pad_shape = list(u.shape)
                pad_shape[shard_dim] = pad_size
                padding = torch.zeros(pad_shape, dtype=u.dtype, device=u.device)
                u_padded = torch.cat([u, padding], dim=shard_dim)

            else:
                u_padded = u

            U_padded.append(u_padded)

        # Stack into single tensor: (world_size, padded_shard_size, ...)
        U_packed = torch.stack(U_padded)
        del U_padded
        single_matrix_parts = torch.empty_like(U_packed)

        # All-to-all: each rank sends its shard of each matrix, receives all shards of one matrix
        work = dist.all_to_all_single(single_matrix_parts, U_packed, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]
        del U_packed

        # Reconstruct the full matrix by unpadding and concatenating
        if shard_dim == 0:
            # Flatten then unpad: total padded size = world_size * padded_shard_size
            single_matrix = single_matrix_parts.flatten(0, 1).narrow(0, 0, global_shard_dim_size)

        else:
            # General case: unpad each shard then concatenate
            shards = []
            for r in range(world_size):
                true_size = local_sizes[r]

                if true_size > 0:
                    shards.append(single_matrix_parts[r].narrow(shard_dim, 0, true_size))

            single_matrix = torch.cat(shards, dim=shard_dim)

        # Orthogonalize
        single_matrix = muon_update_newton_schulz(
            single_matrix,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            num_experts=num_experts,
        )
        del single_matrix_parts

        # Split back into padded shards for all-to-all scatter
        if shard_dim == 0:
            # Pad back to world_size * padded_shard_size, then view
            pad_total = world_size * padded_shard_size - global_shard_dim_size

            if pad_total > 0:
                pad_shape = list(single_matrix.shape)
                pad_shape[0] = pad_total
                padding = torch.zeros(pad_shape, dtype=single_matrix.dtype, device=single_matrix.device)
                single_matrix_padded = torch.cat([single_matrix, padding], dim=0)

            else:
                single_matrix_padded = single_matrix

            single_matrix_shards_packed = single_matrix_padded.view(
                world_size, padded_shard_size, *single_matrix.shape[1:]
            )

        else:
            # General case: split and pad each shard
            shards_padded = []
            offset = 0

            for r in range(world_size):
                true_size = local_sizes[r]

                if true_size > 0:
                    shard = single_matrix.narrow(shard_dim, offset, true_size)
                    offset += true_size

                    # Pad to padded_shard_size if needed
                    if true_size < padded_shard_size:
                        pad_shape = list(shard.shape)
                        pad_shape[shard_dim] = padded_shard_size - true_size
                        padding = torch.zeros(pad_shape, dtype=shard.dtype, device=shard.device)
                        shard = torch.cat([shard, padding], dim=shard_dim)

                else:
                    # Create zero-padded shard
                    shape = list(single_matrix.shape)
                    shape[shard_dim] = padded_shard_size
                    shard = torch.zeros(shape, dtype=single_matrix.dtype, device=single_matrix.device)

                shards_padded.append(shard)

            single_matrix_shards_packed = torch.stack(shards_padded)

        if not single_matrix_shards_packed.is_contiguous():
            single_matrix_shards_packed = single_matrix_shards_packed.contiguous()

        U_packed_back = torch.empty_like(single_matrix_shards_packed)

        # All-to-all scatter back
        work = dist.all_to_all_single(U_packed_back, single_matrix_shards_packed, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]

        # Unpad and unpack to list form
        my_size = local_sizes[device_rank]
        U_result = []
        for i in range(world_size):
            shard = U_packed_back[i]

            if my_size > 0 and my_size < padded_shard_size:
                shard = shard.narrow(shard_dim, 0, my_size)

            elif my_size == 0:
                shape = list(shard.shape)
                shape[shard_dim] = 0
                shard = torch.empty(shape, dtype=shard.dtype, device=shard.device)

            U_result.append(shard)

        return U_result


def _local_orthogonalize(
    U: list[Tensor],
    process_group: ProcessGroup | None,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: float,
    num_experts: int,
) -> Generator[None, None, list[Tensor]]:
    world_size = process_group.size() if process_group is not None else 1
    device_rank = process_group.rank() if process_group is not None else 0
    # Matrices are not sharded, so we can directly orthogonalize
    # Get a single matrix corresponding to this device
    single_matrix = U[device_rank]
    assert not isinstance(single_matrix, DTensor)

    single_matrix = muon_update_newton_schulz(
        single_matrix,
        newton_schulz_func=newton_schulz_func,
        flatten=flatten,
        epsilon=epsilon,
        num_experts=num_experts,
    )

    if process_group is not None and process_group.size() > 1:
        # Ensure input is contiguous
        input_tensor = single_matrix.contiguous()

        # Create output buffer
        gathered_U = torch.empty(
            (world_size,) + input_tensor.shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        # Use efficient all_gather
        work = dist.all_gather_into_tensor(gathered_U, input_tensor, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]

        # Unbind to list for compatibility
        return list(gathered_U.unbind(0))

    else:
        # Single GPU case, no need to gather
        assert world_size == 1
        return [single_matrix]


def adamw_update_foreach_async(
    X: list[Tensor],  # Model weights (modified in place)
    G: list[Tensor],  # Gradient
    M: list[Tensor],  # Momentum buffer (modified in place)
    V: list[Tensor],  # Variance buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    beta1: Tensor,  # Beta 1 (scalar tensor)
    beta2: Tensor,  # Beta 2 (scalar tensor)
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    step: int,
    epsilon: float,
    M_host: list[Tensor] | None = None,
    V_host: list[Tensor] | None = None,
) -> Generator[None, None, None]:
    """Async wrapper around foreach AdamW update."""
    adamw_update_foreach(X, G, M, V, lr, beta1, beta2, weight_decay, step, epsilon)
    if M_host is not None and V_host is not None:
        for host, updated in zip(M_host + V_host, M + V):
            host.copy_(updated, non_blocking=True)
    yield


def adamw_update_serial_async(
    X: list[Tensor],
    G: list[Tensor],
    M: list[Tensor],
    V: list[Tensor],
    lr: Tensor,
    beta1: Tensor,
    beta2: Tensor,
    weight_decay: Tensor,
    step: int,
    epsilon: float,
    M_host: list[Tensor] | None = None,
    V_host: list[Tensor] | None = None,
) -> Generator[None, None, None]:
    """Run AdamW fallback updates one parameter at a time to bound
    temporaries."""
    for param, grad, momentum, variance in zip(X, G, M, V):
        adamw_update(param, grad, momentum, variance, lr, beta1, beta2, weight_decay, step, epsilon)
    if M_host is not None and V_host is not None:
        for host, updated in zip(M_host + V_host, M + V):
            host.copy_(updated, non_blocking=True)
    yield


def muon_update_pre_orthogonalize(
    G: list[Tensor],
    M: list[Tensor],
    momentum: float | Tensor,
    nesterov: bool,
) -> list[Tensor]:
    """Update momentum with gradient and compute the input to
    orthogonalization."""
    dtype = M[0].dtype
    G = [g.to(dtype=dtype) for g in G]

    # Update momentum with new gradient
    torch._foreach_mul_(M, momentum)
    torch._foreach_add_(M, G)

    U: Sequence[Tensor]
    if nesterov:
        U = torch._foreach_mul(M, momentum)
        torch._foreach_add_(U, G)
    else:
        U = M

    # Convert to bfloat16 before communication
    U = [u.to(dtype=torch.bfloat16) for u in U]

    return U


def muon_update_post_orthogonalize(
    X: list[Tensor],
    U: list[Tensor],
    base_lr: Tensor,
    adjusted_lr: Tensor,
    weight_decay: Tensor,
):
    """Apply weight decay and weight update after orthogonalization."""
    # Apply weight decay
    torch._foreach_mul_(X, 1 - base_lr * weight_decay)

    # Weight update
    torch._foreach_mul_(U, adjusted_lr)
    torch._foreach_sub_(X, U)


def muon_update_newton_schulz(
    X: Tensor,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: float,
    num_experts: int = 1,
) -> Tensor:
    """Flatten the input tensor if needed and call the Newton-Schulz
    function."""
    original_shape = X.shape
    if flatten and X.ndim >= 3:
        # Flatten 3D+ tensors to 2D matrix
        X = X.flatten(start_dim=1)
    elif X.ndim >= 4:
        # Given 4D+ batch, flatten to 3D batch
        X = X.flatten(end_dim=-3)

    return newton_schulz_func(X, epsilon=epsilon, num_experts=num_experts).reshape(original_shape)


def _muonsplit_newton_schulz(
    X: Tensor,
    epsilon: float | Tensor,
    num_experts: int,
    *,
    newton_schulz_func: Callable,
    split_sizes: tuple[int, ...],
    adjust_lr: Literal["rms_norm", "spectral_norm", "none"],
    extra_scale_factor: float = 0.2,
    fp32_scaling: bool = False,
) -> Tensor:
    """Orthogonalize and scale unequal logical row blocks independently."""
    if X.ndim != 2 or num_experts != 1:
        raise ValueError(f"MuonSplit expects one 2D matrix, got shape={tuple(X.shape)}, num_experts={num_experts}")

    logical_rows = sum(split_sizes)
    if logical_rows > X.size(-2):
        raise ValueError(f"MuonSplit sizes {split_sizes} exceed input shape {tuple(X.shape)}")

    chunks = X.narrow(-2, 0, logical_rows).split(split_sizes, dim=-2)
    chunks_by_size: dict[int, list[tuple[int, Tensor]]] = defaultdict(list)
    for index, (size, chunk) in enumerate(zip(split_sizes, chunks)):
        chunks_by_size[size].append((index, chunk))

    results: dict[int, Tensor] = {}
    for size, indexed_chunks in chunks_by_size.items():
        batch = torch.cat([chunk for _, chunk in indexed_chunks], dim=-2)
        batch = newton_schulz_func(batch, epsilon=epsilon, num_experts=len(indexed_chunks))
        if fp32_scaling:
            batch = batch.float()
            batch.mul_(_get_muon_lr_ratio(size, X.size(-1), adjust_lr, 1.0))
            if adjust_lr == "rms_norm":
                batch.mul_(extra_scale_factor)
        else:
            lr_ratio = _get_muon_lr_ratio(size, X.size(-1), adjust_lr, extra_scale_factor)
            if lr_ratio != 1.0:
                batch.mul_(lr_ratio)
        for (index, _), result in zip(indexed_chunks, batch.split(size, dim=-2)):
            results[index] = result

    output = torch.cat([results[index] for index in range(len(split_sizes))], dim=-2)
    if logical_rows < X.size(-2):
        padding = torch.zeros_like(X.narrow(-2, logical_rows, X.size(-2) - logical_rows))
        output = torch.cat([output, padding], dim=-2)
    return output


def _muon_qkv_newton_schulz(
    X: Tensor,
    epsilon: float | Tensor,
    num_experts: int,
    *,
    newton_schulz_func: Callable,
    qkv_split_shapes: tuple[int, int, int],
    adjust_lr: Literal["rms_norm", "spectral_norm", "none"],
    extra_scale_factor: float = 0.2,
    fp32_scaling: bool = False,
) -> Tensor:
    """Orthogonalize head-interleaved Q, K, and V as role-gathered matrices.

    The weight rows repeat ``(q_rows, k_rows, v_rows)`` once per query group.
    All Q blocks are gathered into one matrix and orthogonalized together; K and V
    are handled the same way. The spectral scale uses the gathered matrix shape.
    """
    if X.ndim != 2 or num_experts != 1:
        raise ValueError(
            f"QKV Muon split expects one 2D matrix, got shape={tuple(X.shape)}, num_experts={num_experts}"
        )
    if len(qkv_split_shapes) != 3 or any(size <= 0 for size in qkv_split_shapes):
        raise ValueError(f"Invalid QKV split shapes: {qkv_split_shapes}")

    rows, cols = X.shape
    group_rows = sum(qkv_split_shapes)
    if rows % group_rows != 0:
        raise ValueError(f"QKV split {qkv_split_shapes} does not tile shape {tuple(X.shape)}")
    num_groups = rows // group_rows
    grouped = X.view(num_groups, group_rows, cols)
    restored: list[Tensor] = []
    for part in grouped.split(qkv_split_shapes, dim=1):
        matrix = part.reshape(num_groups * part.shape[1], cols)
        orth = newton_schulz_func(matrix, epsilon=epsilon, num_experts=1)
        if fp32_scaling:
            orth = orth.float().mul(_get_muon_lr_ratio(matrix.shape[-2], matrix.shape[-1], adjust_lr, 1.0))
            if adjust_lr == "rms_norm":
                orth.mul_(extra_scale_factor)
        else:
            lr_ratio = _get_muon_lr_ratio(matrix.shape[-2], matrix.shape[-1], adjust_lr, extra_scale_factor)
            if lr_ratio != 1.0:
                orth = orth.mul(lr_ratio)
        restored.append(orth.view(num_groups, part.shape[1], cols))
    return torch.cat(restored, dim=1).reshape(rows, cols)


class _CUDAGraphNewtonSchulz:
    """Cache local Newton-Schulz graphs for the lifetime of one optimizer."""

    def __init__(self):
        self.graphs: dict[tuple, tuple[torch.cuda.CUDAGraph, Tensor, Tensor, Tensor]] = {}

    def __call__(self, value: Tensor, epsilon: float = 1e-7, num_experts: int = 1) -> Tensor:
        if not value.is_cuda:
            return zeropower_via_newtonschulz5(value, epsilon, num_experts)
        with torch.cuda.device(value.device):
            stream = torch.cuda.current_stream()
            key = (value.shape, value.stride(), value.dtype, value.device, epsilon, num_experts, stream.cuda_stream)
            entry = self.graphs.get(key)
            if entry is None:
                static_input = torch.empty_like(value)
                static_input.copy_(value)
                reference = zeropower_via_newtonschulz5(value, epsilon, num_experts)
                # The graph needs stable device storage for the scalar as well as the matrix.
                floor = torch.as_tensor(epsilon, device=value.device, dtype=torch.float32)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                    output = zeropower_via_newtonschulz5(static_input, floor, num_experts)
                graph.replay()
                if not torch.equal(reference, output):
                    raise RuntimeError("Captured Newton-Schulz output differs from eager")
                self.graphs[key] = (graph, static_input, output, floor)
            else:
                graph, static_input, output, _ = entry
                static_input.copy_(value)
                graph.replay()
            # The next replay overwrites the graph-owned output.
            return output.clone()


def zeropower_via_newtonschulz5(G: Tensor, epsilon: float | Tensor = 1e-7, num_experts: int = 1):
    """Newton-Schulz iteration to approximate the orthogonalization of X.

    This function handles both regular matrices and MoE expert weight matrices.
    For MoE models, each expert's weight matrix is orthogonalized independently,
    rather than orthogonalizing the concatenated large matrix.

    Unified algorithm for both cases:
    1. Reshape input to (num_experts, M, N) - for regular case this is (1, M, N)
    2. Apply Newton-Schulz iteration to each expert matrix independently using
       batch matrix multiplication
    3. Reshape back to original shape

    Mathematical equivalence:
    - num_experts=1:  X.view(1, M, N) -> process -> X.view(M, N)
      This is mathematically equivalent to processing X directly, but allows
      unified code path with the MoE case.
    - num_experts>1:  X.view(num_experts, M, N) -> process each expert -> X.view(num_experts*M, N)
      Each expert matrix is orthogonalized independently with its own spectral norm.

    Args:
        G: Input tensor to orthogonalize. Shape: (num_experts * M, N) for MoE,
           or (M, N) for regular matrices.
        epsilon: Small value to avoid division by zero.
        num_experts: Number of experts for MoE models. Default 1 for regular matrices.
            When > 1, the input is treated as concatenated expert matrices.
    """
    # Newton-Schulz constants - fixed coefficients for 5th order iteration
    ns_consts = [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ]

    # Compute the input scale in FP32 before converting to BF16.  Computing
    # the norm after the cast makes the normalization factor depend on BF16
    # quantization (and can noticeably distort small updates).
    G = G.float()
    original_shape = G.shape

    # Unified handling: reshape to (num_experts, M, N) for both cases
    # For regular case (num_experts=1), this adds a batch dimension of size 1
    N = G.size(-1)
    X = G.view(num_experts, -1, N)

    # Transpose if needed (when rows > cols) for numerical stability in NS iteration
    # This ensures X @ X.mT produces a smaller square matrix
    need_transpose = X.size(-2) > X.size(-1)
    if need_transpose:
        X = X.mT  # (num_experts, N, M) if rows > cols, else (num_experts, M, N)

    # Ensure spectral norm is at most 1 for each expert matrix independently
    # norm shape: (num_experts, 1, 1) - each expert has its own normalization factor
    norm = X.norm(dim=(-2, -1), keepdim=True)
    epsilon_tensor = torch.as_tensor(epsilon, device=norm.device, dtype=norm.dtype)
    norm = torch.maximum(norm, epsilon_tensor)
    X = (X / norm).to(dtype=torch.bfloat16)

    # Newton-Schulz iteration: orthogonalize each expert matrix
    # Using batch matrix multiplication (@) to process all experts in parallel
    for a, b, c in ns_consts:
        # A = X @ X^T: compute Gram matrix for each expert
        A = X @ X.mT  # shape: (num_experts, M, M) or (num_experts, N, N)
        # B = b * A + c * A @ A: polynomial combination for convergence
        B = b * A + c * (A @ A)
        # X = a * X + B @ X: update step
        X = a * X + B @ X

    # Undo transpose if applied
    if need_transpose:
        X = X.mT

    # Reshape back to original shape: (num_experts, M, N) -> (num_experts * M, N)
    X = X.view(original_shape)

    return X


# EMA/FP16 implementation adapted from IamMI's c190e6e848caaab30c4080208ea5e6dcfaa1a778.
def ema_momentum(G: list[Tensor], M: list[Tensor], momentum: float | Tensor, nesterov: bool) -> list[Tensor]:
    """EMA in FP32; communicate FP32 updates before the FP16 Polar Express
    iteration."""
    if any(buffer.dtype != torch.float32 for buffer in M):
        raise ValueError("EMA momentum requires FP32 momentum buffers")
    gradients = [gradient.float() for gradient in G]
    beta = float(momentum)
    torch._foreach_lerp_(M, gradients, 1 - beta)
    return list(torch._foreach_lerp(gradients, M, beta)) if nesterov else [buffer.clone() for buffer in M]


def muon_update_post_orthogonalize_fp32(
    X: list[Tensor],
    U: list[Tensor],
    base_lr: Tensor,
    lr_ratio: float,
    extra_scale_factor: float,
    weight_decay: Tensor,
    update_observer: Callable | None = None,
) -> None:
    """Apply shape scale, extra scale and learning rate sequentially in
    FP32."""
    torch._foreach_mul_(X, 1 - base_lr * weight_decay)
    updates = [update.float() for update in U]
    torch._foreach_mul_(updates, lr_ratio)
    torch._foreach_mul_(updates, extra_scale_factor)
    if update_observer is not None:
        update_observer(updates, "q")
    torch._foreach_mul_(updates, base_lr)
    if update_observer is not None:
        update_observer(updates, "u")
    torch._foreach_sub_(X, updates)


# Five-step Polar Express FP16 safety-adjusted coefficients; do not rescale again.
_POLAR_EXPRESS_FP16 = (
    (8.3016211071882, -23.542601255350114, 17.192445813932064),
    (4.147091189536151, -2.9426330142019665, 0.5376755640931676),
    (4.130021430252459, -2.9382132186728276, 0.5382772060875889),
    (4.061024755325337, -2.9206730787580946, 0.5409061714108644),
    (3.789967491110737, -2.826338524833549, 0.5466544182984341),
)


def fp16_polar_express_5(G: Tensor, epsilon: float = 1e-7, num_experts: int = 1):
    """Five Polar Express steps: FP32 norm -> FP16 iteration -> FP32 output.

    A single logical matrix uses addmm, matching Megatron's 2D path. Fused
    experts use baddbmm with an independent Frobenius norm per expert.
    """
    if G.ndim not in (2, 3) or num_experts < 1 or (G.numel() // G.shape[-1]) % num_experts:
        raise ValueError(f"Expected complete expert matrices, got {G.shape}, {num_experts=}")
    original_shape = G.shape
    X = G.float()
    if num_experts > 1 or G.ndim == 3:
        X = X.reshape(num_experts, -1, G.shape[-1])
    transpose = X.shape[-2] > X.shape[-1]
    if transpose:
        X = X.mT
    X = (X / X.norm(p=2, dim=(-2, -1), keepdim=True).clamp_min(epsilon)).half()
    # An outer autocast context must not select BF16 for the explicit FP16 NS.
    with torch.autocast(device_type=G.device.type, enabled=False):
        for a, b, c in _POLAR_EXPRESS_FP16:
            A = X @ X.mT
            if X.ndim == 2:
                B = torch.addmm(A, A, A, beta=b, alpha=c)
                X = torch.addmm(X, B, X, beta=a)
            else:
                B = torch.baddbmm(A, A, A, beta=b, alpha=c)
                X = torch.baddbmm(X, B, X, beta=a)
    X = X.float()
    if transpose:
        X = X.mT
    return X.reshape(original_shape)
