from __future__ import annotations

import importlib
import json
import os
import shutil
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
from typing import Any, List, Literal, cast

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.tensor import DTensor
from torch.nn.utils.clip_grad import _no_grad
from torch.utils._foreach_utils import (
    _device_has_foreach_support,
)

from xtuner.v1.config import FSDPConfig, OptimConfig
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.loss import LogProbContext
from xtuner.v1.model.base import (
    BaseModel,
    BatchForwardInfo,
    DataBatchInfo,
    ModelItem,
    ModelOutputs,
    XTunerBaseModelConfig,
)
from xtuner.v1.optim.muon import Muon
from xtuner.v1.patch import InterleavedShardLoadPlanner, InterleavedShardSavePlanner
from xtuner.v1.patch.xtuner_storage import (
    XtunerCacheWriter,
    _get_async_dcp_save_timeout,
)
from xtuner.v1.profiler.prober import ProberList
from xtuner.v1.utils import (
    get_device,
    get_logger,
    get_torch_device_module,
    log_rank0,
    profile_time_and_memory,
)
from xtuner.v1.utils.activation_offload import OffloadManager
from xtuner.v1.utils.dtensor import group_tensors_by_device_mesh_and_placements
from xtuner.v1.utils.gated_norm_checkpoint import check_gated_norm_metadata, write_gated_norm_metadata
from xtuner.v1.utils.grad_norm import cal_grad_norm, cal_grad_norm_from_groups
from xtuner.v1.utils.training_metrics import capture_gradients


class TrainStepInfo(DataBatchInfo, BatchForwardInfo):
    total_loss: float


logger = get_logger()
DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()

threading_lock = threading.Lock()


class CPUThreadTaskCoordinator:
    def __init__(self, futures, callback):
        self.futures = futures
        self.callback = callback
        self._completed_tasks = 0

        assert isinstance(self.futures, list), "futures should be a list"
        for future in futures:
            future.add_done_callback(self.task_done)

    def task_done(self, future):
        # To call the callback only when all futures are done
        with threading_lock:
            self._completed_tasks += 1
            if self._completed_tasks == len(self.futures):
                self._completed_tasks = 0
                if self.callback is not None:
                    self.callback(future)

    def wait(self):
        wait(self.futures)


class HFCheckpointLoader:
    def __init__(self, model_path, cache_dir=None, from_hub="huggingface"):
        self.model_path = model_path

        if "model.safetensors.index.json" in os.listdir(self.model_path):
            index_json = os.path.join(self.model_path, "model.safetensors.index.json")
            self.weight_map = json.load(open(index_json))["weight_map"]
            self.use_safetensors = True
        elif "model.bin.index.json" in os.listdir(self.model_path):
            index_json = os.path.join(self.model_path, "model.bin.index.json")
            self.weight_map = json.load(open(index_json))["weight_map"]
            self.use_safetensors = False
        elif "model.safetensors" in os.listdir(self.model_path):
            with safe_open(os.path.join(self.model_path, "model.safetensors"), framework="pt") as f:
                self.weight_map = dict.fromkeys(f.keys(), "model.safetensors")
            self.use_safetensors = True
        else:
            raise FileNotFoundError

        self.current_file = None
        self.buffer = None

    def load(self, key):
        if key not in self.weight_map:
            log_rank0.warning(f"{key} not in checkpoint.")
            return

        _file = self.weight_map[key]

        if self.use_safetensors:
            if self.current_file is None:
                self.buffer = safe_open(os.path.join(self.model_path, _file), framework="pt")
                self.current_file = _file

            if _file != self.current_file:
                self.buffer = safe_open(os.path.join(self.model_path, _file), framework="pt")
                self.current_file = _file
            weight = self.buffer.get_tensor(key)

        else:
            if self.current_file is None:
                self.buffer = torch.load(os.path.join(self.model_path, _file))
                self.current_file = _file

            if _file != self.current_file:
                self.buffer = torch.load(os.path.join(self.model_path, _file))

            weight = self.buffer[key]

        return weight


class TrainEngine:
    model: BaseModel
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler

    def __init__(
        self,
        model_cfg: XTunerBaseModelConfig,
        optim_cfg: OptimConfig,
        fsdp_cfg: FSDPConfig,
        intra_layer_micro_batch: int = 1,
    ) -> None:
        self.model_cfg = model_cfg
        self.optim_cfg = optim_cfg
        self.fsdp_cfg = fsdp_cfg
        self.model = self.build_model()
        self.optimizer = self.build_optimizer(optim_cfg)
        from xtuner.v1.module.longcat_ngram.optim import configure_ngram_optimizer

        configure_ngram_optimizer(self.model, self.optimizer)
        self._validate_fused_grad_clip_optimizer()
        self._defer_grad_clip_to_optimizer = False
        self._optimizer_grad_scale: torch.Tensor | None = None
        self._trainable_params = tuple(param for _, param in self.model.trainable_parameters())
        self._grad_norm_param_groups = group_tensors_by_device_mesh_and_placements(
            cast(List[DTensor], list(self._trainable_params))
        )
        self.intra_layer_micro_batch = intra_layer_micro_batch
        self._count = 0
        self.has_freeze_params = self.__has_freeze_params()
        self._async_checkpoint_pg: dist.ProcessGroup | None = None
        self._async_state_dict_cache: dict[str, Any] | None = None

    def __has_freeze_params(self) -> bool:
        has_freeze_params = False
        for param in self.model.parameters(recurse=True):
            if not param.requires_grad:
                has_freeze_params = True
                break
        return has_freeze_params

    def build_model(self) -> BaseModel:
        with torch.device("meta"):
            model = self.model_cfg.build()

        model = model.fully_shard(self.fsdp_cfg)

        if os.environ.get("XTUNER_FSDP_UNSHARD_ASYNC_OP", "0") == "1":
            model._set_unshard_async_op(True)  # type: ignore[attr-defined]
            log_rank0.info("[FSDP] unshard_async_op=True (all-gather on compute stream)")

        if dist.get_rank() == 0:
            log_rank0.info(model)
        return model

    def build_optimizer(self, optim_cfg: OptimConfig) -> torch.optim.Optimizer:
        return optim_cfg.build(self.model)

    def _validate_fused_grad_clip_optimizer(self) -> None:
        if not self.optim_cfg.fused_grad_clip:
            return
        if not getattr(self.optimizer, "_step_supports_amp_scaling", False):
            raise ValueError("fused_grad_clip requires an optimizer with fused AMP-scaling support")
        # Optimizer.load_state_dict() restores parameter-group arguments from
        # the checkpoint. A fused AdamW instance keeps its AMP-scaling support
        # flag even if a checkpoint silently changes ``fused`` to False, in
        # which case the deferred clipping path would fail only at step().
        fused_values = [group["fused"] for group in self.optimizer.param_groups if "fused" in group]
        if fused_values and not all(fused is True for fused in fused_values):
            raise ValueError("fused_grad_clip requires fused=True for every optimizer parameter group")

    @property
    def data_replicate_size(self) -> int:
        # todo: consider pp
        return self.fsdp_cfg.tp_size

    @torch.no_grad()
    def forward_only(self, seq_ctx: SequenceContext, loss_ctx: LogProbContext):
        output = self.model(seq_ctx=seq_ctx, loss_ctx={"lm": loss_ctx})  # type: ignore[call-overload]
        return output

    def grad_accumulation_steps(self, data_batches_len: int):
        intra_layer_micro_batch = self.intra_layer_micro_batch
        return data_batches_len // intra_layer_micro_batch

    def train_step(self, data_batches: list[ModelItem]) -> TrainStepInfo:
        """Perform a training step with the given data batches and mesh.

        Args:
            data_batches (List[Dict]): The input data batches for the training step.
        """
        self._maybe_precompute_float8_dynamic_scale_for_fsdp()

        intra_layer_micro_batch = self.intra_layer_micro_batch
        assert len(data_batches) % intra_layer_micro_batch == 0, (
            f"data_batches length {len(data_batches)} is not divisible by intra_layer_micro_batch {intra_layer_micro_batch}"
        )
        iters_per_step = self.grad_accumulation_steps(len(data_batches))

        fsdp_accumulation_no_sync = self.fsdp_cfg.gradient_accumulation_no_sync and iters_per_step > 1
        if self._count == 0:
            log_rank0.info(f"grad_accumulation_steps: {iters_per_step}")
            log_rank0.info(f"FSDP2 gradient accumulation no_sync: {fsdp_accumulation_no_sync}")
            self._count += 1

        micro_batch_iter = 0
        micro_batch_results = []

        data_batch_info = self.model.pre_micro_batch_forward(data_batches)
        total_loss = torch.zeros((), device=DEVICE)

        try:
            if fsdp_accumulation_no_sync:
                model = cast(Any, self.model)
                model.set_requires_gradient_sync(False)
                model.set_reshard_after_backward(False)

            for i in range(0, len(data_batches), intra_layer_micro_batch):
                is_last_micro_batch = micro_batch_iter == iters_per_step - 1
                if fsdp_accumulation_no_sync and is_last_micro_batch:
                    # FSDP2's no_sync equivalent. Non-final micro-batches keep
                    # full parameters and accumulate full gradients locally;
                    # the final backward performs the only gradient reduction
                    # and reshards parameters for the optimizer step.
                    model = cast(Any, self.model)
                    model.set_requires_gradient_sync(True)
                    model.set_reshard_after_backward(True)

                ProberList.set_micro_batch_iter(micro_batch_iter)
                micro_batch_iter += 1
                data_batch = data_batches[i : i + intra_layer_micro_batch]
                seq_ctx_list = [i["seq_ctx"] for i in data_batch]
                loss_ctx_list = [i["loss_ctx"] for i in data_batch]

                if self.intra_layer_micro_batch == 1:
                    output = self.model(seq_ctx=seq_ctx_list[0], loss_ctx=loss_ctx_list[0])
                else:
                    # For intra_layer_micro_batch > 1, we need to handle the data batches differently.
                    # Here we assume that the model can handle a list of seq_ctx and loss_ctx.
                    output = self.model(
                        seq_ctx=seq_ctx_list,
                        loss_ctx=loss_ctx_list,  # type: ignore[arg-type]
                    )
                output.free_nongrad_feature()

                micro_batch_results.append(output)

                loss = self._get_total_loss(output)
                loss.backward()
                # Logging must not retain checkpoint contexts from completed backwards.
                # Detaching here leaves accumulated parameter gradients untouched.
                loss = loss.detach()
                for field in type(output).model_fields:
                    if "loss" in field and isinstance(getattr(output, field), torch.Tensor):
                        setattr(output, field, getattr(output, field).detach())
                total_loss += loss
                # call dump_forward_records after backward to record the recomputed activations
                ProberList.after_micro_iter_forward()
        finally:
            if fsdp_accumulation_no_sync:
                # Keep the model reusable if forward/backward raises before the
                # final micro-batch restores the normal FSDP2 state.
                model = cast(Any, self.model)
                model.set_requires_gradient_sync(True)
                model.set_reshard_after_backward(True)
            # Saved-tensor offload is scoped to one complete optimizer step. All
            # microbatch backwards are done inside this scope, so no saved
            # activation is needed afterwards; the scope exit is also the only
            # point where it is safe to wait for the offload copy streams before
            # dropping their references. `finally` guarantees the release even
            # when backward raises (OOM retry, NaN abort, ...).
            OffloadManager().clear_step()

        batch_forward_info = self.model.post_micro_batch_forward(micro_batch_results)
        return TrainStepInfo(total_loss=total_loss.item(), **data_batch_info, **batch_forward_info)

    def from_hf(self, hf_path: str | Path, strict: bool = False):
        self.model.from_hf(hf_path=hf_path, strict=strict)

    def init_model_weights(self):
        self.model.init_weights()

    @_no_grad
    def clip_grad_norm(self, do_clip: bool = True, dtype=torch.float32):
        ProberList.before_clip_grad_norm(self.model)
        self._defer_grad_clip_to_optimizer = False
        self._optimizer_grad_scale = None
        self.model.scale_and_reduce_grad()
        capture_gradients(self.model)

        # BaseModel provides a model-aware norm implementation.  Keep that
        # path so main's optimizer-group clipping policy (for example, Muon
        # groups with ``clip_grad=False``) remains intact.  The fallback is
        # useful for lightweight test models and custom wrappers that expose
        # only ``trainable_parameters``.
        trainable_params = [p for _, p in self.model.trainable_parameters()]
        all_grads = [p.grad for p in trainable_params if p.grad is not None]
        model_cal_grad_norm = getattr(self.model, "cal_grad_norm", None)
        if callable(model_cal_grad_norm):
            total_grad_norm, grouped_all_grads = model_cal_grad_norm(all_grads, dtype=dtype)
            clip_grads = all_grads
            clip_all_grads = True
            if do_clip:
                clip_param_ids = {
                    id(p)
                    for group in self.optimizer.param_groups
                    if group.get("clip_grad", True)
                    for p in group["params"]
                }
                clip_grads = [
                    cast(DTensor, p.grad) for p in trainable_params if id(p) in clip_param_ids and p.grad is not None
                ]
                clip_all_grads = len(clip_param_ids) == len(trainable_params) and clip_param_ids == {
                    id(p) for p in trainable_params
                }
        else:
            grouped_all_grads = {
                key: [cast(DTensor, param.grad) for param in params if param.grad is not None]
                for key, params in getattr(
                    self,
                    "_grad_norm_param_groups",
                    group_tensors_by_device_mesh_and_placements(cast(List[DTensor], trainable_params)),
                ).items()
            }
            grouped_all_grads = {key: grads for key, grads in grouped_all_grads.items() if grads}
            total_grad_norm, grouped_all_grads = cal_grad_norm_from_groups(grouped_all_grads, dtype=dtype)
            clip_grads = all_grads
            clip_all_grads = True

        if do_clip:
            separate_table_ids = {
                id(parameter)
                for group in self.optimizer.param_groups
                if group.get("longcat_table") and group.get("longcat_clip_mode") == "separate"
                for parameter in group["params"]
            }
            if separate_table_ids:
                selected_ids = {id(grad) for grad in clip_grads}
                table_grads = [p.grad for p in trainable_params if id(p) in separate_table_ids and p.grad is not None]
                other_grads = [
                    p.grad
                    for p in trainable_params
                    if id(p) not in separate_table_ids and p.grad is not None and id(p.grad) in selected_ids
                ]
                for partition in (other_grads, table_grads):
                    if partition:
                        self._clip_gradients(partition, max_norm=self.optim_cfg.max_grad_norm, dtype=dtype)
                ProberList.after_clip_grad_norm(self.model, total_grad_norm)
                return total_grad_norm
            clip_coef = self.optim_cfg.max_grad_norm / (total_grad_norm + 1e-6)
            clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
            # Fused AdamW can apply the reciprocal coefficient inside its
            # kernel. Defer only when every trainable parameter is covered by
            # the clipping policy; mixed policies must use eager clipping.
            if self.optim_cfg.fused_grad_clip and clip_all_grads and not ProberList.prober_list:
                self._defer_grad_clip_to_optimizer = True
                finite = torch.isfinite(total_grad_norm)
                self._optimizer_grad_scale = torch.where(
                    finite,
                    clip_coef_clamped.reciprocal(),
                    torch.ones_like(clip_coef_clamped),
                )
            elif not callable(model_cal_grad_norm):
                for grads in grouped_all_grads.values():
                    local_grads = [grad.to_local() for grad in grads]
                    device = local_grads[0].device
                    device_clip_coef = clip_coef_clamped.to(device)
                    if _device_has_foreach_support(device):
                        torch._foreach_mul_(local_grads, device_clip_coef)
                    else:
                        for grad in local_grads:
                            grad.mul_(device_clip_coef)
            else:
                self._clip_gradients(
                    clip_grads,
                    max_norm=self.optim_cfg.max_grad_norm,
                    dtype=dtype,
                    precomputed_grad_info=(total_grad_norm, grouped_all_grads) if clip_all_grads else None,
                )
        ProberList.after_clip_grad_norm(self.model, total_grad_norm)
        return total_grad_norm

    @staticmethod
    def _clip_gradients(
        grads: list[DTensor],
        max_norm: float,
        dtype: torch.dtype,
        precomputed_grad_info: tuple[torch.Tensor, dict[Any, list[DTensor]]] | None = None,
    ) -> None:
        if not grads:
            return

        if precomputed_grad_info is not None:
            grad_norm, grouped_grads = precomputed_grad_info
        else:
            grad_norm, grouped_grads = cal_grad_norm(grads, dtype=dtype)
        clip_coef = torch.clamp(max_norm / (grad_norm + 1e-6), max=1.0)
        for device_grads in grouped_grads.values():
            device = device_grads[0].device
            device_clip_coef = clip_coef.to(device)
            if _device_has_foreach_support(device):
                torch._foreach_mul_(cast(list[torch.Tensor], device_grads), device_clip_coef)
            else:
                for grad in device_grads:
                    grad.mul_(device_clip_coef)

    def step_optimizer(self, grad_norm):
        """Step the optimizer to update the model parameters."""
        if self._defer_grad_clip_to_optimizer:
            assert self._optimizer_grad_scale is not None
            found_inf = ~torch.isfinite(grad_norm)
            if self.optim_cfg.skip_grad_norm_threshold is not None:
                found_inf.logical_or_(grad_norm > self.optim_cfg.skip_grad_norm_threshold)
            self.optimizer.grad_scale = self._optimizer_grad_scale  # type: ignore[attr-defined]
            self.optimizer.found_inf = found_inf.to(dtype=torch.float32)  # type: ignore[attr-defined]
            try:
                self.optimizer.step()
            finally:
                del self.optimizer.grad_scale  # type: ignore[attr-defined]
                del self.optimizer.found_inf  # type: ignore[attr-defined]
                self._defer_grad_clip_to_optimizer = False
                self._optimizer_grad_scale = None
            self.optimizer.zero_grad(set_to_none=True)
            return grad_norm

        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
            log_rank0.warning(f"Gradient norm {grad_norm} is invalid, skipping optimizer step.")
            self.optimizer.zero_grad(set_to_none=True)
        elif (
            self.optim_cfg.skip_grad_norm_threshold is not None and grad_norm > self.optim_cfg.skip_grad_norm_threshold
        ):
            log_rank0.warning(
                f"Gradient norm {grad_norm} exceeds the threshold {self.optim_cfg.skip_grad_norm_threshold}, skipping optimizer step."
            )
            self.optimizer.zero_grad(set_to_none=True)
        else:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        return grad_norm

    # TODO: Should be removed
    @staticmethod
    def clean_param_name(name: str) -> str:
        if "_checkpoint_wrapped_module." in name:
            name = name.replace("_checkpoint_wrapped_module.", "")
        if "_orig_mod." in name:
            name = name.replace("_orig_mod.", "")
        return name

    def save_hf(self, hf_dir: str, save_dtype: torch.dtype = torch.bfloat16):
        """Save the hf model to the given directory.

        Args:
            hf_dir (str): The directory to save the model.
            save_dtype (torch.dtype): The dtype to save the model parameters, bfloat16 or float8.
        """
        self.model.save_hf(hf_dir=hf_dir, save_dtype=save_dtype)

    def async_save_hf(
        self,
        hf_dir: str,
        save_dtype: torch.dtype = torch.bfloat16,
    ) -> Future[Path]:
        with profile_time_and_memory(f"[Async saving HF to {hf_dir} launch cost]"):
            return self.model.async_save_hf(
                hf_dir=hf_dir,
                save_dtype=save_dtype,
            )

    def _initialize_missing_adamw_state(self) -> None:
        if not isinstance(self.optimizer, torch.optim.AdamW):
            return
        scalar_dtype = torch.float32 if torch.get_default_dtype() != torch.float64 else torch.float64
        for group in self.optimizer.param_groups:
            step_dtype = torch.float32 if group["fused"] else scalar_dtype
            for param in group["params"]:
                if not param.requires_grad or param in self.optimizer.state:
                    continue
                state = self.optimizer.state[param]
                state["step"] = (
                    torch.zeros((), dtype=step_dtype, device=param.device)
                    if group["capturable"] or group["fused"]
                    else torch.tensor(0.0, dtype=step_dtype)
                )
                state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                if group["amsgrad"]:
                    state["max_exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)

    def _get_dcp_state_dict(
        self,
        *,
        cpu_offload: bool,
        save_optimizer: bool = True,
    ) -> dict[str, Any]:
        options = StateDictOptions(
            cpu_offload=cpu_offload,
            ignore_frozen_params=self.model_cfg.dcp_ignore_frozen_params,
        )
        state_dict: dict[str, Any] = {}

        with profile_time_and_memory("[DCP Collect Model State Dict]"):
            state_dict["model"] = get_model_state_dict(self.model, options=options)

        if save_optimizer:
            self._initialize_missing_adamw_state()
            if isinstance(self.optimizer, Muon):
                self.optimizer.initialize_state_for_checkpoint()
            with profile_time_and_memory("[DCP Collect Optimizer State Dict]"):
                state_dict["optimizer"] = get_optimizer_state_dict(self.model, self.optimizer, options=options)

        return state_dict

    def save_dcp(
        self,
        weights_dir: Path,
        save_optimizer: bool = True,
    ) -> None:
        if dist.get_rank() == 0:
            weights_dir.mkdir(parents=True, exist_ok=True)

        state_dict = self._get_dcp_state_dict(cpu_offload=True, save_optimizer=save_optimizer)

        write_gated_norm_metadata(self.model, weights_dir)
        with profile_time_and_memory(f"[DCP save for {weights_dir}]"):
            dcp.save(
                state_dict,
                checkpoint_id=weights_dir,
                planner=InterleavedShardSavePlanner(),
            )

    def _get_async_checkpoint_pg(self) -> dist.ProcessGroup:
        if self._async_checkpoint_pg is None:
            # dcp.async_save() performs collectives from a background thread.
            # Keep those gloo collectives off the training NCCL process group
            # to avoid cross-thread communication conflicts.
            self._async_checkpoint_pg = dist.new_group(backend="gloo")
        return self._async_checkpoint_pg

    def async_save_dcp(
        self,
        weights_dir: Path,
        save_optimizer: bool = True,
    ) -> Future:
        async_checkpoint_pg = self._get_async_checkpoint_pg()

        # Match async HF export semantics: write the DCP payload into a
        # temporary .incomplete directory and commit it only after every rank's
        # async_save future has completed.
        incomplete_dir = weights_dir.with_name(f"{weights_dir.name}.incomplete")
        if weights_dir.exists():
            raise FileExistsError(f"Checkpoint directory already exists: {weights_dir}")
        if dist.get_rank() == 0:
            if incomplete_dir.exists():
                shutil.rmtree(incomplete_dir)
            incomplete_dir.mkdir(parents=True, exist_ok=True)
        write_gated_norm_metadata(self.model, incomplete_dir)

        # XtunerCacheWriter.stage() creates its staging cache directly in POSIX
        # shared memory (/dev/shm). PyTorch's ForkingPickler detects
        # shared-memory tensors and sends fd handles (no data copy) to the
        # checkpoint process, avoiding PSS amplification.
        # The shm cache is reused across checkpoints via self._async_state_dict_cache.
        state_dict = self._get_dcp_state_dict(cpu_offload=False, save_optimizer=save_optimizer)
        storage_writer = self._build_async_storage_writer(incomplete_dir, save_optimizer=save_optimizer)

        if dist.get_rank() == 0:
            logger.info(f"[DCP async_save for {weights_dir}] async_checkpointer_type=process")

        t0 = time.time()

        def start_async_save() -> Future:
            async_save_kwargs: dict[str, Any] = {}
            state_dict_saver = importlib.import_module("torch.distributed.checkpoint.state_dict_saver")
            async_checkpointer_type = getattr(state_dict_saver, "AsyncCheckpointerType", None)
            if async_checkpointer_type is not None:
                async_save_kwargs["async_checkpointer_type"] = async_checkpointer_type.PROCESS

            with profile_time_and_memory(f"[DCP async_save for {weights_dir}]"):
                return cast(Any, dcp.async_save)(
                    state_dict,
                    checkpoint_id=incomplete_dir,
                    planner=InterleavedShardSavePlanner(),
                    storage_writer=storage_writer,
                    process_group=async_checkpoint_pg,
                    **async_save_kwargs,
                )

        dcp_future = start_async_save()

        def commit_async_save() -> None:
            save_timeout = _get_async_dcp_save_timeout()
            try:
                dcp_future.result(timeout=save_timeout)
            except BaseException as exc:
                elapsed = time.time() - t0
                logger.error(f"[DCP async_save for {weights_dir}] failed after {elapsed:.2f}s: {exc}")
                logger.error(traceback.format_exc())
                raise

            dist.barrier(group=async_checkpoint_pg)
            if dist.get_rank() == 0:
                incomplete_dir.rename(weights_dir)
            dist.barrier(group=async_checkpoint_pg)

            # Propagate the staging cache created by XtunerCacheWriter.stage()
            # so the next checkpoint reuses the same buffers.
            self._async_state_dict_cache = storage_writer.state_dict_cache

            elapsed = time.time() - t0
            logger.info(f"[DCP async_save for {weights_dir}] finished in {elapsed:.2f}s")

        commit_executor = ThreadPoolExecutor(max_workers=1)
        commit_future = commit_executor.submit(commit_async_save)
        commit_future.add_done_callback(lambda _: commit_executor.shutdown(wait=False))
        return commit_future

    def _build_async_storage_writer(self, weights_dir: Path, *, save_optimizer: bool) -> XtunerCacheWriter:
        # XtunerCacheWriter.stage() builds the staging cache in POSIX shared
        # memory so ForkingPickler can transfer tensors to the daemon via fd
        # handles (no copy).
        # XTuner creates one writer per checkpoint path; carry the cache across
        # writers via self._async_state_dict_cache to avoid re-allocation.
        # Keep cache_staged_state_dict=True to preserve steady-state performance.

        if dist.get_rank() == 0:
            logger.info("[DCP async_save] XtunerCacheWriter cache_staged_state_dict=True")

        storage_writer = XtunerCacheWriter(weights_dir, cache_staged_state_dict=True)
        storage_writer.state_dict_cache = self._async_state_dict_cache
        return storage_writer

    def destroy_async_checkpoint_pg(self) -> None:
        """Destroy the dedicated gloo process group used for async
        checkpoint."""
        self._async_state_dict_cache = None
        if self._async_checkpoint_pg is not None:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group(self._async_checkpoint_pg)
            self._async_checkpoint_pg = None

    def __del__(self) -> None:
        try:
            self.model.destroy_async_hf_resources()
        except Exception:
            pass
        try:
            self.destroy_async_checkpoint_pg()
        except Exception:
            pass

    def load_dcp(
        self,
        weights_dir: Path,
        load_states: bool = True,
        load_args: bool = True,
        missing_optimizer_state: Literal["error", "initialize_missing"] = "error",
    ) -> None:
        """Load a DCP checkpoint saved in the merged weights format.

        If the checkpoint does not contain optimizer states, only model weights will be loaded regardless of
        load_states/load_args settings.

        ``missing_optimizer_state="initialize_missing"`` is an explicit compatibility option for
        legacy Muon/ConceptMuon checkpoints that omitted a parameter's entire lazy history. Only
        missing history is initialized to fresh zeros; partial history, layout metadata, model weights
        and optimizer groups remain strict. Existing live history is replaced only for these
        explicitly eligible missing parameters.
        """
        check_gated_norm_metadata(self.model, weights_dir)
        if missing_optimizer_state not in ("error", "initialize_missing"):
            raise ValueError(f"Unknown missing optimizer state policy: {missing_optimizer_state!r}")
        if missing_optimizer_state == "initialize_missing" and not isinstance(self.optimizer, Muon):
            raise ValueError("initialize_missing only supports legacy Muon/ConceptMuon optimizer history")
        # Float8Handler.__init__ calls torch.serialization.add_safe_globals for
        # WeightWithDynamic*Float8CastTensor, but the handler is lazily initialized
        # on the first training step. We must register the safe globals before
        # dcp.load attempts to unpickle those custom tensor types.
        for mod in self.model.modules():
            if isinstance(mod, BaseModel):
                _ = mod.float8_handler

        load_optimizer = load_states or load_args
        state_dict = self._get_dcp_state_dict(cpu_offload=True, save_optimizer=load_optimizer)

        if self.has_freeze_params:
            set_options = StateDictOptions(cpu_offload=True, strict=False)
        else:
            set_options = StateDictOptions(cpu_offload=True, strict=True)

        # DCP fills tensor-valued arguments in place, so snapshot current groups
        # before loading. These groups already use model FQNs rather than integer IDs.
        check_groups = load_optimizer and (not load_args or missing_optimizer_state == "initialize_missing")
        current_groups = deepcopy(state_dict["optimizer"]["param_groups"]) if check_groups else []
        with profile_time_and_memory(f"[Load DCP from {weights_dir}]"):
            metadata = None
            if check_groups or (load_optimizer and isinstance(self.optimizer, Muon)):
                metadata = dcp.FileSystemReader(weights_dir).read_metadata()
            if load_optimizer and isinstance(self.optimizer, Muon):
                assert metadata is not None
                # DCP uses the destination's keys: request only numerical metadata
                # that exists in the source, including when the current mode is legacy.
                for index, group in enumerate(state_dict["optimizer"]["param_groups"]):
                    prefix = f"optimizer.param_groups.{index}."
                    for key, placeholder in (
                        ("numerical_version", ""),
                        ("momentum_format", ""),
                        ("ns_epsilon", 0.0),
                        ("momentum_type", ""),
                        ("ns_coeff_type", ""),
                        ("fp32_update_scaling", False),
                    ):
                        if prefix + key in metadata.state_dict_metadata:
                            group.setdefault(key, placeholder)
                        else:
                            group.pop(key, None)
            if check_groups:
                assert metadata is not None
                saved_group_keys = {
                    key
                    for key in metadata.state_dict_metadata
                    if key.startswith("optimizer.param_groups.") and key.endswith(".params")
                }
                expected_group_keys = {
                    f"optimizer.param_groups.{index}.params" for index in range(len(current_groups))
                }
                if saved_group_keys != expected_group_keys:
                    raise ValueError("Checkpoint optimizer parameter-group count differs from current configuration")
            missing_history = {}
            if load_optimizer and missing_optimizer_state == "initialize_missing":
                assert metadata is not None
                missing_history = self._prepare_missing_optimizer_history(state_dict["optimizer"], metadata)
            dcp.load(
                state_dict=state_dict,
                checkpoint_id=weights_dir,
                planner=InterleavedShardLoadPlanner(),
            )
            for name, history in missing_history.items():
                state_dict["optimizer"]["state"].setdefault(name, {}).update(history)

            set_model_state_dict(self.model, state_dict["model"], options=set_options)

            if not load_optimizer:
                return

            optimizer_state_dict = state_dict["optimizer"]
            if not load_states:
                logger.info("Not loading optimizer states")
                # Muon's LR ratios describe parameter layout, not update history.
                # Dropping them makes the next Muon step fail after resetting state.
                optimizer_state_dict["state"] = (
                    {
                        name: {"lr_ratio": state["lr_ratio"]} if "lr_ratio" in state else {}
                        for name, state in optimizer_state_dict["state"].items()
                    }
                    if isinstance(self.optimizer, Muon)
                    else {}
                )
            if isinstance(self.optimizer, Muon):
                optimizer_state_dict = self.optimizer.prepare_checkpoint_load(
                    optimizer_state_dict, load_args=load_args
                )
            if check_groups:
                for index, (loaded, current) in enumerate(zip(optimizer_state_dict["param_groups"], current_groups)):
                    if loaded["params"] != current["params"]:
                        raise ValueError(
                            f"Checkpoint optimizer parameter-group membership differs in group {index}; "
                            "restore requires the same ordered parameter names"
                        )
                    if loaded.get("algorithm") != current.get("algorithm"):
                        raise ValueError(
                            f"Checkpoint optimizer parameter-group algorithm differs in group {index}; "
                            "optimizer algorithm migration is unsupported"
                        )
            if not load_args:
                logger.info("Not loading arg defaults")
                for loaded, current in zip(optimizer_state_dict["param_groups"], current_groups):
                    step = loaded.get("step")
                    loaded.clear()
                    loaded.update(current)
                    if step is not None:
                        loaded["step"] = step

            set_optimizer_state_dict(
                self.model,
                self.optimizer,
                optim_state_dict=optimizer_state_dict,
                options=set_options,
            )
            self._validate_fused_grad_clip_optimizer()

    def _prepare_missing_optimizer_history(self, optimizer_state_dict: dict, metadata: Any) -> dict:
        """Omit only wholly absent legacy history from an otherwise strict DCP
        request."""
        historical_fields = {"momentum", "variance", "gate_momentum", "gate_variance", "gate_step"}
        saved_keys = set(metadata.state_dict_metadata)
        missing = {}
        for name, state in optimizer_state_dict["state"].items():
            expected = historical_fields.intersection(state)
            if not expected:
                continue
            prefix = f"optimizer.state.{name}."
            present = {field for field in expected if prefix + field in saved_keys}
            if present == expected:
                continue
            if present:
                raise ValueError(
                    f"Checkpoint has partial optimizer history for {name!r}; missing {sorted(expected - present)}"
                )
            unknown = {key for key in saved_keys if key.startswith(prefix)} - {prefix + field for field in state}
            if unknown:
                raise ValueError(f"Checkpoint has incompatible optimizer history for {name!r}: {sorted(unknown)}")
            # Allocate fresh history even when loading into an already-stepped engine.
            # The prepared template preserves optimizer dtype and DTensor sharding; live
            # history must not leak into a legacy parameter whose state was never saved.
            missing[name] = {
                field: torch.zeros_like(state[field]) if isinstance(state[field], torch.Tensor) else 0
                for field in expected
            }
        for name, history in missing.items():
            for field in history:
                del optimizer_state_dict["state"][name][field]
            if not optimizer_state_dict["state"][name]:
                del optimizer_state_dict["state"][name]
        if missing:
            logger.warning(f"Initializing wholly absent legacy Muon history for parameters: {sorted(missing)}")
        return missing

    def put_model_to_device(self, device: torch.device | str) -> bool:
        """Put the model to the given device."""
        self.model.to_device(device)
        return True

    def put_optimizer_to_device(self, device: torch.device | str) -> bool:
        """Put the optimizer to the given device."""
        if getattr(self.optim_cfg, "swap_optimizer", False):
            return False
        if not self.optimizer.state:
            return False
        for state in self.optimizer.state.values():
            if isinstance(state, dict):
                for key, val in state.items():
                    if isinstance(val, torch.Tensor):
                        state[key] = val.to(device, non_blocking=True)
        DEVICE_MODULE.synchronize()
        return True

    def _maybe_precompute_float8_dynamic_scale_for_fsdp(self):
        for model in self.model.modules():
            if isinstance(model, BaseModel) and model.float8_handler is not None:
                model.float8_handler.precompute_float8_dynamic_scale_for_fsdp(model)

    def _get_total_loss(self, model_outputs: ModelOutputs) -> torch.Tensor:
        # TODO: This logic should be moved into the model layer. The model should be responsible
        # for aggregating all losses (CE loss, balancing loss, z loss, etc.) and returning a
        # single total_loss. The engine should only call model.forward() and use the returned
        # total_loss directly, rather than iterating through fields to sum losses here.
        # This would provide better separation of concerns and make the loss computation logic
        # more explicit and maintainable.
        loss = torch.zeros((), device=DEVICE)
        for key in model_outputs.model_fields:
            value = getattr(model_outputs, key)
            if "loss" in key and isinstance(value, torch.Tensor):
                loss += value
        return loss
