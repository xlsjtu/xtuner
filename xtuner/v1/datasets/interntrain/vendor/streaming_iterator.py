"""Checkpoint the consumed batch cursor, including packed offsets and FIM
RNG."""

import copy
import hashlib
import json
import math
import pickle
import time
from pathlib import Path


class InternLMStreamingIterator:
    def __init__(
        self,
        loader,
        identity,
        dp_rank,
        log_batch_fingerprints=False,
        audit_dir=None,
        audit_batches=0,
        data_timing_dir=None,
        input_pad_id=None,
    ):
        self.loader = loader
        self.identity = identity
        self.dp_rank = dp_rank
        self.input_pad_id = input_pad_id
        self.log_batch_fingerprints = log_batch_fingerprints
        self.iterator = None
        self.cursor = None
        self.worker_cursors = {}
        self.next_worker = 0
        self.samples = 0
        if audit_batches < 0:
            raise ValueError("Batch audit limit must be non-negative")
        self.audit_remaining = audit_batches
        self.audit_file = None
        self.timing_file = None
        self.timing_batches = 0
        self.data_wait_seconds = 0.0
        self.cursor_merge_seconds = 0.0
        self.max_single_data_next_seconds = 0.0
        self.data_next_ge_50ms = 0
        self.queue_depth_approx = None
        for path, attr in [(audit_dir if audit_batches else None, "audit_file"), (data_timing_dir, "timing_file")]:
            if path:
                folder = Path(path) / f"shard-{dp_rank // 32:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                setattr(self, attr, (folder / f"rank-{dp_rank:05d}.jsonl").open("x", buffering=8192))

    def __iter__(self):
        return self

    def __next__(self):
        if self.iterator is None:
            self.iterator = iter(self.loader)
        if self.timing_file and not self.timing_batches:
            try:
                self.queue_depth_approx = self.iterator._data_queue.qsize()
            except (AttributeError, NotImplementedError, OSError):
                self.queue_depth_approx = None
        started = time.perf_counter() if self.timing_file else 0.0
        batch = next(self.iterator)
        ready = time.perf_counter() if self.timing_file else 0.0
        state = batch.pop("state_dict")
        mode = state.pop("cursor_mode")
        worker_id = state["worker_info"]["worker_id"]
        if self.loader.num_workers and worker_id != self.next_worker:
            raise RuntimeError("InternLM DataLoader returned workers out of order")
        previous_cursor = self.worker_cursors.get(worker_id) if self.loader.num_workers else self.cursor
        if mode == "delta":
            if previous_cursor is None:
                raise RuntimeError("InternLM cursor delta arrived without a full cursor")
            for field in ("multiple_packed_states", "consumed_samples", "used_epochs", "empty_pass_times"):
                previous_cursor[field].update(state[field])
            if previous_cursor["epochs_to_use"] is not None:
                previous_cursor["epochs_to_use"].update(state["epochs_to_use"])
            for index, weight in state["dataset_weights"].items():
                previous_cursor["dataset_weights"][index] = weight
            for field in ("rng_state", "worker_info", "worker_offset", "batch_composition", "dataset_consumed_tokens"):
                previous_cursor[field] = state[field]
            state = previous_cursor
        elif mode != "full" or previous_cursor is not None:
            raise RuntimeError("Unexpected InternLM full cursor")
        # WeightedDataset increments only when its suspended yield resumes.
        name = state["batch_composition"][-1]
        state["consumed_samples"][name] = state["consumed_samples"].get(name, 0) + 1
        self.cursor = state
        if self.loader.num_workers:
            self.worker_cursors[worker_id] = state
            self.next_worker = (worker_id + 1) % self.loader.num_workers
        self.samples += len(state["batch_composition"])
        if self.timing_file:
            self.timing_batches += 1
            waited = ready - started
            self.data_wait_seconds += waited
            self.max_single_data_next_seconds = max(self.max_single_data_next_seconds, waited)
            self.data_next_ge_50ms += int(waited >= 0.05)
            self.cursor_merge_seconds += time.perf_counter() - ready
            self._write_data_timing()
        if self.audit_file and self.audit_remaining:
            digest = hashlib.sha256()
            for name in (
                "tokens",
                "labels",
                "loss_mask",
                "position_ids",
                "cu_seqlens",
                "cu_seqlens_padded",
                "max_seqlen",
            ):
                tensor = batch[name].contiguous()
                digest.update(name.encode())
                digest.update(str(tensor.dtype).encode())
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(tensor.numpy().tobytes())
            counts = {}
            if self.input_pad_id is not None:
                counts = {
                    "physical_input_tokens": batch["tokens"].numel(),
                    "nonpad_input_tokens": int(batch["tokens"].ne(self.input_pad_id).sum()),
                    "supervised_tokens": int(batch["loss_mask"].sum()),
                }
            self.audit_file.write(
                json.dumps(
                    {
                        "dp_rank": self.dp_rank,
                        "samples": self.samples,
                        "sha256": digest.hexdigest(),
                        "sources": state["batch_composition"],
                        "rng_sha256": hashlib.sha256(pickle.dumps(state["rng_state"], protocol=4)).hexdigest(),
                        **counts,
                    }
                )
                + "\n"
            )
            self.audit_remaining -= 1
            if not self.audit_remaining:
                self.audit_file.close()
                self.audit_file = None
        if self.log_batch_fingerprints and self.dp_rank == 0:
            digest = hashlib.sha256()
            digest.update(batch["tokens"].contiguous().numpy().tobytes())
            digest.update(batch["labels"].contiguous().numpy().tobytes())
            print(
                f"InternLM batch fingerprint samples={self.samples} sha256={digest.hexdigest()}",
                flush=True,
            )
        return batch

    def _write_data_timing(self, force=False):
        """Record CPU next(DataLoader) time; never synchronize CUDA for
        timing."""
        if not self.timing_file or not self.timing_batches or (self.timing_batches < 40 and not force):
            return
        try:
            self.timing_file.write(
                json.dumps(
                    {
                        "time": time.time(),
                        "dp_rank": self.dp_rank,
                        "samples_end": self.samples,
                        "batches": self.timing_batches,
                        "data_next_seconds": self.data_wait_seconds,
                        "cursor_merge_seconds": self.cursor_merge_seconds,
                        "max_single_data_next_seconds": self.max_single_data_next_seconds,
                        "data_next_ge_50ms": self.data_next_ge_50ms,
                        "queue_depth_approx_at_window_start": self.queue_depth_approx,
                        "queue_depth_is_approximate": True,
                        "monitor_dropped_records": getattr(self.timing_file, "dropped", 0),
                    }
                )
                + "\n"
            )
            self.timing_file.flush()
        except OSError as exc:
            print(f"InternLM data timing disabled dp_rank={self.dp_rank}: {type(exc).__name__}", flush=True)
            try:
                self.timing_file.close()
            except OSError:
                pass
            self.timing_file = None
        self.timing_batches = 0
        self.data_wait_seconds = 0.0
        self.cursor_merge_seconds = 0.0
        self.max_single_data_next_seconds = 0.0
        self.data_next_ge_50ms = 0
        self.queue_depth_approx = None

    def save_state(self):
        self._write_data_timing(force=True)
        if self.audit_file:
            self.audit_file.flush()
        if self.loader.num_workers:
            if len(self.worker_cursors) != self.loader.num_workers:
                raise RuntimeError("Cannot checkpoint before every InternLM worker has supplied a batch")
            return copy.deepcopy(
                {
                    "schema": 2,
                    "identity": self.identity,
                    "dp_rank": self.dp_rank,
                    "samples": self.samples,
                    "workers": self.loader.num_workers,
                    "next_worker": self.next_worker,
                    "worker_cursors": self.worker_cursors,
                }
            )
        return copy.deepcopy(
            {
                "schema": 1,
                "identity": self.identity,
                "dp_rank": self.dp_rank,
                "samples": self.samples,
                "cursor": self.cursor,
            }
        )

    def load_state_dict(self, state, expected_samples=None):
        if self.iterator is not None or self.samples:
            raise RuntimeError("Restore streaming state before consuming any batches")
        schema = 2 if self.loader.num_workers else 1
        if (
            state.get("schema") != schema
            or state.get("identity") != self.identity
            or state.get("dp_rank") != self.dp_rank
        ):
            raise ValueError("Streaming checkpoint data/tokenizer/config/DP identity differs")
        samples = state.get("samples")
        if (
            not isinstance(samples, int)
            or samples < 0
            or (expected_samples is not None and samples != expected_samples)
        ):
            raise ValueError("Streaming checkpoint consumed sample count differs")
        if self.loader.num_workers:
            workers = self.loader.num_workers
            cursors = copy.deepcopy(state.get("worker_cursors"))
            phase = state.get("next_worker")
            if (
                state.get("workers") != workers
                or not isinstance(cursors, dict)
                or set(cursors) != set(range(workers))
                or not isinstance(phase, int)
                or not 0 <= phase < workers
            ):
                raise ValueError("Streaming checkpoint worker layout differs")
            required = {
                "multiple_packed_states",
                "consumed_samples",
                "rng_state",
                "used_epochs",
                "dataset_weights",
                "empty_pass_times",
                "worker_offset",
            }
            if any(
                not isinstance(cursor, dict)
                or not required <= cursor.keys()
                or cursor["worker_info"] != {"worker_id": worker, "num_workers": workers}
                or not isinstance(cursor["worker_offset"], int)
                or cursor["worker_offset"] < 0
                or cursor["worker_offset"] % workers != worker
                or sum(cursor["consumed_samples"].values()) != cursor["worker_offset"] + 1
                for worker, cursor in cursors.items()
            ):
                raise ValueError("Streaming checkpoint is missing a worker cursor")
            self.loader.dataset.worker_resume_states = cursors
            self.loader.dataset.worker_resume_phase = phase
            self.worker_cursors = cursors
            self.next_worker = phase
            self.samples = samples
            return
        cursor = copy.deepcopy(state.get("cursor"))
        required = {
            "multiple_packed_states",
            "consumed_samples",
            "rng_state",
            "used_epochs",
            "dataset_weights",
            "empty_pass_times",
        }
        if samples and (not isinstance(cursor, dict) or not required <= cursor.keys()):
            raise ValueError("Streaming checkpoint is missing cursor state")
        if cursor is not None:
            dataset = self.loader.dataset
            names = {part.name for part in dataset.datasets}
            consumed = cursor["consumed_samples"]
            packed = cursor["multiple_packed_states"]
            if (
                not set(consumed) <= names
                or not set(packed) <= names
                or any(not isinstance(value, int) or value < 0 for value in consumed.values())
                or sum(consumed.values()) != samples
                or any(name not in packed for name, count in consumed.items() if count > 0)
            ):
                raise ValueError("Streaming checkpoint is missing a consumed subset cursor")
            weights = cursor["dataset_weights"]
            if (
                len(weights) != len(dataset.datasets)
                or any(not math.isfinite(value) or value < 0 for value in weights)
                or sum(weights) <= 0
                or cursor["rng_state"] is None
            ):
                raise ValueError("Streaming checkpoint has invalid sampling state")
            dataset.load_state_dict(copy.deepcopy(cursor))
            dataset.dataset_weights = list(cursor["dataset_weights"])
            dataset._refresh_sampling_probabilities()
            dataset.empty_pass_times.update(cursor["empty_pass_times"])
            dataset.iterators = None
            dataset.senior_iterator = None
        self.cursor = cursor
        self.samples = samples
