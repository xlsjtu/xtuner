# Copyright (c) InternLM. All rights reserved.
import copy
import pickle
import sys
import zlib
from collections import OrderedDict, defaultdict
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union, cast
from warnings import warn

import numpy as np
import torch
from internlm.data.streaming.packed_dataset import StreamingPackedDataset, StreamingPackedDatasetWithPad
from internlm.utils.common import is_substring
from torch.utils.data import Dataset


class DatasetRunOutError(Exception):
    """DatasetRunOutError."""

    pass


class StreamingWeightedDataset(Dataset):
    """StreamingWeightedDataset."""

    worker_resume_phase: int
    worker_resume_states: dict[int, dict[str, Any]]

    def __init__(
        self,
        datasets: Sequence[StreamingPackedDataset],
        dataset_weights: Optional[List[float]] = None,
        epochs_to_use: Optional[Union[int, Dict[str, int]]] = None,
        seed: int = 1024,
        dp_rank: int = 0,
        cursor_deltas: bool = False,
        iterator_cache_size: int = 0,
        **kwargs,  # pylint: disable=W0613
    ) -> None:
        self.datasets = sorted(datasets, key=lambda x: x.name)
        self.cursor_deltas = cursor_deltas
        if iterator_cache_size < 0:
            raise ValueError("iterator_cache_size must be non-negative")
        self.iterator_cache_size = iterator_cache_size
        self.iterators: list[Any] | None = None
        self._active_iterators: OrderedDict[int, Any] = OrderedDict()
        self._iterator_resume_states: dict[int, Any] = {}
        self._iterator_keep_buffer: set[int] = set()
        self._iterator_buffers: dict[int, bytes] = {}
        if dataset_weights is None:
            dataset_weights = [1.0 for _ in range(len(self.datasets))]
            warn("The dataset weights is not set, will use equal weights for all datasets")

        if len(dataset_weights) == 0:
            raise ValueError("Dataset weights should not be {}! Check your dataset_weights in config.")
        self.dataset_weights = dataset_weights

        assert self.dataset_weights is not None
        self._refresh_sampling_probabilities()
        self.consumed_samples: defaultdict[str, int] = defaultdict(int)
        self.empty_pass_times: defaultdict[str, int] = defaultdict(int)
        self.rng_state = np.random.RandomState(seed + dp_rank)
        self.senior_iterator: Iterator[dict[str, Any]] | None = None
        self.used_epochs: defaultdict[str, int] = defaultdict(int)
        self.worker_offset = 0
        for dataset in self.datasets:
            self.used_epochs[dataset.name] = 0

        self.sample_offsets_to_last_worker: list[int] = []

        self.origin_epochs_to_use = epochs_to_use
        self.epochs_to_use: dict[str, int] | None
        if epochs_to_use:
            dataset_name_list = [dataset.name for dataset in self.datasets]
            if isinstance(epochs_to_use, int):
                assert epochs_to_use > 0, f"Epochs to use should be positive, but got {epochs_to_use}"
                self.epochs_to_use = {dataset: epochs_to_use for dataset in dataset_name_list}
            elif isinstance(epochs_to_use, dict):
                # To avoid unness misunderstanding, we don't use defaultdict(int) for self.epochs_to_use.
                # Also, self.epochs_to_use will only contain the dataset that is in the epoch_to_use dict.
                # For example, if epoch_to_use = {"githubrepo-cpp": 1}, then self.epochs_to_use will only
                # contain "githubrepo-cpp" as key, and the value will be 1.
                self.epochs_to_use = {}
                for subset, epoch in epochs_to_use.items():
                    assert isinstance(epoch, int), f"Epochs to use should be int, but got {epoch} in {subset}"
                    assert epoch > 0, f"Epochs to use should be positive, but got {epoch} in {subset}"
                    try:
                        assert subset in dataset_name_list, f"Dataset {subset} is not in the dataset list"
                        self.epochs_to_use[subset] = epoch
                    except AssertionError:
                        is_sub, idx = is_substring(subset, dataset_name_list, return_index=True)
                        assert is_sub, f"Dataset {subset} is not in the dataset list"
                        self.epochs_to_use[dataset_name_list[idx]] = epoch

                for k in copy.deepcopy(self.epochs_to_use):
                    if k not in set(dataset_name_list):
                        self.epochs_to_use.pop(k, None)
            else:
                raise TypeError(f"epochs_to_use should be either int or dict, but got {type(epochs_to_use)}")
        else:
            self.epochs_to_use = None

    def _refresh_sampling_probabilities(self) -> None:
        # Preserve RandomState.choice semantics while avoiding a NumPy array
        # allocation, Python sum, and normalization for every packed sample.
        weights = np.asarray(self.dataset_weights, dtype=np.float64)
        total = sum(self.dataset_weights)
        if total <= 0:
            # Match the old per-sample normalization failure instead of
            # accidentally turning an exhausted mixture into uniform sampling.
            self._sampling_probabilities = np.full_like(weights, np.nan)
        else:
            self._sampling_probabilities = weights / total

    def __iter__(self) -> Iterator:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and getattr(self, "worker_resume_states", None) is not None:
            # DataLoader forks the dataset after the parent restores the checkpoint.
            # Give each process its own last *consumed* cursor; prefetched batches
            # from the previous process must be regenerated after a restart.
            logical_id = (worker_info.id + self.worker_resume_phase) % worker_info.num_workers
            self.load_state_dict(copy.deepcopy(self.worker_resume_states[logical_id]))
            self.iterators = None
            self._active_iterators.clear()
            self._iterator_resume_states.clear()
            self._iterator_keep_buffer.clear()
            self._iterator_buffers.clear()
            resuming = True
        else:
            logical_id = worker_info.id if worker_info is not None else 0
            resuming = getattr(self, "resume_cursor_active", False)
        # ========== 初始化阶段 ==========
        # 如果迭代器尚未初始化，为每个数据集创建迭代器
        if self.iterators is None:
            self.iterators = (
                [None] * len(self.datasets)
                if self.iterator_cache_size
                else [iter(dataset) for dataset in self.datasets]
            )

        # import debugpy; debugpy.connect(("0.0.0.0", 5678))
        if worker_info is not None and worker_info.num_workers > 1:
            worker_id = logical_id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        # The first fresh batch supplies a full cursor. Subsequent batches carry
        # only changes; the main process owns the cumulative checkpoint cursor.
        # A resumed iterator already has that full cursor in the main process.
        send_full_cursor = not resuming
        pending_packed: dict[str, Any] = {}
        pending_consumed: dict[str, int] = {}
        pending_epochs: dict[str, int] = {}
        pending_epoch_limits: dict[str, int] = {}
        pending_weights: dict[int, float] = {}
        pending_empty: dict[str, int] = {}
        full_packed_states: dict[str, Any] = {}
        cur_rng_state = self.rng_state.get_state()

        # ========== 检查epochs_to_use配置 ==========
        # 如果某个数据集的剩余epoch数<0，将其权重设为0，跳过该数据集
        if self.epochs_to_use:
            for dataset in self.datasets:
                if dataset.name in self.epochs_to_use and self.epochs_to_use[dataset.name] < 0:
                    self.dataset_weights[self.datasets.index(dataset)] = 0
                    self._refresh_sampling_probabilities()
                    if dataset.name.split("/")[-1] in cast(dict[str, int], self.origin_epochs_to_use):
                        warn(f"Dataset {dataset.name} has run out based on `epochs_to_use`, and will be skipped")

        # ========== 主循环：持续生成数据 ==========
        while True:
            # 保存当前随机数生成器状态（用于StopIteration时回滚）
            cur_rng_state = self.rng_state.get_state()

            # ========== 按权重随机选择数据集 ==========
            # 根据dataset_weights概率分布随机选择一个数据集的索引
            next_dataset_idx = self.rng_state.choice(len(self.datasets), p=self._sampling_probabilities)
            try:
                if self.iterator_cache_size:
                    self._activate_iterator(next_dataset_idx)
                # ========== 从选中的数据集获取一个样本 ==========
                item: Dict = next(self.iterators[next_dataset_idx])
                if self.iterator_cache_size:
                    self._iterator_resume_states[next_dataset_idx] = item["packed_states"]
                    self._iterator_keep_buffer.discard(next_dataset_idx)
                    self._iterator_buffers.pop(next_dataset_idx, None)

                # Include changes from samples discarded by this worker too.
                name = self.datasets[next_dataset_idx].name
                pending_packed[name] = item["packed_states"]
                pending_consumed[name] = self.consumed_samples[name]
                if not self.cursor_deltas:
                    full_packed_states[name] = item["packed_states"]

                # The following limitation applies only to the legacy cursor_deltas=False
                # sample_offsets_to_last_worker path. The provider's cursor_deltas=True
                # path restores each worker's last consumed cursor and remaps logical_id
                # using worker_resume_phase; see __iter__ and streaming_iterator.load_state_dict.
                # ================== Legacy num_worker > 0 resume limitation ==================
                # worker_offset 可以理解为 sample_index，表示当前是第几个样本
                # worker_offset % num_workers == worker_id 的数据筛选模式，以及此处 resume时的跳过逻辑并不完美：
                # 1）当 save/resume step 是 num_worker倍数时，可以保证数据顺序和从头训练完全一致
                # 2）当 save/resume step 不是 num_worker倍数时，能保证训练的是剩余未见的所有数据，但是数据顺序不一致
                # 举例：batch size = 2, num_worker = 2
                # 则从头训练的情况如下，batch1(0,2) 表示 batch1包含样本0,2
                #     worker0      worker1
                #    batch1(0,2)   batch2(1,3)
                #    batch3(4,6)   batch4(5,7)
                #    batch5(8,10)  batch6(9,11)
                #    batch7(12,14) batch8(13,15)
                # 1) 如果 save/resume step 是 4，则 resume后数据顺序完全一致，此时 sample_offsets_to_last_worker = []
                # 2) 如果 save/resume step 是 3，则 resume后数据顺序不一致，
                #    此时 sample_offsets_to_last_worker = [0, 1, 0, 1]。表示 [4,5,6,7] 这4个样本是否需要保留（0则跳过）。
                #    resume后数据顺序如下：
                #     worker0      worker1
                #    batch4(5,8)   batch5(7,9)
                #    batch6(10,12) batch7(11,13)
                # 建议：save/resume step 设置为 num_worker的倍数，来保证数据顺序一致
                # 备注1：修正方法可以修改worker_offset的选取模式，如改为处理下面情况的 worker_offset：
                #   batch_idx = worker_offset // batch_size
                #   batch_idx % num_workers == worker_id
                # 备注2：num_worker 做分片的处理在这里，dp_rank做分片的处理在 JsonlDataset 中，两者分别是为了防止单卡多data worker和多卡情况下的数据重复
                # 备注3：关于 num_worker>0时，IterableDataset的数据分片demo见 https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.IterableDataset

                # ========== 处理断点续训时的样本偏移 ==========
                # sample_offsets_to_last_worker用于从checkpoint恢复时跳过已处理的样本，
                # 保存该状态是通过train_state, train_state在每次load_new_batch_with_train_state时都会更新。
                # 如果偏移列表不为空且当前样本需要跳过（为0），则continue不yield。
                if len(self.sample_offsets_to_last_worker) > 0 and not self.sample_offsets_to_last_worker.pop(0):
                    continue

                # ========== 判断是否轮到当前worker yield数据 ==========
                # 通过worker_offset对num_workers取模，实现数据在多个worker间的轮流分配
                # 只有当结果等于当前worker_id时，才yield数据给这个worker
                if self.worker_offset % num_workers == worker_id:
                    if self.cursor_deltas:
                        state = {
                            "cursor_mode": "full" if send_full_cursor else "delta",
                            "worker_info": {"worker_id": worker_id, "num_workers": num_workers},
                            "worker_offset": self.worker_offset,
                            "dataset_name": name,
                            "rng_state": self.rng_state.get_state(),
                            "multiple_packed_states": pending_packed,
                            "consumed_samples": (
                                dict(self.consumed_samples) if send_full_cursor else pending_consumed
                            ),
                            "used_epochs": (dict(self.used_epochs) if send_full_cursor else pending_epochs),
                            "epochs_to_use": (
                                None
                                if send_full_cursor and self.epochs_to_use is None
                                else dict(self.epochs_to_use or {})
                                if send_full_cursor
                                else pending_epoch_limits
                            ),
                            "dataset_weights": (list(self.dataset_weights) if send_full_cursor else pending_weights),
                            "empty_pass_times": (dict(self.empty_pass_times) if send_full_cursor else pending_empty),
                        }
                    else:
                        state = {
                            "worker_info": {"worker_id": worker_id, "num_workers": num_workers},
                            "worker_offset": self.worker_offset,
                            "dataset_name": name,
                            "rng_state": self.rng_state.get_state(),
                            "multiple_packed_states": full_packed_states,
                            "consumed_samples": dict(self.consumed_samples),
                            "used_epochs": dict(self.used_epochs),
                            "epochs_to_use": self.epochs_to_use,
                            "dataset_weights": list(self.dataset_weights),
                            "empty_pass_times": dict(self.empty_pass_times),
                        }
                    send_full_cursor = False
                    pending_packed = {}
                    pending_consumed = {}
                    pending_epochs = {}
                    pending_epoch_limits = {}
                    pending_weights = {}
                    pending_empty = {}
                    yield_data = {
                        "data": item.pop("data"),  # 弹出实际数据
                        "state_dict": state,
                    }
                    # 如果有额外信息（如metadata），也一并返回
                    if "extra_info" in item:
                        yield_data["extra_info"] = item["extra_info"]
                    yield yield_data

                # ========== 更新消费计数 ==========
                # 记录该数据集已消费的样本数+1
                self.consumed_samples[name] += 1
                pending_consumed[name] = self.consumed_samples[name]
                # worker_offset全局计数器+1，用于下一轮判断轮到哪个worker
                self.worker_offset += 1

            except StopIteration:
                # ========== 数据集遍历完一轮（一个epoch）==========
                # 回滚随机数状态：因为本次choice选中的数据集已经耗尽，
                # 需要回滚随机数状态，重新选择（保证随机序列的一致性）
                self.rng_state.set_state(cur_rng_state)
                # 该数据集已使用的epoch数+1
                self.used_epochs[self.datasets[next_dataset_idx].name] += 1
                pending_epochs[self.datasets[next_dataset_idx].name] = self.used_epochs[
                    self.datasets[next_dataset_idx].name
                ]

                # ========== 处理epochs_to_use限制 ==========
                # 如果配置了epochs_to_use，需要检查该数据集是否已达到使用上限
                if (
                    self.epochs_to_use
                    and self.datasets[next_dataset_idx].name in self.epochs_to_use
                    and self.epochs_to_use[self.datasets[next_dataset_idx].name] > 0
                ):
                    # 剩余可用epoch数-1
                    self.epochs_to_use[self.datasets[next_dataset_idx].name] -= 1
                    pending_epoch_limits[self.datasets[next_dataset_idx].name] = self.epochs_to_use[
                        self.datasets[next_dataset_idx].name
                    ]

                    # 如果该数据集的epoch已用完且权重>0，将权重设为0
                    if (
                        self.epochs_to_use[self.datasets[next_dataset_idx].name] == 0
                        and self.dataset_weights[next_dataset_idx] > 0
                    ):
                        self.dataset_weights[next_dataset_idx] = 0
                        pending_weights[next_dataset_idx] = 0
                        self._refresh_sampling_probabilities()
                        warn(f"Dataset {self.datasets[next_dataset_idx].name} has run out!")

                    # 如果所有数据集的epoch都用完了，抛出异常停止训练
                    if all(weight <= 0 for weight in self.epochs_to_use.values()):
                        raise DatasetRunOutError(
                            "The dataset in `epochs_to_use` has run out, and the training is "
                            "stopping, it is recommended to restart the training with a new "
                            "`epochs_to_use`, or setting `epochs_to_use` to None"
                        )

                # ========== 检测空数据集 ==========
                # 如果该数据集在一轮epoch中没有产出任何样本，记录空遍历次数
                if self.consumed_samples[self.datasets[next_dataset_idx].name] <= 0:
                    self.empty_pass_times[self.datasets[next_dataset_idx].name] += 1
                    pending_empty[self.datasets[next_dataset_idx].name] = self.empty_pass_times[
                        self.datasets[next_dataset_idx].name
                    ]

                # 如果连续8轮都没有产出数据，认为该数据集异常，将其权重设为0
                if self.empty_pass_times[self.datasets[next_dataset_idx].name] >= 8:
                    warn(
                        f"Dataset {self.datasets[next_dataset_idx].name} has not spit out any data for two rounds, "
                        "and we will skip this dataset in future training"
                    )
                    self.dataset_weights[next_dataset_idx] = 0
                    pending_weights[next_dataset_idx] = 0
                    self._refresh_sampling_probabilities()
                    # 如果所有数据集权重都为0，抛出异常
                    if all(weight == 0 for weight in self.dataset_weights):
                        raise DatasetRunOutError("The dataset in `dataset_weights` has run out")

                # ========== 重新初始化该数据集的迭代器 ==========
                # 数据集遍历完一轮后，重新创建迭代器开始下一轮
                # clear_buffer=False表示不清空缓存，继续使用已加载的数据
                self.iterators[next_dataset_idx] = self.datasets[next_dataset_idx].__iter__(clear_buffer=False)
                if self.iterator_cache_size:
                    # The aggregation dataset already advanced past the exhausted
                    # source. Its next packed sample supplies a new resume cursor.
                    self._iterator_resume_states.pop(next_dataset_idx, None)
                    if self.dataset_weights[next_dataset_idx] > 0:
                        self._iterator_keep_buffer.add(next_dataset_idx)
                    else:
                        self._iterator_keep_buffer.discard(next_dataset_idx)
                    self._active_iterators[next_dataset_idx] = self.iterators[next_dataset_idx]

    def _activate_iterator(self, index: int) -> None:
        assert self.iterators is not None
        if index in self._active_iterators:
            self._active_iterators.move_to_end(index)
            return
        if len(self._active_iterators) >= self.iterator_cache_size:
            old_index = next(
                (
                    candidate
                    for candidate in self._active_iterators
                    if not isinstance(self.datasets[candidate], StreamingPackedDatasetWithPad)
                ),
                None,
            )
            if old_index is None:
                raise RuntimeError("iterator cache is smaller than the active pad datasets")
            old_iterator = self._active_iterators.pop(old_index)
            old_iterator.close()
            self.iterators[old_index] = None
            packed = self.datasets[old_index]
            buffer_fields = ("cur_pack", "cur_indexes", "cur_state_dict", "cur_tokens", "cur_seq_offset")
            if old_index in self._iterator_keep_buffer:
                self._iterator_buffers[old_index] = zlib.compress(
                    pickle.dumps(tuple(getattr(packed, name) for name in buffer_fields), protocol=5),
                    level=1,
                )
            for name in buffer_fields:
                if hasattr(packed, name):
                    delattr(packed, name)
            aggregation = packed.dataset.dataset
            file_index = aggregation.state_dict["file_shift"] % len(aggregation.datasets)
            reader = aggregation.datasets[file_index]
            reader.close()
            manager = getattr(reader, "stream_attribute_manager", None)
            if manager is not None:
                manager.attribute_to_file.clear()
                manager._meta_dict.clear()
                manager.__dict__.pop("is_valid_attribute_dataset", None)
        state = self._iterator_resume_states.get(index)
        if state is not None:
            self.datasets[index].load_state_dict(state)
        if index in self._iterator_buffers:
            buffer_fields = ("cur_pack", "cur_indexes", "cur_state_dict", "cur_tokens", "cur_seq_offset")
            values = pickle.loads(zlib.decompress(self._iterator_buffers.pop(index)))
            for name, value in zip(buffer_fields, values):
                setattr(self.datasets[index], name, value)
        iterator = self.datasets[index].__iter__(clear_buffer=index not in self._iterator_keep_buffer)
        self.iterators[index] = iterator
        self._active_iterators[index] = iterator

    def load_state_dict(self, state_dict: dict[str, Any]):
        self.resume_cursor_active = True
        self.consumed_samples.update(state_dict["consumed_samples"])
        if "worker_offset" in state_dict:
            # The attached cursor is captured just before the yielding sample
            # advances the dataset counters.
            self.worker_offset = state_dict["worker_offset"] + 1
        if "dataset_weights" in state_dict:
            self.dataset_weights = list(state_dict["dataset_weights"])
            self._refresh_sampling_probabilities()
        if "empty_pass_times" in state_dict:
            self.empty_pass_times.update(state_dict["empty_pass_times"])
        if "used_epochs" in state_dict:
            self.used_epochs.update(state_dict["used_epochs"])
        if "epochs_to_use" in state_dict and state_dict["epochs_to_use"]:
            if any(weight > 0 for weight in state_dict["epochs_to_use"].values()):
                self.epochs_to_use = state_dict["epochs_to_use"]
                warn(
                    "You are loading a checkpoint with `epochs_to_use`, "
                    "but you also set `epochs_to_use` in the config file. "
                    "The `epochs_to_use` in your config file will be ignored."
                )
        if state_dict["rng_state"] is not None:
            self.rng_state.set_state(state_dict["rng_state"])
        if "sample_offsets_to_last_worker" in state_dict:
            self.sample_offsets_to_last_worker = state_dict["sample_offsets_to_last_worker"]
        for dataset in self.datasets:
            if dataset.name in state_dict["multiple_packed_states"]:
                dataset.load_state_dict(state_dict["multiple_packed_states"][dataset.name])

    def __len__(self):
        return sys.maxsize

    def __getitem__(self, _):
        if self.senior_iterator is None:
            self.senior_iterator = iter(self)
        return next(self.senior_iterator)
