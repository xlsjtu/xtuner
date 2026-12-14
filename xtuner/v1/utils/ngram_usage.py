# Adapted from ByteFoundry bytefoundry/training/ngram_usage.py.
"""Bounded CPU statistics for sampled n-gram coverage, collisions and row
visits."""

import json
import math
from collections import deque
from pathlib import Path

import numpy as np


def _architecture_key(architecture):
    return json.dumps(architecture, sort_keys=True)


class NgramUsage:
    window_samples = 10

    def __init__(self, architecture, table_sizes, start_step=0):
        self.architecture = _architecture_key(architecture)
        self.order = architecture["max_order"]
        self.split = architecture["num_subtables"]
        self.sizes = np.asarray(table_sizes, dtype=np.int64)
        self.offsets = np.r_[0, np.cumsum(self.sizes[:-1])]
        self.byte_offsets = np.r_[0, np.cumsum((self.sizes + 7) // 8)]
        self.bits = np.zeros(self.byte_offsets[-1], dtype=np.uint8)
        self.covered = np.zeros(len(self.sizes), dtype=np.int64)
        self.window = deque(maxlen=self.window_samples)
        self.sampled_positions = 0
        self.start_step = self.last_step = start_step

    def update(self, sample, iteration):
        # Leading -1 rows are transport padding, not model inputs.
        sample = sample[sample[:, 0] >= 0]
        if not len(sample):
            return {}
        self.window.append(sample)
        self.sampled_positions += len(sample)
        self.last_step = iteration
        for head in range(len(self.sizes)):
            ids = np.unique(sample[:, self.order + head]) - self.offsets[head]
            bitmap = self.bits[self.byte_offsets[head] : self.byte_offsets[head + 1]]
            masks = (1 << (ids % 8)).astype(np.uint8)
            self.covered[head] += np.count_nonzero((bitmap[ids // 8] & masks) == 0)
            np.bitwise_or.at(bitmap, ids // 8, masks)

        window = np.concatenate(self.window)
        values = {
            "engram/sampled_positions": self.sampled_positions,
            "engram/coverage_start_step": self.start_step,
            "engram/collision_window_positions": len(window),
            "engram/collision_window_samples": len(self.window),
        }
        for order in range(2, self.order + 1):
            heads = slice((order - 2) * self.split, (order - 1) * self.split)
            # Effective token tuples, not hash IDs, define distinct n-grams.
            # Keeping tuples also avoids overflow for large vocabularies/orders.
            _, indices = np.unique(window[:, :order], axis=0, return_index=True)
            buckets = window[indices, self.order :][:, heads]
            distinct = len(indices)
            single_distinct = sum(len(np.unique(column)) for column in buckets.T)
            joint_distinct = len(np.unique(buckets, axis=0))
            # Count every sampled lookup, including repeated n-grams and collisions.
            table_counts = [np.unique(column, return_counts=True)[1] for column in window[:, self.order :][:, heads].T]
            row_counts = np.concatenate(table_counts)
            p50, p90, p99 = np.percentile(row_counts, [50, 90, 99], method="linear")
            hot_visits = 0
            for counts in table_counts:
                hot_rows = math.ceil(len(counts) / 100)
                hot_visits += np.partition(counts, -hot_rows)[-hot_rows:].sum()
            prefix = f"engram/ngram_{order}"
            values.update(
                {
                    f"{prefix}_sampled_coverage_percent": 100 * self.covered[heads].sum() / self.sizes[heads].sum(),
                    f"{prefix}_collision_percent": 100 * (1 - single_distinct / (distinct * self.split)),
                    f"{prefix}_joint_collision_percent": 100 * (1 - joint_distinct / distinct),
                    f"{prefix}_window_distinct": distinct,
                    f"{prefix}_window_row_visits_p50": float(p50),
                    f"{prefix}_window_row_visits_p90": float(p90),
                    f"{prefix}_window_row_visits_p99": float(p99),
                    f"{prefix}_window_row_visits_max": int(row_counts.max()),
                    f"{prefix}_window_singleton_rows_percent": 100
                    * np.count_nonzero(row_counts == 1)
                    / len(row_counts),
                    f"{prefix}_window_top1pct_access_percent": 100 * float(hot_visits) / (len(window) * self.split),
                }
            )
        return values

    def snapshot(self):
        return {
            "architecture": self.architecture,
            "bits": self.bits.copy(),
            "covered": self.covered.copy(),
            "window": np.concatenate(self.window)
            if self.window
            else np.empty((0, self.order + len(self.sizes)), dtype=np.int64),
            "window_lengths": np.array([len(sample) for sample in self.window]),
            "sampled_positions": self.sampled_positions,
            "start_step": self.start_step,
            "last_step": self.last_step,
        }

    @staticmethod
    def save(path, state):
        path = Path(path)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **state)
        temporary.replace(path)

    def restore(self, path):
        with np.load(path, allow_pickle=False) as state:
            if _architecture_key(json.loads(state["architecture"].item())) != self.architecture:
                raise ValueError("N-gram usage statistics have a different architecture.")
            self.bits = state["bits"]
            self.covered = state["covered"]
            lengths = state["window_lengths"]
            self.window.clear()
            if len(lengths):
                self.window.extend(np.split(state["window"], np.cumsum(lengths)[:-1]))
            for name in ("sampled_positions", "start_step", "last_step"):
                setattr(self, name, int(state[name]))
