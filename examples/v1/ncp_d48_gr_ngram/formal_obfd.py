"""Formal OBFD with the explicit legacy CUT cursor migration boundary."""

from __future__ import annotations

import copy
import hashlib
import pickle
from pathlib import Path
from typing import Any

from xtuner.v1.datasets.interntrain.obfd_packer import StreamingPackedDatasetWithOBFD as _OnlineOBFD


class StreamingPackedDatasetWithOBFD(_OnlineOBFD):
    def _build_identity(self) -> dict[str, Any]:
        return dict(
            super()._build_identity(),
            migration_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )

    def load_state_dict(self, state_dict):
        migration = state_dict.get("cut_migration")
        if migration is None:
            self._cut_resume = None
            return super().load_state_dict(state_dict)
        if (
            migration.get("schema") != "formal-cut-to-obfd-v1"
            or type(migration.get("skip_tokens")) is not int
            or migration["skip_tokens"] < 0
            or migration.get("source_packed_sha256")
            != hashlib.sha256(pickle.dumps(migration["original_packed_state"], protocol=4)).hexdigest()
            or state_dict.get("tokenization_states") != migration["original_packed_state"]["tokenization_states"]
            or migration["skip_tokens"] != migration["original_packed_state"]["seq_offset"]
        ):
            raise ValueError("Invalid explicit CUT to OBFD migration cursor")
        self._resume = None
        self._cut_resume = copy.deepcopy(migration)
        self.dataset.load_state_dict(state_dict["tokenization_states"])

    def yield_packs(self, iterator, clear_buffer=True):
        migration = getattr(self, "_cut_resume", None)
        self._cut_resume = None
        if migration is None:
            yield from super().yield_packs(iterator, clear_buffer)
            return
        remaining = migration["skip_tokens"]
        start = migration["original_packed_state"]["tokenization_states"]
        skipped_chunks = 0
        while remaining:
            try:
                item = next(iterator)
            except StopIteration as error:
                raise ValueError("CUT migration ended before its consumed token offset") from error
            if item["tokenization_states"] != start:
                raise ValueError("CUT migration token offset crossed its tokenizer record")
            size = len(item["data"]["input_ids"])
            if size <= 0 or size > remaining:
                # Formal CUT counted the intentionally discarded remainder of its last chunk.
                raise ValueError("CUT migration cursor is not a whole-chunk boundary")
            remaining -= size
            skipped_chunks += 1
        for pack in super().yield_packs(iterator, clear_buffer):
            cursor = pack["packed_states"]["obfd"]
            if cursor["window_start"] == start:
                cursor["skip_chunks"] += skipped_chunks
            yield pack
