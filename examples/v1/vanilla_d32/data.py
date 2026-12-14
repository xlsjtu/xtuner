"""A276 tail masks and tokenizer identity, adapted from jyhuang at 9892ab2e.

A shard sidecar's ``tokens`` counts supervised targets, excluding dataset padding.
"""

import hashlib
import json
from pathlib import Path

from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.megatron_indexed import MegatronIndexedDataset


DATA_IDENTITY = "ce8f9b6bf067d6b617123b0912fb7d4de32f053f3ad81853d34749e5974e1964"
TOKENIZER_SHA256 = "ffb7a28b27dabcc333662fd3e0b0005d9e79a1c22e31453ab5a3017fbd5f25c0"


class MaskedIndexedDataset(MegatronIndexedDataset):
    """Keep the prepared shard's real targets and ignore its padded tail."""

    def __init__(self, anno_path, *, sequence_length=8193, **kwargs):
        super().__init__(anno_path, sequence_length=sequence_length, **kwargs)
        self.valid_targets = json.loads(self.prefix.with_suffix(".json").read_text())["tokens"]
        capacity = len(self) * (sequence_length - 1)
        if isinstance(self.valid_targets, bool) or not isinstance(self.valid_targets, int):
            raise ValueError("Shard sidecar tokens must be an integer")
        if not 0 <= self.valid_targets <= capacity:
            raise ValueError("Shard sidecar tokens exceed its indexed target capacity")
        self.targets_per_sample = sequence_length - 1

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        data = super().__getitem__(index)
        valid = max(0, min(self.targets_per_sample, self.valid_targets - index * self.targets_per_sample))
        data["labels"][valid + 1 :] = [-100] * (self.targets_per_sample - valid)
        return data


class MaskedDatasetConfig(DatasetConfig):
    """Reuse native prefix expansion with the prepared dataset's tail masks."""

    class_name: str = "MegatronIndexedDataset"
    sequence_length: int = 8193

    def build(self, tokenize_fn=None):
        return MaskedIndexedDataset(
            self.anno_path,
            name=self.name,
            sequence_length=self.sequence_length,
            sample_ratio=self.sample_ratio,
        )


class PreparedDataloaderConfig(DataloaderConfig):
    """Verify the original backend-only manifest without inventing
    provenance."""

    tokenizer_backend_provenance: str | Path

    def build(self, tokenizer, *args, **kwargs):
        expected = json.loads(Path(self.tokenizer_backend_provenance).read_text())
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if expected.get("backend_sha256") != TOKENIZER_SHA256 or backend is None:
            raise ValueError("Expected the d32 prepared dataset's existing fast-tokenizer provenance")
        actual = hashlib.sha256(backend.to_str().encode("utf-8")).hexdigest()
        if actual != TOKENIZER_SHA256:
            raise ValueError("Tokenizer backend differs from the original d32 prepared data")
        return super().build(tokenizer, *args, **kwargs)


def prepared_dataloader(prefixes: Path, provenance: Path) -> PreparedDataloaderConfig:
    """Construct L+1 source blocks that become L inputs and L supervised
    targets."""
    from xtuner.v1.datasets import PretrainTokenizeFunctionConfig

    return PreparedDataloaderConfig(
        tokenizer_backend_provenance=provenance,
        dataset_config_list=[
            {
                "dataset": MaskedDatasetConfig(anno_path=prefixes, name="a276"),
                "tokenize_fn": PretrainTokenizeFunctionConfig(),
            }
        ],
        pack_level="none",
        pack_max_length=8193,
        pack_to_max_length=False,
        group_by_length=False,
        collator="sft_llm_collator",
        num_workers=2,
    )
