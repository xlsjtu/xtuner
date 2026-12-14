"""Source ladder data identities and physical-context batching."""

import hashlib
import json
from functools import partial
from pathlib import Path

import torch
from pydantic import Field

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.datasets.collator import sft_llm_collator
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.datasets.megatron_indexed import resolve_megatron_prefixes


DATA_HASHES = {
    "config.json": "25c0bc53014596f322226f259991c8b4a5a4715af53bb20db846c65fddd4e28f",
    "summary.json": "254aa3fbbfb9a05709b862dc3d94ec86782369c512c0ba311ad58f18fc7cf286",
    "eval/heldout_100m/manifest.json": "3eaa77fa3b417bbddaddc2f2e5c7f0ed5f874280160ee60300423c94d8b6d7e1",
}


def verify_data_contract(root: Path) -> dict:
    """Check original producer metadata and prefix order without embedding
    paths."""
    for relative, digest in DATA_HASHES.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Ladder dataset identity differs: {relative}")
    prefixes = resolve_megatron_prefixes(root / "data_args_path.txt")
    expected = [f"olmo_500b_qwen35_part{i:03d}_text_document" for i in range(16)]
    if [prefix.name for prefix in prefixes] != expected:
        raise ValueError("Ladder train prefix order differs from the source contract")
    return json.loads((root / "eval/heldout_100m/manifest.json").read_text())


def physical_batch_collator(instances: list[dict], *, physical_micro_batch: int, **kwargs) -> list[dict]:
    """Preserve document boundaries while sharing one vanilla balancing
    context.

    Source sample counts remain explicit so native checkpoint resume advances by the original dataset rows, not the
    number of packed contexts.
    """
    items = sft_llm_collator(instances, **kwargs)
    if len(items) % physical_micro_batch:
        raise ValueError("Local batch must be divisible by physical_micro_batch")
    packed = []
    for start in range(0, len(items), physical_micro_batch):
        group = items[start : start + physical_micro_batch]
        contexts = [item["seq_ctx"] for item in group]
        if any(ctx.num_padding for ctx in contexts):
            raise ValueError("Ladder physical batches require exact unpadded source blocks")
        packed.append(
            {
                "seq_ctx": SequenceContext.cat(contexts),
                "shifted_labels": torch.cat([item["shifted_labels"] for item in group], dim=-1),
                "source_sample_count": len(group),
            }
        )
    return packed


class LadderDataloaderConfig(DataloaderConfig):
    """Pack vanilla physical minibatches before native model-input
    preparation."""

    physical_micro_batch: int = Field(default=1, ge=1)

    def build_collator(self) -> partial:
        return partial(physical_batch_collator, physical_micro_batch=self.physical_micro_batch)
