"""Real provider fixtures for the Trainer's consumed-cursor checkpoint path."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def require_provider_assets():
    if not all(os.environ.get(name) for name in ("H_IT_NATIVE", "H_IT_INITIAL")):
        pytest.skip("requires the frozen H provider snapshot and model tokenizer")


def load_tokenizer():
    from transformers import AutoTokenizer
    from xtuner.v1.datasets.interntrain.h_native import activate

    activate(os.environ["H_IT_NATIVE"])
    return AutoTokenizer.from_pretrained(os.environ["H_IT_INITIAL"], local_files_only=True)


def make_plan(root, tokenizer, *, empty=False):
    from xtuner.v1.datasets.interntrain.indexed_jsonl import get_record_offsets
    from xtuner.v1.datasets.interntrain.provider_semantics import PROVIDER
    from xtuner.v1.datasets.interntrain.vendor.source_views import build_row_count_index

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    sources, counts = [], []
    names = ["alpha", "beta"] + (["empty"] if empty else [])
    for name in names:
        path = root / f"{name}.jsonl"
        rows = []
        for i in range(64):
            text = "short" if name == "empty" else f"{name} document {i} " + (f"word{i} " * (73 + i * 3))
            rows.append(dict(content=text, text_sha256=hashlib.sha256(text.encode()).hexdigest()))
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        get_record_offsets(path, root / "indexes")
        sources.append(
            dict(
                name=name,
                replay=False,
                files=[dict(path=str(path), file_id=name)],
                weight=1000000.0 if name == "empty" else 1.0,
            )
        )
        counts.append((name, name, range(len(rows))))
    count_bytes = build_row_count_index("a" * 64, counts)
    (root / "counts.json").write_bytes(count_bytes)
    plan = dict(
        sources=sources,
        count_index=str(root / "counts.json"),
        count_index_sha256=hashlib.sha256(count_bytes).hexdigest(),
        views_sha256="a" * 64,
        index_root=str(root / "indexes"),
        semantics=PROVIDER,
        eos_policy="provider_document_eos",
        context_length=64,
        tokenizer_sha256=hashlib.sha256((Path(tokenizer.name_or_path) / "tokenizer.json").read_bytes()).hexdigest(),
    )
    path = root / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def build_loader(plan, tokenizer, mesh, *, workers, sp_size=1, packing="native"):
    from xtuner.v1.datasets.interntrain.h_native import HNativeDataloaderConfig
    from xtuner.v1.datasets.interntrain.prefetch import ConsumedPrefetchDataloader
    from xtuner.v1.datasets.interntrain.provider_semantics import PROVIDER

    config = HNativeDataloaderConfig(
        source_root=os.environ["H_IT_NATIVE"],
        config_path=str(plan),
        semantics=PROVIDER,
        context_length=64,
        workers=workers,
        prefetch_factor=3,
        sequence_parallel_size=sp_size,
        packing=packing,
        obfd_buffer_tokens=256 if packing == "obfd" else None,
    )
    loader = config.build(tokenizer, mesh, global_batch_size=mesh.size(), micro_batch_size=1, seed=42, total_step=30)
    assert isinstance(loader, ConsumedPrefetchDataloader)
    return loader


def canonical(value):
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), tuple(value.shape), value.tolist())
    if isinstance(value, np.ndarray):
        return (str(value.dtype), tuple(value.shape), value.tolist())
    if isinstance(value, dict):
        return {key: canonical(part) for key, part in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(part) for part in value]
    return value


def observe(loader, iterator):
    batch = next(iterator)
    values = []
    for item in batch:
        ctx = item["seq_ctx"]
        values.append(
            dict(
                tokens=ctx.input_ids,
                labels=item["shifted_labels"],
                positions=ctx.position_ids,
                boundaries=ctx.cu_seq_lens_q,
                padding=item["padding_tokens"],
            )
        )
    return canonical(dict(batch=values, sources=list(loader.last_batch_sources), state=loader.get_state_dict()))


def exercise_resume(root, factory):
    """Save at step 3 (worker phase 1), compare five batches, and save/reload
    again."""
    from xtuner.v1.train.trainer import Trainer

    root = Path(root)
    loaders = []
    try:
        continuous = factory()
        loaders.append(continuous)
        iterator = iter(continuous)
        # Do not request a checkpoint while a worker has never supplied a batch.
        # The production guard remains strict; the measured checkpoint is step 3.
        for _ in range(3):
            next(iterator)
        before = canonical(continuous.get_state_dict())
        assert before["consumer"]["samples"] == 3
        if continuous.loader.num_workers:
            assert before["consumer"]["next_worker"] == 1
            assert set(before["consumer"]["worker_cursors"]) == {0, 1}
        Trainer._save_dataloader(SimpleNamespace(_dataloader=continuous), root / "first")
        assert canonical(continuous.get_state_dict()) == before
        expected = [observe(continuous, iterator) for _ in range(5)]
        restored = factory()
        loaders.append(restored)
        Trainer._resume_dataloader(SimpleNamespace(_dataloader=restored), root / "first")
        assert canonical(restored.get_state_dict()) == before
        resumed = iter(restored)
        assert [observe(restored, resumed) for _ in range(2)] == expected[:2]
        second_state = canonical(restored.get_state_dict())
        Trainer._save_dataloader(SimpleNamespace(_dataloader=restored), root / "second")
        assert canonical(restored.get_state_dict()) == second_state
        again = factory()
        loaders.append(again)
        Trainer._resume_dataloader(SimpleNamespace(_dataloader=again), root / "second")
        assert canonical(again.get_state_dict()) == second_state
        again_iterator = iter(again)
        assert [observe(again, again_iterator) for _ in range(3)] == expected[2:]
        return before, expected
    finally:
        for loader in loaders:
            loader.close()
