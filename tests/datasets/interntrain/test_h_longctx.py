import copy
import hashlib
import json
import os
import sys

import pytest

from xtuner.v1.datasets.interntrain.longctx_raw import encode_record, legacy_identity, record_key, write_legacy_cache
from xtuner.v1.datasets.interntrain.vendor.source_views import FileMass, build_row_count_index, virtual_sources


class Tokenizer:
    def __init__(self, root=None, *, vocab="fixture"):
        from types import SimpleNamespace

        self.name_or_path = str(root)
        self.backend_tokenizer = SimpleNamespace(to_str=lambda: vocab)
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)
            (root / "tokenizer.json").write_text(vocab)

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [int(x) for x in text.split()]


def row(text="1 2 3", **extra):
    return dict(content=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(), **extra)


class TestHNativeLongContext:
    def test_no_added_eos_and_shift_once(self):
        assert encode_record(row(), Tokenizer(), replay=False, tokenizer_sha256="x") == dict(
            input_ids=[1, 2, 3], labels=[2, 3, -100]
        )

    def test_replay_text_omits_storage_eos_target(self):
        result = encode_record(
            row(format="text", token_len=4, loss_ranges=[[1, 4]], tokenizer_sha256="x"),
            Tokenizer(),
            replay=True,
            tokenizer_sha256="x",
        )
        assert result == dict(input_ids=[1, 2, 3], labels=[2, 3, -100])

    def test_message_mask_is_not_full_text_supervision(self):
        result = encode_record(
            row(format="messages", token_len=3, loss_ranges=[[2, 3]], tokenizer_sha256="x"),
            Tokenizer(),
            replay=True,
            tokenizer_sha256="x",
        )
        assert result["labels"] == [-100, 3, -100]

    def test_replay_coordinate_mismatch_is_fatal(self):
        with pytest.raises(ValueError, match="length"):
            encode_record(
                row(format="messages", token_len=9, loss_ranges=[[1, 2]], tokenizer_sha256="x"),
                Tokenizer(),
                replay=True,
                tokenizer_sha256="x",
            )

    def test_exact_1024_sources_preserve_mass_and_unique_files(self):
        files = [FileMass(str(i), i + 1) for i in range(2048)]
        plan = virtual_sources(files, 1024, seed=42, prefix="test")
        assert len(plan) == 1024
        assert sorted(f.file_id for s in plan for f in s.files) == sorted(f.file_id for f in files)
        assert sum(s.input_tokens for s in plan) == sum(f.input_tokens for f in files)
        assert sum(s.relative_weight for s in plan) == pytest.approx(1)

    @pytest.mark.parametrize("fastpath", [False, True])
    @pytest.mark.skipif(not os.environ.get("H_IT_NATIVE"), reason="requires the frozen H native dependency snapshot")
    def test_real_receiver_window_restore_and_rank_coverage(self, tmp_path, fastpath):
        from xtuner.v1.datasets.interntrain.h_native import activate

        activate(os.environ["H_IT_NATIVE"])
        from functools import partial

        from xtuner.v1.datasets.interntrain.h_native import build_leaves as _build_leaves

        build_leaves = partial(_build_leaves, semantics="legacy_h8k_no_eos_v1")
        from xtuner.v1.datasets.interntrain.indexed_jsonl import get_record_offsets

        # A document spans >2 windows, so a restore must retain its second-window
        # anchor and the native packer's consumed prefix after another save.
        path = tmp_path / "body.jsonl"
        rows = [row(" ".join(str(i % 100 + 1) for i in range(20000))), row("1 2 3")]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        index = tmp_path / "indexes"
        get_record_offsets(path, index)
        counts = build_row_count_index("a" * 64, [("test_0000", "f", range(2))])
        count_path = tmp_path / "counts.json"
        count_path.write_bytes(counts)
        plan = dict(
            count_index=str(count_path),
            count_index_sha256=hashlib.sha256(counts).hexdigest(),
            views_sha256="a" * 64,
            index_root=str(index),
            tokenizer_sha256=hashlib.sha256(b"fixture").hexdigest(),
            sources=[dict(name="test_0000", replay=False, files=[dict(path=str(path), file_id="f")])],
        )
        tokenizer = Tokenizer(tmp_path / "tokenizer")
        leaf = build_leaves(plan, tokenizer, 0, 1, fastpath=fastpath)[0]
        iterator = iter(leaf)
        next(iterator)
        current = next(iterator)
        state = copy.deepcopy(current["packed_states"])
        expected = next(iterator)
        restored = build_leaves(plan, tokenizer, 0, 1, fastpath=fastpath)[0]
        restored.load_state_dict(state)
        replayed = next(iter(restored))
        assert replayed["data"] == expected["data"]
        # The native packer records the consumed pack's next window anchor. Resume
        # must yield the next pack, never repeat the pack already used for training.
        assert len(expected["data"]["input_ids"]) == 8192
        rank0 = list(build_leaves(plan, tokenizer, 0, 2, fastpath=fastpath)[0])
        rank1 = list(build_leaves(plan, tokenizer, 1, 2, fastpath=fastpath)[0])
        assert len(rank0) == 3 and len(rank1) == 1
        assert sum(sum(t != -100 for t in p["data"]["labels"]) for p in rank0 + rank1) == 20001
        empty = build_leaves(plan, tokenizer, 3, 4, fastpath=fastpath)[0]
        assert list(empty) == []
        if fastpath:
            assert empty.dataset.dataset.datasets[0]._record_offsets is None

    @pytest.mark.skipif(not os.environ.get("H_IT_NATIVE"), reason="requires the frozen H native dependency snapshot")
    def test_h_consumed_multiworker_resume_and_independent_offline(self, tmp_path):
        from types import SimpleNamespace

        import torch.distributed as dist

        from xtuner.v1.datasets.interntrain.h_native import activate

        activate(os.environ["H_IT_NATIVE"])
        from functools import partial

        from xtuner.v1.datasets.interntrain.h_native import build_leaves as _build_leaves

        build_leaves = partial(_build_leaves, semantics="legacy_h8k_no_eos_v1")
        from xtuner.v1.datasets.interntrain.h_native import convert_batch
        from xtuner.v1.datasets.interntrain.indexed_jsonl import get_record_offsets
        from xtuner.v1.datasets.interntrain.offline_control import OfflineControlDataloader, fingerprint, write_packs
        from xtuner.v1.datasets.interntrain.prefetch import ConsumedPrefetchDataloader
        from xtuner.v1.datasets.interntrain.vendor.weighted_dataset import StreamingWeightedDataset

        path = tmp_path / "body.jsonl"
        rows = [row(" ".join(str(i % 97 + 1) for i in range(21000))), row("1 2 3 4 5")]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        get_record_offsets(path, tmp_path / "indexes")
        sources = [
            dict(name=f"test_{i:04d}", replay=False, files=[dict(path=str(path), file_id="f")]) for i in range(4)
        ]
        counts = build_row_count_index("b" * 64, [(s["name"], "f", range(2)) for s in sources])
        (tmp_path / "counts.json").write_bytes(counts)
        plan = dict(
            count_index=str(tmp_path / "counts.json"),
            count_index_sha256=hashlib.sha256(counts).hexdigest(),
            views_sha256="b" * 64,
            index_root=str(tmp_path / "indexes"),
            tokenizer_sha256=hashlib.sha256(b"fixture").hexdigest(),
            sources=sources,
        )
        tokenizer = Tokenizer(tmp_path / "tokenizer")
        numeric = tmp_path / "offline"
        # Independent raw pass; no online pack is used to create the token cache.
        write_legacy_cache(numeric, ((record, False) for record in rows), plan=plan, tokenizer=tokenizer)

        def loader(offline=False):
            leaves = build_leaves(plan, tokenizer, 0, 1, offline_dir=str(numeric) if offline else None)
            ds = StreamingWeightedDataset(leaves, dataset_weights=[0.25] * 4, seed=42, dp_rank=0)
            native = SimpleNamespace(
                _dataloader=SimpleNamespace(dataset=ds),
                _dp_rank=0,
                bs_per_iter=1,
                iters_per_step=4,
                _convert=convert_batch,
                train_state=None,
            )
            return ConsumedPrefetchDataloader(native, workers=2, prefetch_factor=2, identity="h-test", seed=42)

        dist.init_process_group("gloo", init_method="file://" + str(tmp_path / "gloo"), rank=0, world_size=1)
        try:
            continuous = loader()
            iterator = iter(continuous)
            first = []
            padding_seen = False
            for _ in range(3):
                batch = next(iterator)
                for item in batch:
                    ctx = item["seq_ctx"]
                    padding = ctx.input_ids.eq(248044)
                    assert item["padding_tokens"] == int(padding.sum())
                    if padding.any():
                        padding_seen = True
                        assert ctx.position_ids[padding].eq(0).all()
                first.append([fingerprint(item) for item in batch])
            assert padding_seen
            continuous.save_checkpoint(tmp_path / "checkpoint")
            expected = [[fingerprint(item) for item in next(iterator)] for _ in range(3)]
            resumed = loader()
            resumed.load_checkpoint(tmp_path / "checkpoint")
            resumed_iterator = iter(resumed)
            assert [[fingerprint(item) for item in next(resumed_iterator)] for _ in range(3)] == expected
            offline = loader(True)
            offline_iterator = iter(offline)
            offline_batches = []
            source_batches = []
            for _ in range(6):
                batch = next(offline_iterator)
                source_batches.append(list(offline.last_batch_sources))
                for item, source in zip(batch, offline.last_batch_sources, strict=True):
                    item["source"] = source
                offline_batches.append(batch)
            assert [[fingerprint(item) for item in batch] for batch in offline_batches] == first + expected
            for candidate in (continuous, resumed, offline):
                candidate.close()
            write_packs(tmp_path / "prepacked", offline_batches, identity="independent-raw-fixture")
            # The real offline training receiver must work after all raw bodies and
            # per-document token caches have been removed from their input paths.
            path.rename(tmp_path / "raw-unavailable.jsonl")
            numeric.rename(tmp_path / "document-cache-unavailable")
            packed = OfflineControlDataloader(tmp_path / "prepacked")
            packed_iterator = iter(packed)
            assert [[fingerprint(item) for item in next(packed_iterator)] for _ in range(3)] == first
            assert packed.last_batch_sources == source_batches[2]
            packed.save_checkpoint(tmp_path / "offline-checkpoint")
            packed_restored = OfflineControlDataloader(tmp_path / "prepacked")
            packed_restored.load_checkpoint(tmp_path / "offline-checkpoint")
            packed_restored_iterator = iter(packed_restored)
            assert [[fingerprint(item) for item in next(packed_restored_iterator)] for _ in range(3)] == expected
        finally:
            dist.destroy_process_group()


@pytest.mark.parametrize("changed", ["tokenizer", "backend", "plan", "code"])
def test_legacy_cache_rejects_changed_identity(tmp_path, changed):
    from xtuner.v1.datasets.interntrain.longctx_raw import validate_legacy_cache

    tokenizer = Tokenizer(tmp_path / "tokenizer")
    plan = dict(tokenizer_sha256=hashlib.sha256(b"fixture").hexdigest(), sources=["original"])
    original = legacy_identity(plan, tokenizer)
    root = tmp_path / "cache"
    write_legacy_cache(root, [(row(), False)], plan=plan, tokenizer=tokenizer)
    if changed == "tokenizer":
        tokenizer = Tokenizer(tmp_path / "other", vocab="other-vocab")
        # Even before cache access, a tokenizer not matching the plan is rejected.
        with pytest.raises(ValueError, match="model tokenizer differs"):
            legacy_identity(plan, tokenizer)
        plan["tokenizer_sha256"] = hashlib.sha256(b"other-vocab").hexdigest()
    elif changed == "backend":
        tokenizer.backend_tokenizer.to_str = lambda: "mutated backend"
    elif changed == "plan":
        plan["sources"] = ["changed"]
    candidate = legacy_identity(plan, tokenizer)
    if changed == "code":
        candidate["code_sha256"] = "changed"
    assert record_key(row(), False, identity=original) != record_key(row(), False, identity=candidate)
    with pytest.raises(ValueError, match="cache plan/tokenizer/code identity differs"):
        validate_legacy_cache(root, candidate)


def test_legacy_requires_explicit_experiment_pin(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from xtuner.v1.datasets.interntrain import h_native

    tokenizer = Tokenizer(tmp_path / "tokenizer")
    plan = dict(
        tokenizer_sha256=hashlib.sha256(b"fixture").hexdigest(),
        sources=[dict(name="test", weight=1)],
        eos_policy="none_added",
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(h_native, "activate", lambda root: "dependency")

    # Activation normally makes the native dependency importable. This guard
    # test bypasses activation, so isolate the downstream import as well.
    def unexpected_dataset(*args, **kwargs):
        raise AssertionError("missing legacy pin must be rejected before constructing datasets")

    monkeypatch.setitem(
        sys.modules,
        "xtuner.v1.datasets.interntrain.vendor.weighted_dataset",
        SimpleNamespace(StreamingWeightedDataset=unexpected_dataset),
    )
    monkeypatch.setattr(h_native.dist, "get_world_size", lambda: 1)
    config = h_native.HNativeDataloaderConfig(
        source_root=str(tmp_path), config_path=str(path), semantics="legacy_h8k_no_eos_v1", pad_token_id=248044
    )
    with pytest.raises(ValueError, match="explicit frozen"):
        config.build(tokenizer, SimpleNamespace(size=lambda: 1), 1, 1, 42)
