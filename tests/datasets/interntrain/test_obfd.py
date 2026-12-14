"""Native OBFD parity, loss-label preservation and consumed-cursor recovery."""

import copy
import importlib.util
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch.distributed as dist

from xtuner.v1.datasets.interntrain.h_native import HNativeDataloaderConfig, activate


if not os.environ.get("H_IT_NATIVE"):
    pytest.skip("requires the actual pinned InternTrain source snapshot", allow_module_level=True)
activate(os.environ["H_IT_NATIVE"])
from xtuner.v1.datasets.interntrain.obfd_packer import StreamingPackedDatasetWithOBFD, pack_obfd  # noqa: E402


class Chunks:
    """Like native pretrain wrapper: several chunks share one document cursor."""

    def __init__(self, rows):
        self.rows, self.start = rows, 0

    def load_state_dict(self, state):
        self.start = state["row"]

    def __iter__(self):
        for row in range(self.start, len(self.rows)):
            for data in self.rows[row]:
                yield dict(data=copy.deepcopy(data), tokenization_states=dict(row=row))
        self.start = len(self.rows)


def chunks(lengths):
    result, next_token = [], 1
    for size in lengths:
        ids = list(range(next_token, next_token + size))
        labels = [value if i % 3 else -100 for i, value in enumerate(ids)]
        result.append(dict(input_ids=ids, labels=labels))
        next_token += size
    return result


def leaf(rows, **kwargs):
    return StreamingPackedDatasetWithOBFD(
        name="native",
        dataset=Chunks(rows),
        packed_length=kwargs.pop("packed_length", 16),
        buffer_tokens=kwargs.pop("buffer_tokens", 32),
        buffer_documents=kwargs.pop("buffer_documents", 7),
        dataset_type_id=3,
        drop_last=False,
        **kwargs,
    )


def brute(lengths, capacity):
    bins, available, clock = [], [], []
    for document in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        size = lengths[document]
        if not size:
            continue
        fits = [i for i in range(len(bins)) if available[i] >= size]
        if fits:
            index = min(fits, key=lambda i: (available[i], -clock[i]))
        else:
            index = len(bins)
            bins.append([])
            available.append(capacity)
            clock.append(0)
        bins[index].append(document)
        available[index] -= size
        clock[index] = document + len(lengths) * sum(map(len, bins))
    return bins, available


@pytest.mark.parametrize("seed", range(8))
def test_native_core_matches_reference(seed):
    rng = np.random.RandomState(seed)
    lengths = rng.randint(0, 17, size=125).astype(np.int64)
    boundaries, indices, remaining = pack_obfd(lengths, 16)
    bins = [indices[boundaries[i] : boundaries[i + 1]].tolist() for i in range(len(remaining))]
    expected, padding = brute(lengths.tolist(), 16)
    assert bins == expected and remaining.tolist() == padding
    reference_path = os.environ.get("OBFD_REFERENCE_SO")
    if not reference_path:
        pytest.fail("compiled unmodified upstream reference is required")
    spec = importlib.util.spec_from_file_location("helpers_cpp", reference_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stream = []
    for pack, padding in zip(bins, remaining):
        stream.extend(pack)
        stream.extend([-1] * int(padding))
    actual = module.pack_documents(
        np.arange(len(lengths), dtype=np.int32), lengths.astype(np.int32), 16, "obfd", -1, 1, "drop"
    )
    assert actual.tolist() == stream


def test_native_rendering_keeps_tokens_labels_positions_and_padding():
    documents = chunks([9, 7, 6, 3, 16, 1, 4])
    actual = list(leaf([documents]))
    expected = Counter((i, y) for doc in documents for i, y in zip(doc["input_ids"], doc["labels"]))
    observed = Counter()
    for item in actual:
        data = item["data"]
        assert len(data["input_ids"]) == len(data["labels"]) == len(data["indexes"]) == 16
        assert data["cu_seqlens"][0] == 0 and data["cu_seqlens"][-1] == 16
        assert all(right > left for left, right in zip(data["cu_seqlens"], data["cu_seqlens"][1:]))
        for i, y, kind, pos in zip(data["input_ids"], data["labels"], data["type_ids"], data["indexes"]):
            if kind == -1:
                assert i == 0 and y == -100 and pos == 0
            else:
                observed[(i, y)] += 1
    assert observed == expected


@pytest.mark.parametrize("buffer_tokens,buffer_documents", [(16, 1), (17, 3), (32, 7), (1000, 256)])
def test_resume_every_bin_and_save_again_within_same_native_document(buffer_tokens, buffer_documents):
    documents = chunks([13, 4, 7, 15, 2, 9, 3, 16, 1, 5, 6, 8])
    rows = [documents[:9], documents[9:]]
    options = dict(buffer_tokens=buffer_tokens, buffer_documents=buffer_documents)
    reference = list(leaf(rows, **options))
    for stop in range(len(reference)):
        saved = copy.deepcopy(reference[stop]["packed_states"])
        restored = leaf(rows, **options)
        restored.load_state_dict(saved)
        suffix = list(restored)
        assert suffix == reference[stop + 1 :]
        if suffix:
            second = leaf(rows, **options)
            second.load_state_dict(suffix[0]["packed_states"])
            assert list(second) == reference[stop + 2 :]


def test_corrupted_input_and_changed_buffer_are_rejected():
    rows = [chunks([9, 7, 5, 2])]
    cursor = next(iter(leaf(rows)))["packed_states"]
    changed = leaf(rows, buffer_tokens=64)
    with pytest.raises(ValueError, match="incompatible"):
        changed.load_state_dict(cursor)
    corrupt = copy.deepcopy(rows)
    corrupt[0][0]["labels"][0] = 1234
    changed = leaf(corrupt)
    changed.load_state_dict(cursor)
    with pytest.raises(ValueError, match="window/order"):
        next(iter(changed))


def observed_tokens(packs):
    return Counter(
        (token, label)
        for pack in packs
        for token, label, kind in zip(pack["data"]["input_ids"], pack["data"]["labels"], pack["data"]["type_ids"])
        if kind != -1
    )


def expected_tokens(documents):
    return Counter((token, label) for data in documents for token, label in zip(data["input_ids"], data["labels"]))


def test_tail_carry_reduces_window_padding_and_flushes_only_at_eof():
    documents = chunks([14, 6, 6, 14])
    actual = list(leaf([documents], buffer_tokens=16, buffer_documents=4))
    assert [pack["data"]["input_ids"].count(0) for pack in actual] == [2, 2, 4]
    assert observed_tokens(actual) == expected_tokens(documents)
    cursors = [pack["packed_states"]["obfd"] for pack in actual]
    assert [len(cursor["pending"]) for cursor in cursors] == [1, 2, 0]
    assert all("carry" not in cursor for cursor in cursors)


@pytest.mark.parametrize("context_length", [1024, 8192, 65536])
def test_long_context_chunks_and_carried_cursor_stay_bounded(context_length):
    scale = context_length // 1024
    documents = chunks([context_length, 900 * scale, 100 * scale, 100 * scale, 900 * scale])
    options = dict(packed_length=context_length, buffer_tokens=context_length, buffer_documents=8)
    actual = list(leaf([documents], **options))
    assert all(len(pack["data"]["input_ids"]) == context_length for pack in actual)
    assert observed_tokens(actual) == expected_tokens(documents)
    assert any(len(data["input_ids"]) == context_length for data in documents)
    for index, pack in enumerate(actual):
        cursor = pack["packed_states"]["obfd"]
        key = "pending" if "pending" in cursor else "carry"
        assert sum(len(data["input_ids"]) for data in cursor[key]) <= context_length
        restored = leaf([documents], **options)
        restored.load_state_dict(pack["packed_states"])
        assert list(restored) == actual[index + 1 :]


@pytest.mark.parametrize("key", ["carry", "pending"])
def test_corrupted_carried_tokens_are_rejected(key):
    documents = chunks([14, 6, 6, 14, 14, 6, 6, 14])
    rows = [documents]
    reference = list(leaf(rows, buffer_tokens=32, buffer_documents=4))
    packed = next(pack for pack in reference if pack["packed_states"]["obfd"].get(key))
    cursor = copy.deepcopy(packed["packed_states"])
    cursor["obfd"][key][0]["input_ids"][0] += 100000
    restored = leaf(rows, buffer_tokens=32, buffer_documents=4)
    restored.load_state_dict(cursor)
    with pytest.raises(ValueError, match="carried tokens/labels"):
        next(iter(restored))


def test_identity_hashes_are_cached_at_initialization(monkeypatch):
    from examples.v1.ncp_d48_gr_ngram.formal_obfd import StreamingPackedDatasetWithOBFD as FormalOBFD

    formal = FormalOBFD(
        name="native",
        dataset=Chunks([chunks([4])]),
        packed_length=16,
        buffer_tokens=32,
        buffer_documents=4,
        dataset_type_id=3,
        drop_last=False,
    )
    packers = [leaf([chunks([4])]), formal]
    expected = [packer._identity() for packer in packers]

    def unexpected_read(_path):
        raise AssertionError("identity source was read after initialization")

    monkeypatch.setattr(Path, "read_bytes", unexpected_read)
    assert [packer._identity() for packer in packers] == expected


def test_formal_cut_migration_still_preserves_remaining_chunks():
    import hashlib
    import pickle

    from examples.v1.ncp_d48_gr_ngram.formal_obfd import StreamingPackedDatasetWithOBFD

    documents = chunks([14, 6, 6, 14, 14, 6, 6, 14])
    skip_tokens = sum(len(data["input_ids"]) for data in documents[:2])
    original = dict(seq_offset=skip_tokens, tokenization_states=dict(row=0))
    migration = dict(
        schema="formal-cut-to-obfd-v1",
        skip_tokens=skip_tokens,
        original_packed_state=original,
        source_packed_sha256=hashlib.sha256(pickle.dumps(original, protocol=4)).hexdigest(),
    )
    packed = StreamingPackedDatasetWithOBFD(
        name="native",
        dataset=Chunks([documents]),
        packed_length=16,
        buffer_tokens=32,
        buffer_documents=4,
        dataset_type_id=3,
        drop_last=False,
    )
    packed.load_state_dict(dict(tokenization_states=dict(row=0), cut_migration=migration))
    actual = list(packed)
    assert observed_tokens(actual) == expected_tokens(documents[2:])
    assert all(len(pack["data"]["input_ids"]) == 16 for pack in actual)
    assert all(pack["packed_states"]["obfd"]["identity"]["schema"].endswith("tail-carry") for pack in actual)
    restored = StreamingPackedDatasetWithOBFD(
        name="native",
        dataset=Chunks([documents]),
        packed_length=16,
        buffer_tokens=32,
        buffer_documents=4,
        dataset_type_id=3,
        drop_last=False,
    )
    restored.load_state_dict(actual[0]["packed_states"])
    assert list(restored) == actual[1:]


@pytest.mark.parametrize("packing", ["obfd", "native_pad"])
@pytest.mark.parametrize("workers", [0, 2])
def test_real_provider_consumed_checkpoint_twice(tmp_path, workers, packing):
    from provider_checkpoint_helpers import exercise_resume, load_tokenizer, make_plan

    tokenizer = load_tokenizer()
    plan = make_plan(tmp_path / "data", tokenizer)
    mesh = SimpleNamespace(size=lambda: 1, get_local_rank=lambda: 0)
    dist.init_process_group("gloo", init_method="file://" + str(tmp_path / "gloo"), rank=0, world_size=1)
    try:

        def factory():
            return HNativeDataloaderConfig(
                source_root=os.environ["H_IT_NATIVE"],
                config_path=str(plan),
                context_length=64,
                packing=packing,
                obfd_buffer_tokens=256,
                obfd_buffer_documents=9,
                workers=workers,
                prefetch_factor=3,
            ).build(tokenizer, mesh, global_batch_size=1, micro_batch_size=1, seed=42, total_step=30)

        exercise_resume(tmp_path / "checkpoint", factory)
    finally:
        dist.destroy_process_group()


def test_obfd_never_enables_historical_offline_profile():
    from xtuner.v1.datasets.interntrain.h_native import build_leaves

    with pytest.raises(ValueError, match="provider semantics"):
        build_leaves({}, None, 0, 1, semantics="legacy_h8k_no_eos_v1", packing="obfd")


@pytest.mark.parametrize("packing", ["obfd", "native_pad"])
@pytest.mark.parametrize("replay", [False, True])
def test_real_multichunk_tokenizer_eos_and_replay_masks(tmp_path, replay, packing):
    from provider_checkpoint_helpers import load_tokenizer
    from test_provider_semantics import plan_for, row

    from xtuner.v1.datasets.interntrain.h_native import build_leaves

    tokenizer = load_tokenizer()
    text = "alpha beta 中文 token " * 3000
    data = row(text)
    if replay:
        size = len(tokenizer.encode(text, add_special_tokens=False)) + 1
        data.update(format="text", tokenizer_sha256="test", token_len=size, loss_ranges=[[2, 20], [size // 2, size]])
    plan = plan_for(tmp_path, [data], replay=replay)

    def factory():
        return build_leaves(
            plan,
            tokenizer,
            0,
            1,
            context_length=1024,
            packing=packing,
            obfd_buffer_tokens=2048,
            obfd_buffer_documents=9,
        )[0]

    expected = Counter()
    for item in factory().dataset:
        expected.update(zip(item["data"]["input_ids"], item["data"]["labels"]))
    reference = list(factory())
    actual = Counter()
    for item in reference:
        value = item["data"]
        actual.update(
            (token, label)
            for token, label, kind in zip(value["input_ids"], value["labels"], value["type_ids"])
            if kind != -1
        )
    assert actual == expected
    assert any(token == 248044 for token, _label in expected)
    for stop in range(len(reference)):
        restored = factory()
        restored.load_state_dict(reference[stop]["packed_states"])
        assert list(restored) == reference[stop + 1 :]


@pytest.mark.parametrize("packing", ["obfd", "native_pad"])
@pytest.mark.parametrize("workers", [0, 2])
def test_obfd_dp2_sp2_consumed_checkpoint(tmp_path, workers, packing):
    import subprocess
    import sys

    target = Path(__file__).with_name("test_distributed_checkpoint.py")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=4",
            str(target),
            str(tmp_path),
            str(workers),
            packing,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
