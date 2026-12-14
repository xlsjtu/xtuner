"""Real tokenizer and native reference comparisons, run on an H CPU RJob."""

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from xtuner.v1.datasets.interntrain.h_native import activate, build_leaves
from xtuner.v1.datasets.interntrain.provider_semantics import (
    PROVIDER,
    encode_provider_replay,
    provider_record_windows,
    verify_native_semantics,
)
from xtuner.v1.datasets.interntrain.vendor.source_views import build_row_count_index


@pytest.fixture(scope="module")
def tokenizer():
    if not os.environ.get("H_IT_INITIAL") or not os.environ.get("H_IT_NATIVE"):
        pytest.skip("provider integration requires the actual frozen H tokenizer and native snapshot")
    activate(os.environ["H_IT_NATIVE"])
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.environ["H_IT_INITIAL"], local_files_only=True)


def row(text, **extra):
    return dict(content=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(), **extra)


def plan_for(tmp_path, rows, replay=False, source_count=1):
    from xtuner.v1.datasets.interntrain.indexed_jsonl import get_record_offsets

    raw = tmp_path / "source.jsonl"
    raw.write_text("".join(json.dumps(value, ensure_ascii=False) + "\n" for value in rows))
    get_record_offsets(raw, tmp_path / "indexes")
    sources = [
        dict(
            name=f"source_{i:04d}", replay=replay, files=[dict(path=str(raw), file_id="file")], weight=1 / source_count
        )
        for i in range(source_count)
    ]
    counts = build_row_count_index("a" * 64, [(s["name"], "file", range(len(rows))) for s in sources])
    (tmp_path / "counts.json").write_bytes(counts)
    return dict(
        count_index=str(tmp_path / "counts.json"),
        count_index_sha256=hashlib.sha256(counts).hexdigest(),
        views_sha256="a" * 64,
        index_root=str(tmp_path / "indexes"),
        tokenizer_sha256="test",
        sources=sources,
    )


def test_locked_provider_components(tokenizer):
    receipt = verify_native_semantics(os.environ["H_IT_NATIVE"])
    assert receipt["profile"] == PROVIDER
    assert receipt["external_q35_data_source_verified"] is False
    from xtuner.v1.datasets.interntrain import v4

    # All shipped files, including local helpers with source=null, must match
    # their local receipt. This does not authenticate unavailable upstream code.
    local = Path(v4.__file__).parent
    for name, metadata in json.loads((local / "upstream.json").read_text()).items():
        assert hashlib.sha256((local / name).read_bytes()).hexdigest() == metadata["sha256"], name


def resolve_with_real_trainer(tokenizer, config):
    from types import SimpleNamespace

    from xtuner.v1.config import FSDPConfig
    from xtuner.v1.train.trainer import Trainer

    trainer = object.__new__(Trainer)
    trainer._sp_size = 1
    trainer._resolve_config_conflicts(
        tokenizer, SimpleNamespace(compile_cfg=False), config, FSDPConfig(torch_compile=False)
    )


def test_trainer_keeps_existing_generic_tokenizer_padding_policy():
    from types import SimpleNamespace

    from xtuner.v1.datasets.config import DataloaderConfig

    config = DataloaderConfig(pad_token_id=0)
    resolve_with_real_trainer(SimpleNamespace(pad_token_id=248044), config)
    assert config.pad_token_id == 248044


def test_real_trainer_resolution_then_provider_loader_build(tmp_path, tokenizer):
    from types import SimpleNamespace

    import torch.distributed as dist

    from xtuner.v1.datasets.interntrain.h_native import HNativeDataloaderConfig

    plan = plan_for(tmp_path, [row("alpha " * 80)], source_count=1024)
    plan.update(
        semantics=PROVIDER,
        eos_policy="provider_document_eos",
        context_length=64,
        tokenizer_sha256=hashlib.sha256((Path(tokenizer.name_or_path) / "tokenizer.json").read_bytes()).hexdigest(),
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    config = HNativeDataloaderConfig(source_root=os.environ["H_IT_NATIVE"], config_path=str(path), context_length=64)
    assert tokenizer.pad_token_id == 248044
    resolve_with_real_trainer(tokenizer, config)
    assert config.pad_token_id == 0
    mesh = SimpleNamespace(size=lambda: 1, get_local_rank=lambda: 0)
    dist.init_process_group("gloo", init_method="file://" + str(tmp_path / "gloo"), rank=0, world_size=1)
    try:
        loader = config.build(tokenizer, mesh, global_batch_size=1, micro_batch_size=1, seed=42, total_step=2)
        batch = next(iter(loader))
        assert batch[0]["seq_ctx"].input_ids.shape == (1, 64)
        assert batch[0]["padding_tokens"] == 0
        # Preserving the native policy must not weaken the loader's own guard.
        config.pad_token_id = 248044
        with pytest.raises(ValueError, match="semantics/context/EOS/padding"):
            config.build(tokenizer, mesh, global_batch_size=1, micro_batch_size=1, seed=42, total_step=2)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("context", [8192, 262144])
def test_native_chunking_filter_cut_and_repeated_resume(tmp_path, tokenizer, context):
    from internlm.data.streaming.aggregation_dataset import StreamingAggregationDataset
    from internlm.data.streaming.jsonl_dataset import StreamingJsonlDataset
    from internlm.data.streaming.packed_dataset import StreamingPackedDatasetWithCut
    from internlm.data.streaming.tokenizer_wrappers.pretrain_wrapper import StreamingPretrainTokenizationWrapper

    from xtuner.v1.datasets.interntrain.q35_tokenizer import Q35Tokenizer

    # Cross character-tokenizer boundaries and multiple native pack boundaries.
    # Short documents exercise min_length=50; literal EOD must not be deduplicated.
    rows = [
        row("short"),
        row(("alpha beta gamma delta 中英文标点，é。 " * (context // 2))),
        row("alpha " * (context * 3)),
        row("alpha " * 70 + "<|endoftext|>"),
        row("tail"),
    ]
    plan = plan_for(tmp_path, rows)
    native = StreamingPretrainTokenizationWrapper(
        StreamingAggregationDataset(
            [StreamingJsonlDataset(str(tmp_path / "source.jsonl"), data_rank=0, data_world_size=1)], name="reference"
        ),
        Q35Tokenizer(os.environ["H_IT_INITIAL"], use_bos=False, use_eos=True),
        max_length_per_sample=context,
        min_length=50,
        tokenizer_chunk_num=max(8, (context + 1023) // 1024),
        always_bos=False,
    )
    reference = [
        item["data"]
        for item in StreamingPackedDatasetWithCut(
            name="reference", dataset=native, packed_length=context, dataset_type_id=0, drop_last=True
        )
    ]
    leaf = build_leaves(plan, tokenizer, 0, 1, context_length=context)[0]
    actual = list(leaf)
    assert len(actual) >= 4
    assert [item["data"] for item in actual] == reference
    assert all(len(item["data"]["input_ids"]) == context for item in actual)
    assert all(-1 not in item["data"]["type_ids"] for item in actual)
    # Restore twice, including a save immediately after the first restore.
    restored = build_leaves(plan, tokenizer, 0, 1, context_length=context)[0]
    restored.load_state_dict(copy.deepcopy(actual[0]["packed_states"]))
    iterator = iter(restored)
    second = next(iterator)

    # Native cut emits an empty fragment when resume lands on an exact cut.
    # XTuner's conversion removes only zero-length attention segments.
    def effective(data):
        value = copy.deepcopy(data)
        value["cu_seqlens"] = list(dict.fromkeys(value["cu_seqlens"]))
        return value

    assert effective(second["data"]) == effective(actual[1]["data"])
    resumed_again = build_leaves(plan, tokenizer, 0, 1, context_length=context)[0]
    resumed_again.load_state_dict(copy.deepcopy(second["packed_states"]))
    assert effective(next(iter(resumed_again))["data"]) == effective(actual[2]["data"])


def test_independent_record_filter_eos_and_shift(tokenizer):
    assert (
        list(
            provider_record_windows(
                row("short"), tokenizer, replay=False, tokenizer_sha256="test", context_length=8192
            )
        )
        == []
    )
    text = "alpha " * 70 + "<|endoftext|>"
    windows = list(
        provider_record_windows(row(text), tokenizer, replay=False, tokenizer_sha256="test", context_length=8192)
    )
    assert len(windows) == 1
    ids, labels = windows[0]["input_ids"], windows[0]["labels"]
    assert ids[-2:] == [248044, 248044]  # literal EOD plus native document EOS
    assert labels == ids[1:] + [-100]


def test_replay_text_restores_eos_in_supervision_coordinates(tokenizer):
    text = "alpha beta gamma"
    ids = tokenizer.encode(text, add_special_tokens=False) + [248044]
    encoded = encode_provider_replay(
        row(text, format="text", token_len=len(ids), loss_ranges=[[1, len(ids)]], tokenizer_sha256="test"),
        tokenizer,
        tokenizer_sha256="test",
    )
    assert encoded == dict(input_ids=ids, labels=ids[1:] + [-100])
    masked_eos = encode_provider_replay(
        row(text, format="text", token_len=len(ids), loss_ranges=[[1, len(ids) - 1]], tokenizer_sha256="test"),
        tokenizer,
        tokenizer_sha256="test",
    )
    assert masked_eos["labels"][-2:] == [-100, -100]


def test_rendered_messages_match_preserved_canonical_v4(tokenizer):
    from types import SimpleNamespace

    from xtuner.v1.datasets.interntrain.v4.model_tokenizer import ModelTokenizer
    from xtuner.v1.datasets.interntrain.v4.v4_messages_wrapper import V4MessagesTokenizationWrapper

    model = ModelTokenizer(os.environ["H_IT_INITIAL"], use_eos=True)
    record = dict(
        format="messages",
        messages=[
            dict(role="user", content="Question?", loss=False),
            dict(role="assistant", content="The answer is forty two.", loss=True),
        ],
    )
    rendered = model.encode_messages(record, include_rendered_text=True)
    text = rendered["rendered_text"]
    expected = V4MessagesTokenizationWrapper(
        SimpleNamespace(name="reference"), model, max_length_per_sample=8192, long_sequence_policy="window"
    ).convert(dict(record=record))
    actual = encode_provider_replay(
        row(
            text,
            format="messages",
            record=record,
            token_len=len(rendered["input_ids"]),
            loss_ranges=rendered["loss_ranges"],
            tokenizer_sha256="test",
        ),
        tokenizer,
        tokenizer_sha256="test",
    )
    assert actual["input_ids"] == expected["input_ids"]
    assert actual["labels"] == expected["labels"]
    assert actual["input_ids"][-1] != 248044
    assert -100 in actual["labels"][:-1]


def test_replay_rejects_old_or_wrong_coordinates(tokenizer):
    text = "alpha beta gamma"
    ids = tokenizer.encode(text, add_special_tokens=False)
    with pytest.raises(ValueError, match="length"):
        encode_provider_replay(
            row(text, format="text", token_len=len(ids), loss_ranges=[[1, len(ids)]], tokenizer_sha256="test"),
            tokenizer,
            tokenizer_sha256="test",
        )
    with pytest.raises(ValueError, match="different tokenizer"):
        encode_provider_replay(
            row(text, format="messages", token_len=len(ids), loss_ranges=[[1, len(ids)]], tokenizer_sha256="old"),
            tokenizer,
            tokenizer_sha256="test",
        )


def test_legacy_caches_and_unspecified_profile_rejected(tmp_path, tokenizer):
    plan = plan_for(tmp_path, [row("alpha " * 20000)])
    with pytest.raises(ValueError, match="legacy numeric caches"):
        build_leaves(plan, tokenizer, 0, 1, offline_dir="old-cache")
    with pytest.raises(ValueError, match="unknown"):
        build_leaves(plan, tokenizer, 0, 1, semantics="guess")


def test_actual_replay_against_original_rendering_and_saved_masks(tokenizer):
    import importlib
    import importlib.util
    import sys

    root = Path(
        "/mnt/shared-storage-user/linzhouhan/kyyang/longctx_174b_20261105_be00f9a165570dce/longctx_ncp_replay43b_v1/raw"
    )
    rendering = root / "native_rendering"
    expected_sha = {
        "tokenization.py": "8932dc94ef3f6f8fb8e5eafb80a6ef0e7ff1c44790b41d456f6b94d1be386972",
        "tokenization_v2_candidate.py": "9c8c65eabc76ca52d58894a10cafb835577c3a9dcfc20064da38c9913a1017c5",
    }
    for name, expected in expected_sha.items():
        assert hashlib.sha256((rendering / name).read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location("original_v4_rendering", rendering / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    original = importlib.import_module("original_v4_rendering.tokenization_v2_candidate")
    from tokenizers import Tokenizer

    # The archived renderer's tokenizer class pins another model asset. Do not
    # bypass that guard. Rendering is checked against original code, while BPE
    # is independently loaded from the E5/raw-delivery tokenizer below.
    asset = root / "tokenizer_475k/tokenizer.json"
    asset_sha = hashlib.sha256(asset.read_bytes()).hexdigest()
    assert asset_sha == hashlib.sha256((Path(os.environ["H_IT_INITIAL"]) / "tokenizer.json").read_bytes()).hexdigest()
    reference = Tokenizer.from_file(str(asset))
    reference.no_truncation()
    reference.no_padding()
    manifest = json.loads((root / "manifest.json").read_text())
    selected = {}
    for entry in manifest["files"]:
        selected.setdefault(entry["source"], entry["path"])
    samples = []
    for source, path in selected.items():
        with (root / path).open() as stream:
            for line in range(2):
                value = json.loads(stream.readline())
                actual = encode_provider_replay(value, tokenizer, tokenizer_sha256=asset_sha)
                if value["format"] == "messages":
                    text, spans = original.render_training_text(value["record"])
                    assert text == value["content"]
                    encoded = reference.encode(text, add_special_tokens=False)
                    ids = encoded.ids
                    labels = [
                        token if i > 0 and any(left <= start < end <= right for left, right in spans) else -100
                        for i, (token, (start, end)) in enumerate(zip(ids, encoded.offsets, strict=True))
                    ]
                    assert original.labels_from_ranges(ids, value["loss_ranges"]) == labels
                    assert actual == dict(input_ids=ids, labels=labels[1:] + [-100])
                else:
                    ids = reference.encode(value["content"], add_special_tokens=False).ids + [248044]
                    labels = [-100] * len(ids)
                    for left, right in value["loss_ranges"]:
                        labels[left:right] = ids[left:right]
                    assert actual == dict(input_ids=ids, labels=labels[1:] + [-100])
                assert len(actual["input_ids"]) == value["token_len"]
                samples.append(
                    dict(
                        source=source,
                        path=path,
                        line=line,
                        format=value["format"],
                        token_len=value["token_len"],
                        text_sha256=value["text_sha256"],
                    )
                )
    assert len(selected) == 32
    assert any(sample["format"] == "messages" for sample in samples)
    assert any(sample["format"] == "text" for sample in samples)
    if os.environ.get("H_IT_OUTPUT"):
        (Path(os.environ["H_IT_OUTPUT"]) / "REAL_REPLAY_REFERENCE.json").write_text(
            json.dumps(
                dict(
                    passed=True,
                    source_hashes=expected_sha,
                    model_and_raw_tokenizer_sha256=asset_sha,
                    archived_renderer_tokenizer_sha256=original.TOKENIZER_SHA256,
                    archived_tokenizer_class_used=False,
                    samples=samples,
                    scope="two original records per source, all 32 replay43B sources; not full-corpus qualification",
                ),
                indent=2,
            )
            + "\n"
        )


@pytest.mark.parametrize("profile", ["v1", "v2"])
def test_v4_dispatch_identity_segments_and_shift_contract(tokenizer, profile):
    """Compare both public branches to the archived renderer and independent
    BPE.

    The v2 protocol literal and tool shapes come from the provider's published tests/test_v4_messages_native.py
    fixture, without relaxing its hash guard.
    """
    import importlib
    import importlib.util
    import sys
    from types import SimpleNamespace

    from xtuner.v1.datasets.interntrain.v4 import v4_semantics
    from xtuner.v1.datasets.interntrain.v4.label_contract import shift_labels_once
    from xtuner.v1.datasets.interntrain.v4.model_tokenizer import ModelTokenizer
    from xtuner.v1.datasets.interntrain.v4.v4_messages_wrapper import V4MessagesTokenizationWrapper
    from xtuner.v1.datasets.interntrain.v4.v4_windowing import windows

    archived = Path(
        "/mnt/shared-storage-user/linzhouhan/kyyang/longctx_174b_20261105_be00f9a165570dce/"
        "longctx_ncp_replay43b_v1/raw/native_rendering"
    )
    assert hashlib.sha256((archived / "tokenization.py").read_bytes()).hexdigest() == (
        "8932dc94ef3f6f8fb8e5eafb80a6ef0e7ff1c44790b41d456f6b94d1be386972"
    )
    assert hashlib.sha256((archived / "tokenization_v2_candidate.py").read_bytes()).hexdigest() == (
        "9c8c65eabc76ca52d58894a10cafb835577c3a9dcfc20064da38c9913a1017c5"
    )
    spec = importlib.util.spec_from_file_location("dispatch_reference", archived / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    original = importlib.import_module("dispatch_reference.tokenization_v2_candidate")
    record = json.loads((Path(__file__).parent / "fixtures/v4_dispatch.json").read_text())[profile]
    text, spans = original.render_training_text(record)
    reference = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = reference["input_ids"]
    labels = [
        token if i and any(left <= start < end <= right for left, right in spans) else -100
        for i, (token, (start, end)) in enumerate(zip(ids, reference["offset_mapping"], strict=True))
    ]
    model = ModelTokenizer.from_hf(tokenizer)
    encoded = model.encode_messages(record, include_rendered_text=True)
    version = original.base.TEMPLATE_VERSION if profile == "v1" else original.TEMPLATE_VERSION
    assert encoded["template_version"] == v4_semantics.template_version(record) == version
    assert encoded["input_ids"] == ids
    assert encoded["labels"] == labels
    assert encoded["labels_shifted"] is False
    assert encoded["rendered_text"] == text
    assert encoded["supervised_char_ranges"] == spans
    wrapper = V4MessagesTokenizationWrapper(
        SimpleNamespace(name="contract"), model, max_length_per_sample=31, long_sequence_policy="window"
    )
    converted = wrapper.convert({"record": record}, include_rendered_text=True)
    assert converted["labels_shifted"] is True
    assert converted["template_version"] == version
    assert converted["labels"] == labels[1:] + [-100]
    assert converted["loss_token_count"] == sum(label != -100 for label in labels)
    parts = list(windows(converted, 31))
    assert sum((part[0]["input_ids"] for part in parts), []) == ids
    assert sum((part[0]["labels"] for part in parts), []) == labels[1:] + [-100]
    with pytest.raises(ValueError, match="expected_explicit_unshifted"):
        shift_labels_once(converted)
    with pytest.raises(ValueError, match="shifted"):
        list(windows(encoded, 31))
    # source_field stays provenance; text and per-segment loss reach rendering.
    altered = copy.deepcopy(record)
    segment = altered["messages"][-1]["segments"][-1]
    segment["source_field"] = "other_source_column"
    assert v4_semantics.render_training_text(altered) == (text, spans)
    segment["text"] += " Extra answer."
    segment["loss"] = False
    changed_text, changed_spans = v4_semantics.render_training_text(altered)
    assert " Extra answer." in changed_text
    assert not any(left <= changed_text.index(" Extra answer.") < right for left, right in changed_spans)
    segment["unhandled_field"] = "must not disappear"
    with pytest.raises(v4_semantics.TokenizationError):
        v4_semantics.render_training_text(altered)
    with pytest.raises(v4_semantics.TokenizationError):
        wrapper.convert({"record": altered})
