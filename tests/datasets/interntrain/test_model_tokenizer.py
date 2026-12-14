"""Verify V4 supervision against the actual 500K checkpoint tokenizer."""

import os
from pathlib import Path

import pytest

from transformers import AutoTokenizer
from xtuner.v1.datasets.interntrain.v4.model_tokenizer import ModelTokenizer


MODEL = Path(os.environ.get("NCP_TRAININIT", "/mnt/afs-ptdata-shared/hsun/models/hero-run-step500000-hf-traininit"))


@pytest.fixture(scope="module")
def tokenizer():
    if not (MODEL / "tokenizer.json").is_file():
        pytest.skip("500K tokenizer assets are unavailable")
    return ModelTokenizer(MODEL)


@pytest.mark.parametrize("text", ["你好，世界！", "हिन्दी भाषा", "<|audio_start|>hello<|audio_end|>", "cafe\u0301"])
def test_encode_matches_checkpoint_hf(tokenizer, text):
    reference = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    assert tokenizer.encode(text, use_eos=False) == reference.encode(text, add_special_tokens=False)
    assert tokenizer.encode(text) == reference.encode(text, add_special_tokens=False) + [reference.eos_token_id]


def test_supervision_is_recomputed_from_model_offsets(tokenizer):
    record = dict(
        format="messages",
        messages=[
            dict(role="user", content="हिन्दी भाषा", loss=False),
            dict(role="assistant", content="उत्तर: नमस्ते!", loss=True),
        ],
    )
    output = tokenizer.encode_messages(record, include_rendered_text=True)
    text, ranges = output["rendered_text"], output["supervised_char_ranges"]
    reference = tokenizer.hf(text, add_special_tokens=False, return_offsets_mapping=True)
    assert output["input_ids"] == reference["input_ids"]
    # Independently classify every token against all supervised character ranges.
    expected = [
        token if i > 0 and any(left <= start < end <= right for left, right in ranges) else -100
        for i, (token, (start, end)) in enumerate(
            zip(reference["input_ids"], reference["offset_mapping"], strict=True)
        )
    ]
    assert output["labels"] == expected
    assert output["loss_token_count"] == sum(label != -100 for label in expected)
    assert output["tokenizer_sha256"] == tokenizer.identity()["files"]["tokenizer.json"]


def test_model_audio_tokens_are_not_data_tokenizer_pieces(tokenizer):
    assert tokenizer.encode("<|audio_start|>", use_eos=False) == [248070]
    assert tokenizer.identity()["vocab_size"] == 248077


def test_long_message_windows_preserve_model_tokens_and_resume(tokenizer, monkeypatch):
    import sys
    import types

    from helpers import NATIVE_ROOT

    native = NATIVE_ROOT / "interntrain"
    for name in (
        "internlm",
        "internlm.utils",
        "internlm.data",
        "internlm.data.streaming",
        "internlm.data.streaming.tokenizer_wrappers",
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(native.joinpath(*name.split(".")))]
        monkeypatch.setitem(sys.modules, name, module)
    from xtuner.v1.datasets.interntrain.v4.v4_messages_wrapper import V4MessagesTokenizationWrapper

    record = dict(
        format="messages",
        messages=[
            dict(role="user", content="hello " * 35000, loss=False),
            dict(role="assistant", content="answer " * 9000, loss=True),
        ],
    )

    class Source:
        name = "fixture/long-message"

        def __iter__(self):
            yield dict(data={"record": record}, aggregation_states={"record": 0})

        def load_state_dict(self, state):
            assert state == {"record": 0}

    def build(policy="window"):
        return V4MessagesTokenizationWrapper(
            Source(), tokenizer, max_length_per_sample=8192, long_sequence_policy=policy
        )

    expected = tokenizer.encode_messages(record)
    assert len(expected["input_ids"]) > 32768
    parts = list(build())
    assert sum((p["data"]["input_ids"] for p in parts), []) == expected["input_ids"]
    assert sum((p["data"]["labels"] for p in parts), []) == expected["labels"][1:] + [-100]
    assert all(len(p["data"]["input_ids"]) <= 8192 for p in parts)
    assert any(all(v == -100 for v in p["data"]["labels"]) for p in parts)
    restored = build()
    restored.load_state_dict(parts[2]["tokenization_states"])
    assert list(restored) == parts[2:]
    restored_again = build()
    restored_again.load_state_dict(parts[4]["tokenization_states"])
    assert list(restored_again) == parts[4:]
    assert build("reject").convert({"record": record}, inspection=True)["rejection_code"] == "requires_longer_context"
