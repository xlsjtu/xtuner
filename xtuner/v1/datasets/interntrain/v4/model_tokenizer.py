"""Native InternTrain interface using the checkpoint's actual HF tokenizer.

V4 only supplies rendering and explicit supervision ranges. It does not select the vocabulary, regex, offsets, special
tokens, or tokenizer backend here.
"""

import hashlib
import importlib.metadata
import json
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

from . import v4_semantics as semantics
from .label_contract import validate_unshifted


Error = semantics.TokenizationError


class ModelTokenizer:
    def __init__(self, model_path, use_bos=False, use_eos=True, **kwargs):
        if use_bos is not False or type(use_eos) is not bool:
            raise ValueError("Model tokenizer requires no BOS and an explicit boolean EOS policy")
        if set(kwargs) - {"type", "write_log"}:
            raise ValueError(f"Unknown tokenizer options: {sorted(kwargs)}")
        self.model_path = Path(model_path).resolve()
        self.hf = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=False)
        if not self.hf.is_fast:
            raise ValueError("V4 supervision requires the model tokenizer's exact offsets")
        self._initialize_backend(use_eos)

    @classmethod
    def from_hf(cls, tokenizer, *, use_eos=True):
        """Use the model's already loaded tokenizer with the same V4 checks."""
        if type(use_eos) is not bool:
            raise ValueError("Model tokenizer requires an explicit boolean EOS policy")
        result = cls.__new__(cls)
        result.model_path = Path(tokenizer.name_or_path).resolve()
        result.hf = tokenizer
        if not tokenizer.is_fast:
            raise ValueError("V4 supervision requires the model tokenizer's exact offsets")
        result._initialize_backend(use_eos)
        return result

    def _initialize_backend(self, use_eos):
        self._backend = self.hf.backend_tokenizer
        if self._backend.padding is not None or self._backend.truncation is not None:
            raise ValueError("Model tokenizer must not silently pad or truncate documents")
        self.use_bos, self.use_eos = False, use_eos
        self.bos_id, self.eos_id, self.pad_id = self.hf.bos_token_id, self.hf.eos_token_id, self.hf.pad_token_id
        self.n_words = len(self.hf)
        self._use_eos_policy = use_eos
        self._backend_sha = hashlib.sha256(self._backend.to_str().encode()).hexdigest()
        self._files = {
            name: hashlib.sha256((self.model_path / name).read_bytes()).hexdigest()
            for name in ("tokenizer.json", "tokenizer_config.json")
        }
        core = json.loads(self._backend.to_str())
        self.protocol_token_ids = frozenset(item["id"] for item in core["added_tokens"])
        self.protocol_literals = tuple(item["content"] for item in core["added_tokens"])
        self._body_cache = {}
        for literal, expected in (("<|im_start|>", 248045), ("<|im_end|>", 248046), ("<|endoftext|>", 248044)):
            if self._backend.token_to_id(literal) != expected:
                raise ValueError(f"Model tokenizer is incompatible with the V4 message protocol: {literal}")

    def assert_compatible(self, *, full=False):
        if type(self) is not ModelTokenizer or self.use_bos is not False or self.use_eos is not self._use_eos_policy:
            raise ValueError("Model tokenizer policy changed after admission")
        if self._backend is not self.hf.backend_tokenizer:
            raise ValueError("Model tokenizer backend was replaced")
        if full:
            if hashlib.sha256(self._backend.to_str().encode()).hexdigest() != self._backend_sha:
                raise ValueError("Model tokenizer backend changed after admission")
            for name, expected in self._files.items():
                if hashlib.sha256((self.model_path / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Model tokenizer asset changed: {name}")

    def identity(self):
        self.assert_compatible(full=True)
        return dict(
            schema_version="model-owned-v4-tokenizer-v1",
            model_path=str(self.model_path),
            files=self._files,
            loaded_backend_sha256=self._backend_sha,
            transformers_version=importlib.metadata.version("transformers"),
            tokenizers_version=importlib.metadata.version("tokenizers"),
            tokenizer_class=type(self.hf).__name__,
            vocab_size=self.n_words,
            pretrain_eos_id=self.eos_id,
            messages_im_end_id=248046,
        )

    def encode(self, text, use_bos=None, use_eos=None):
        self.assert_compatible()
        if not isinstance(text, str) or use_bos not in (None, False):
            raise ValueError("Invalid text/BOS policy")
        if use_eos is not None and type(use_eos) is not bool:
            raise ValueError("Invalid EOS policy")
        ids = self.hf.encode(text, add_special_tokens=False)
        if self.use_eos if use_eos is None else use_eos:
            ids.append(self.eos_id)
        return ids

    __call__ = encode

    def decode(self, ids):
        return self.hf.decode(list(map(int, ids)), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def id_to_piece(self, token_id):
        return self._backend.id_to_token(int(token_id))

    def get_pieces_positions(self, text):
        return [0] + [right for _, right in self._backend.encode(text, add_special_tokens=False).offsets]

    def is_body_target(self, token_id):
        if token_id in self.protocol_token_ids or token_id == -100:
            return False
        if token_id not in self._body_cache:
            self._body_cache[token_id] = bool(self.decode([token_id]).strip())
        return self._body_cache[token_id]

    def encode_messages(self, record, *, include_rendered_text=False):
        """Encode a full record with UNSHIFTED labels; no EOS or window shift
        is added.

        Supervised labels equal input_ids at the same position. Pass this output through
        V4MessagesTokenizationWrapper.convert before windowing.
        """
        self.assert_compatible()
        text, char_ranges = semantics.render_training_text(record)
        for boundary in {b for pair in char_ranges for b in pair}:
            if 0 < boundary < len(text):
                left, right = text[boundary - 1], text[boundary]
                if unicodedata.combining(right) or unicodedata.normalize("NFC", left + right) != (
                    unicodedata.normalize("NFC", left) + unicodedata.normalize("NFC", right)
                ):
                    raise Error("unicode_normalization_crosses_mask_boundary")
        encoded = self.hf(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        labels, ranges = [], []
        index = boundary_masked = first_target_masked = 0
        for token_index, (start, end) in enumerate(encoded["offset_mapping"]):
            if not 0 <= start < end <= len(text):
                raise Error("invalid_token_offset")
            while index < len(char_ranges) and char_ranges[index][1] <= start:
                index += 1
            active = False
            if index < len(char_ranges):
                left, right = char_ranges[index]
                active = left <= start and end <= right
                if not active and max(left, start) < min(right, end):
                    boundary_masked += 1
            if token_index == 0 and active:
                active = False
                first_target_masked = 1
            labels.append(ids[token_index] if active else -100)
            if active:
                if ranges and ranges[-1][1] == token_index:
                    ranges[-1][1] += 1
                else:
                    ranges.append([token_index, token_index + 1])
        count = sum(label != -100 for label in labels)
        if not count:
            raise Error("zero_effective_supervision")
        result = dict(
            input_ids=ids,
            labels=labels,
            loss_ranges=ranges,
            num_tokens=len(ids),
            input_token_count=len(ids),
            loss_token_count=count,
            effective_token_count=count,
            boundary_masked_token_count=boundary_masked,
            first_token_masked_count=first_target_masked,
            training_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            tokenizer_sha256=self._files["tokenizer.json"],
            loaded_backend_sha256=self._backend_sha,
            template_version=semantics.template_version(record),
            labels_shifted=False,
        )
        validate_unshifted(ids, labels, Error)
        if include_rendered_text:
            result.update(rendered_text=text, supervised_char_ranges=char_ranges)
        return result
