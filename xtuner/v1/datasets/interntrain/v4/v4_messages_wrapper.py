"""Full canonical messages -> native InternTrain ids and once-shifted labels.

This adapter reads only an explicit JSONL record envelope. It never opens old v4 token/mask/packing sidecars. Explicit
window mode preserves every token and target of long conversations.
"""

from __future__ import annotations

from internlm.data.streaming.tokenizer_wrappers.base_wrapper import StreamingTokenizationWrapper

from . import v4_semantics as semantics
from .label_contract import shift_labels_once, validate_unshifted
from .model_tokenizer import ModelTokenizer
from .v4_semantics.segment_schema import validate_segment
from .v4_windowing import CURSOR_KEY, stream_windows, window_metrics


Error = semantics.TokenizationError
QUALITY_METHOD = "supervised_nonprotocol_nonwhitespace_targets_with_explicit_source_payload_v1"


def _record(row):
    if not isinstance(row, dict) or set(row) != {"record"} or not isinstance(row["record"], dict):
        raise Error("invalid_v4_messages_envelope")
    record = row["record"]
    if set(record) - {"format", "messages", "tools", "training_options"} or record.get("format") != "messages":
        raise Error("invalid_v4_messages_record_fields")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise Error("empty_or_invalid_messages")
    for message in messages:
        if not isinstance(message, dict) or set(message) - {
            "role",
            "content",
            "loss",
            "reasoning_content",
            "tool_calls",
            "segments",
            "tool_call_id",
            "name",
        }:
            raise Error("unconsumed_v4_message_fields")
        if type(message.get("loss")) is not bool:
            raise Error("missing_or_invalid_message_loss")
        if "segments" in message:
            segments = message["segments"]
            if not isinstance(segments, list) or not segments:
                raise Error("invalid_segments")
            for segment in segments:
                validate_segment(segment, Error)
    options = record.get("training_options", {})
    if not isinstance(options, dict) or set(options) - {
        "partial_completion",
        "tool_response_mapping",
        "tool_protocol",
    }:
        raise Error("unconsumed_v4_training_options")
    return record


def _has_source_payload(record, tokenizer):
    """Prevent a template-only assistant turn from satisfying the quality gate.

    Loss-bearing tool calls/schemas/responses are real structured targets; they need not contain prose. Exact rendering
    and mask validity stay owned by the original frozen encoder, which runs before this predicate.
    """

    def meaningful(text):
        if not isinstance(text, str):
            return False
        for literal in tokenizer.protocol_literals:
            text = text.replace(literal, "")
        return bool(text.strip())

    for message in record["messages"]:
        active = message["loss"]
        if message.get("segments"):
            for segment in message["segments"]:
                if not segment.get("loss", active):
                    continue
                kind = segment["type"]
                if kind in ("text", "reasoning") and meaningful(segment.get("text")):
                    return True
                if kind == "tool_call" and segment.get("tool_call"):
                    return True
                if kind == "tool_response" and segment.get("tool_response"):
                    return True
                if kind == "tools_schema" and segment.get("tools"):
                    return True
        elif active:
            if meaningful(message.get("content")) or meaningful(message.get("reasoning_content")):
                return True
            if message.get("tool_calls"):
                return True
    return False


class V4MessagesTokenizationWrapper(StreamingTokenizationWrapper):
    """Keep v4 system/tools/reasoning/partial and explicit loss semantics.

    ``convert`` is also the preprocessing/inspection API. A normal conversion
    returns ``input_ids``, once-shifted ``labels`` and explicit metrics. On a
    quality/length rejection, ``inspection=True`` returns metrics plus a stable
    rejection code, without usable input_ids/labels. Native iteration raises on
    rejected input; it never silently drops records.
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        *,
        max_length_per_sample=32768,
        min_length=0,
        keep_extra_info=False,
        long_sequence_policy="reject",
        **kwargs,
    ):
        if long_sequence_policy not in ("reject", "window"):
            raise Error("unknown_long_sequence_policy")
        self.long_sequence_policy = long_sequence_policy
        self._window_resume = None
        if type(min_length) is not int or min_length != 0:
            raise Error("v4_messages_min_length_must_be_zero")
        if type(max_length_per_sample) is not int or max_length_per_sample < 1:
            raise Error("invalid_v4_messages_context_limit")
        if type(keep_extra_info) is not bool:
            raise Error("invalid_v4_messages_extra_info_policy")
        allowed_inert = {"type", "tokenizer_cfg"}
        defaults = {
            "for_valid": False,
            "process_func": None,
            "online_prompt": None,
            "fim_conf": None,
            "always_bos": False,
            "text_field": "content",
            "skip_content_conf": None,
        }
        for key, value in kwargs.items():
            if key in allowed_inert:
                continue
            # The global native pretrain config can carry this buffer hint.
            # Messages encode the entire conversation before optional token windows.
            if key == "tokenizer_chunk_num" and type(value) is int and value > 0:
                continue
            if key not in defaults or type(value) is not type(defaults[key]) or value != defaults[key]:
                raise Error("unreviewed_v4_messages_wrapper_option", key)
        if type(tokenizer) is not ModelTokenizer:
            raise Error("v4_messages_requires_frozen_core_tokenizer")
        tokenizer.assert_compatible(full=True)
        super().__init__(
            dataset,
            tokenizer,
            max_length_per_sample=max_length_per_sample,
            min_length=0,
            keep_extra_info=keep_extra_info,
        )

    def convert(self, row, *, inspection=False, include_rendered_text=False):
        if type(inspection) is not bool or type(include_rendered_text) is not bool:
            raise Error("invalid_v4_messages_inspection_options")
        record = _record(row)
        encoded = self.tokenizer.encode_messages(record, include_rendered_text=include_rendered_text)
        ids = encoded["input_ids"]
        unshifted = encoded["labels"]
        validate_unshifted(ids, unshifted, Error)
        body = sum(self.tokenizer.is_body_target(label) for label in unshifted)
        if not _has_source_payload(record, self.tokenizer):
            body = 0
        result = {key: value for key, value in encoded.items() if key not in ("input_ids", "labels")}
        result.update(
            body_loss_token_count=body,
            quality_count_method=QUALITY_METHOD,
            labels_shifted=True,
            extra_eos_added=False,
            truncated=False,
            context_limit=self.max_length_per_sample,
            accepted=True,
            rejection_code=None,
        )
        rejection = None
        if len(ids) > self.max_length_per_sample and self.long_sequence_policy == "reject":
            rejection = "requires_longer_context"
        elif not body:
            rejection = "no_non_special_body_supervision"
        if rejection:
            result.update(accepted=False, rejection_code=rejection)
            if inspection:
                return result
            raise Error(rejection, "input_tokens=" + str(len(ids)) + ",body_targets=" + str(body))
        result["input_ids"] = ids
        result["labels"] = shift_labels_once(encoded, Error)
        result["long_sequence_policy"] = self.long_sequence_policy
        result.update(window_metrics(result, self.max_length_per_sample, "all"))
        if sum(label != -100 for label in result["labels"]) != encoded["loss_token_count"]:
            raise Error("v4_messages_shift_changed_loss_count")
        return result

    def __iter__(self):
        if self.long_sequence_policy == "window":
            resume, self._window_resume = self._window_resume, None
            yield from stream_windows(
                self.dataset,
                self.convert,
                self.max_length_per_sample,
                resume=resume,
                keep_extra_info=self.keep_extra_info,
                retention="all",
            )
            return
        for item in self.dataset:
            result = self.convert(item["data"])
            output = {
                "data": {"input_ids": result["input_ids"], "labels": result["labels"]},
                "tokenization_states": {key: value for key, value in item.items() if key != "data"},
            }
            if self.keep_extra_info:
                output["extra_info"] = item["data"]
            yield output

    def load_state_dict(self, state):
        # Resume the current window; the native packer applies its inner offset.
        if not isinstance(state, dict):
            raise Error("invalid_window_native_state")
        state = dict(state)
        cursor = state.pop(CURSOR_KEY, None)
        if cursor is not None and self.long_sequence_policy != "window":
            raise Error("window_resume_policy_changed")
        if cursor is None and self.long_sequence_policy == "window":
            raise Error("missing_window_resume_cursor")
        self._window_resume = cursor
        super().load_state_dict(state)
