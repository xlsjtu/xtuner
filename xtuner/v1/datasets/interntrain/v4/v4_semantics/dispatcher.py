"""Dispatch canonical records to frozen v1 or ordered native JSON v2 rendering.

The public package API selects the template from the record's tool protocol. The upstream implementation was delivered
as tokenization_v2_candidate.py.
"""

from __future__ import annotations

import hashlib
import unicodedata

from . import tokenization as base
from .segment_schema import validate_segment


TokenizationError = base.TokenizationError
TOKENIZER_REPO = base.TOKENIZER_REPO
TOKENIZER_REVISION = base.TOKENIZER_REVISION
TOKENIZER_SHA256 = base.TOKENIZER_SHA256
DEFAULT_TOKENIZER = base.DEFAULT_TOKENIZER
IM_START, IM_END = base.IM_START, base.IM_END
IGNORE_INDEX = base.IGNORE_INDEX
labels_from_ranges = base.labels_from_ranges
TEMPLATE_VERSION = "qwen35_midtrain_ordered_source_json_v2"
PROTOCOL = "source_canonical_json_v1"
PROTOCOL_TEXT_SHA256 = "b6e78a51251c8dfd416119443e939b56ed9faf581b15597496632175a9112d5e"


def _native(record):
    options = record.get("training_options", {})
    if not isinstance(options, dict):
        raise TokenizationError("invalid_training_options")
    protocol = options.get("tool_protocol")
    if protocol is None:
        return False
    if protocol != PROTOCOL:
        raise TokenizationError("unknown_source_tool_protocol")
    if options.get("partial_completion") or options.get("tool_response_mapping", "strict") != "strict":
        raise TokenizationError("conflicting_source_protocol_options")
    return True


def template_version(record):
    """Return the identity of the rendering branch actually used for this
    record."""
    return TEMPLATE_VERSION if _native(record) else base.TEMPLATE_VERSION


def _identity(value, code):
    value = base._text(value, code)
    if not value:
        raise TokenizationError(code)
    return value


def _call(call):
    if (
        not isinstance(call, dict)
        or set(call) - {"type", "id", "function"}
        or call.get("type", "function") != "function"
        or not isinstance(call.get("function"), dict)
    ):
        raise TokenizationError("invalid_source_json_tool_call")
    function = call["function"]
    if set(function) - {"name", "arguments"}:
        raise TokenizationError("unhandled_source_json_tool_function_fields")
    ident = _identity(call.get("id"), "missing_source_json_tool_call_id")
    name = _identity(function.get("name"), "missing_source_json_tool_name")
    args = function.get("arguments")
    if not isinstance(args, dict):
        raise TokenizationError("source_json_tool_arguments_must_be_object")
    return {"id": ident, "name": name, "arguments": args}


def _response(response):
    if not isinstance(response, dict) or set(response) - {"id", "name", "content", "is_error"}:
        raise TokenizationError("invalid_source_json_tool_response")
    ident = _identity(response.get("id"), "missing_source_json_tool_response_id")
    name = _identity(response.get("name"), "missing_source_json_tool_name")
    error = response.get("is_error")
    if error is not None and type(error) is not bool:
        raise TokenizationError("invalid_source_json_tool_error_flag")
    content = response.get("content")
    if isinstance(content, dict):
        if set(content) != {"type", "value"} or content["type"] != "text":
            raise TokenizationError("unsupported_source_json_tool_response_content")
        content = content["value"]
    content = base._text(content, "invalid_source_json_tool_response_text")
    return {"id": ident, "name": name, "content": content, "is_error": error}


def _json_block(kind, value):
    try:
        text = base.canonical_json(value)
    except (ValueError, TypeError) as exc:
        raise TokenizationError("noncanonical_source_tool_json") from exc
    return "<" + kind + ">\n" + text + "\n</" + kind + ">"


def render_training_text(record):
    if not _native(record):
        return base.render_training_text(record)
    if record.get("format") != "messages" or record.get("tools") is not None:
        raise TokenizationError("source_json_requires_ordered_messages_without_external_tools")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise TokenizationError("empty_or_invalid_messages")
    builder = base._Builder()
    calls = {}
    returned = set()
    protocols = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise TokenizationError("invalid_message")
        role = message.get("role")
        if role not in base.ROLES or role == "system" and index != 0:
            raise TokenizationError("unknown_or_misplaced_source_json_role")
        loss = base._bool(message.get("loss"), "missing_or_invalid_message_loss")
        if any(message.get(k) not in (None, "", []) for k in ("content", "reasoning_content", "tool_calls")):
            raise TokenizationError("segments_conflict_with_message_body")
        segments = message.get("segments")
        if not isinstance(segments, list) or not segments:
            raise TokenizationError("invalid_segments")
        builder.add(IM_START + role + "\n", False)
        for segment in segments:
            if not isinstance(segment, dict):
                raise TokenizationError("invalid_segment")
            kind = segment.get("type")
            active = base._bool(segment.get("loss", loss), "invalid_segment_loss")
            validate_segment(
                segment,
                TokenizationError,
                unknown="unknown_source_json_segment_type",
                unconsumed="unhandled_source_json_segment_fields",
            )
            if kind in ("text", "reasoning"):
                text = base._text(segment.get("text"), "invalid_source_json_segment_text")
                if segment.get("source_field") == "v4_tool_protocol":
                    if (
                        role != "system"
                        or kind != "text"
                        or hashlib.sha256(text.encode()).hexdigest() != PROTOCOL_TEXT_SHA256
                    ):
                        raise TokenizationError("unverified_source_json_tool_protocol")
                    protocols += 1
                if kind == "reasoning":
                    if role != "assistant":
                        raise TokenizationError("nonassistant_reasoning_segment")
                    base._reasoning(builder, text, active)
                else:
                    builder.add(text, active)
            elif kind == "tools_schema":
                tools = segment.get("tools")
                if (
                    role != "system"
                    or not isinstance(tools, list)
                    or not tools
                    or any(not isinstance(x, dict) for x in tools)
                ):
                    raise TokenizationError("invalid_ordered_tools_schema")
                # Position and native schema stay intact. No generic Qwen/XML
                # tool instructions are inserted before or after this block.
                builder.add(_json_block("tools", tools), active)
            elif kind == "tool_call":
                if role != "assistant":
                    raise TokenizationError("nonassistant_tool_call_segment")
                value = _call(segment.get("tool_call"))
                if value["id"] in calls:
                    raise TokenizationError("duplicate_source_json_tool_call_id")
                calls[value["id"]] = value["name"]
                builder.add(_json_block("tool_call", value), active)
            elif kind == "tool_response":
                if role != "tool":
                    raise TokenizationError("tool_response_segment_role_conflict")
                value = _response(segment.get("tool_response"))
                if value["id"] not in calls or value["id"] in returned:
                    raise TokenizationError("unbound_or_duplicate_source_json_tool_response")
                if calls[value["id"]] != value["name"]:
                    raise TokenizationError("source_json_tool_response_name_mismatch")
                returned.add(value["id"])
                builder.add(_json_block("tool_response", value), active)
            else:
                raise TokenizationError("unknown_source_json_segment_type", str(kind))
        builder.add(IM_END, loss)
        builder.add("\n", False)
    if protocols != 1:
        raise TokenizationError("missing_or_duplicate_source_json_protocol")
    return builder.finish()


def render_inference_prompt(record, *, enable_thinking=None):
    """Render the same history and open the next assistant turn.

    Native JSON profiles do not invent an empty think block. Their default prefix is only the assistant header;
    explicit enable_thinking=True starts a native reasoning segment. Other profiles keep the v1 default unchanged.
    """
    if not _native(record):
        return base.render_inference_prompt(
            record, enable_thinking=True if enable_thinking is None else enable_thinking
        )
    if (
        record.get("format") != "messages"
        or not record.get("messages")
        or record["messages"][-1].get("role") not in ("user", "tool")
    ):
        raise TokenizationError("inference_requires_user_or_tool_last")
    if enable_thinking is not None and type(enable_thinking) is not bool:
        raise TokenizationError("invalid_enable_thinking")
    text, _ = render_training_text(record)
    return text + IM_START + "assistant\n" + ("<think>\n" if enable_thinking else "")


class Qwen35Tokenizer(base.Qwen35Tokenizer):
    def encode(self, record, *, include_labels=False, include_rendered_text=False, include_text=False):
        if not _native(record):
            return super().encode(
                record,
                include_labels=include_labels,
                include_rendered_text=include_rendered_text,
                include_text=include_text,
            )
        text, char_ranges = render_training_text(record)
        # Same full-string BPE and conservative offsets contract as frozen v1.
        for boundary in {b for pair in char_ranges for b in pair}:
            if 0 < boundary < len(text):
                left, right = text[boundary - 1], text[boundary]
                if unicodedata.combining(right) or unicodedata.normalize("NFC", left + right) != unicodedata.normalize(
                    "NFC", left
                ) + unicodedata.normalize("NFC", right):
                    raise TokenizationError("unicode_normalization_crosses_mask_boundary")
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        ids = encoding.ids
        ranges = []
        index = 0
        boundary_masked = 0
        first_target_masked = 0
        for token_index, (start, end) in enumerate(encoding.offsets):
            if not 0 <= start < end <= len(text):
                raise TokenizationError("invalid_token_offset")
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
            if active:
                if ranges and ranges[-1][1] == token_index:
                    ranges[-1][1] += 1
                else:
                    ranges.append([token_index, token_index + 1])
        loss_count = sum(end - start for start, end in ranges)
        if not loss_count:
            raise TokenizationError("zero_effective_supervision")
        output = {
            "input_ids": ids,
            "loss_ranges": ranges,
            "num_tokens": len(ids),
            "input_token_count": len(ids),
            "loss_token_count": loss_count,
            "effective_token_count": loss_count,
            "boundary_masked_token_count": boundary_masked,
            "first_token_masked_count": first_target_masked,
            "training_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "tokenizer_sha256": TOKENIZER_SHA256,
            "template_version": TEMPLATE_VERSION,
        }
        if include_labels:
            output["labels"] = labels_from_ranges(ids, ranges)
        if include_rendered_text or include_text:
            output["rendered_text"] = text
            output["supervised_char_ranges"] = char_ranges
        return output


def tokenize_record(record, tokenizer=None, **kwargs):
    return (tokenizer or Qwen35Tokenizer()).encode(record, **kwargs)
