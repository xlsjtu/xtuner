"""Versioned, loss-aware Qwen3.5 encoding. No truncation or segment BPE
joining.

The canonical training representation is text or ordered messages. This module renders it once, tokenizes the complete
string once, and maps character loss intervals to token offsets. Tokens straddling a mask boundary are conservatively
masked and counted. Tokens and all intervals use zero-based half-open offsets.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, cast

from .segment_schema import V1_SEGMENT_TYPES, validate_segment


TOKENIZER_REPO = "Qwen/Qwen3.5-0.8B"
TOKENIZER_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TEMPLATE_VERSION = "qwen35_midtrain_preserve_reasoning_tools_v1"
DEFAULT_TOKENIZER = Path(__file__).resolve().parents[2] / "marin-cluster/models/qwen3.5-0.8b-tokenizer"
IGNORE_INDEX = -100
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
ROLES = {"system", "user", "assistant", "tool"}
TOOL_PROMPT = """# Tools

You have access to the following functions:

<tools>
{tools}
</tools>

If you choose to call a function, use this format:
<tool_call>
<function=example_function_name>
<parameter=example_parameter>
value
</parameter>
</function>
</tool_call>
Tool responses may identify the function name and its one-based call index within the preceding assistant turn. Responses remain in their original order.
"""


class TokenizationError(ValueError):
    """Stable reason code for explicit quarantine, never silent record
    dropping."""

    def __init__(self, code: str, detail: str = ""):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}" if detail else code)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


class _Builder:
    def __init__(self):
        self.parts: list[str] = []
        self.loss: list[list[int]] = []
        self.length = 0

    def add(self, text: str, loss: bool):
        if not isinstance(text, str) or type(loss) is not bool:
            raise TokenizationError("invalid_text_or_loss")
        if not text:
            return
        start, end = self.length, self.length + len(text)
        self.parts.append(text)
        self.length = end
        if loss:
            if self.loss and self.loss[-1][1] == start:
                self.loss[-1][1] = end
            else:
                self.loss.append([start, end])

    def finish(self):
        return "".join(self.parts), self.loss


def _bool(value: Any, code: str) -> bool:
    if type(value) is not bool:
        raise TokenizationError(code)
    return value


def _text(value: Any, code: str) -> str:
    if not isinstance(value, str):
        raise TokenizationError(code)
    return value


def _strict_object_json(value: str):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise TokenizationError("duplicate_tool_argument_key")
            out[k] = v
        return out

    try:
        return json.loads(
            value, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite"))
        )
    except (ValueError, TypeError) as exc:
        raise TokenizationError("invalid_tool_arguments_json") from exc


def _call_text(call: dict) -> str:
    if not isinstance(call, dict):
        raise TokenizationError("invalid_tool_call")
    if call.get("type", "function") != "function":
        raise TokenizationError("unsupported_tool_call_type")
    function = call.get("function", call)
    if not isinstance(function, dict):
        raise TokenizationError("invalid_tool_function")
    name = _text(function.get("name"), "invalid_tool_function_name")
    if not re.fullmatch(r"[^<>\r\n=]+", name):
        raise TokenizationError("unsafe_tool_function_name")
    args = function.get("arguments", {})
    if isinstance(args, str):
        args = _strict_object_json(args)
    if not isinstance(args, dict):
        raise TokenizationError("tool_arguments_must_be_object")
    # Preserve all original fields: unexpected semantics must be handled by renderer.
    if set(function) - {"name", "arguments", "id", "type"}:
        raise TokenizationError("unhandled_tool_function_fields")
    if "function" in call and set(call) - {"function", "id", "type"}:
        raise TokenizationError("unhandled_tool_call_fields")
    parts = ["<tool_call>\n"]
    call_id = call.get("id", function.get("id"))
    if call_id is not None:
        _text(call_id, "invalid_tool_call_id")
    parts.append("<function=" + name + ">\n")
    for key, value in args.items():
        if not isinstance(key, str) or not re.fullmatch(r"[^<>\r\n=]+", key):
            raise TokenizationError("unsafe_tool_parameter_name")
        # JSON scalar types retain their semantics; strings keep their content.
        rendered = value if isinstance(value, str) else canonical_json(value)
        parts.append("<parameter=" + key + ">\n" + rendered + "\n</parameter>\n")
    parts.append("</function>\n</tool_call>")
    return "".join(parts)


def _reasoning(builder: _Builder, text: str, loss: bool):
    builder.add("<think>\n", loss)
    builder.add(text, loss)
    builder.add("\n</think>\n\n", loss)


def _assistant_body(builder: _Builder, message: dict, loss: bool, *, partial: bool = False):
    if partial:
        content = _text(message.get("content"), "partial_completion_requires_inline_content")
        if (
            not content.lstrip().startswith("<think>")
            or "</think>" in content
            or content.count("<think>") != 1
            or any(message.get(k) not in (None, "", []) for k in ("segments", "reasoning_content", "tool_calls"))
        ):
            raise TokenizationError("invalid_partial_completion")
        builder.add(content, loss)
        return
    if "segments" in message:
        if any(message.get(k) not in (None, "", []) for k in ("content", "reasoning_content", "tool_calls")):
            raise TokenizationError("segments_conflict_with_message_body")
        segments = message["segments"]
        if not isinstance(segments, list) or not segments:
            raise TokenizationError("invalid_segments")
        # Ordered segments can carry late reasoning or interleaved tool calls.
        if not any(s.get("type") == "reasoning" for s in segments if isinstance(s, dict)):
            builder.add("<think>\n\n</think>\n\n", loss)
        for segment in segments:
            if not isinstance(segment, dict):
                raise TokenizationError("invalid_segment")
            active = _bool(segment.get("loss", loss), "invalid_segment_loss")
            kind = validate_segment(segment, TokenizationError, kinds=V1_SEGMENT_TYPES, unknown="unknown_segment_type")
            if kind == "text":
                builder.add(_text(segment.get("text"), "invalid_segment_text"), active)
            elif kind == "reasoning":
                _reasoning(builder, _text(segment.get("text"), "invalid_reasoning"), active)
            elif kind == "tool_call":
                builder.add(_call_text(cast(dict, segment.get("tool_call"))), active)
            else:
                raise TokenizationError("unknown_segment_type", str(kind))
        return
    content = _text(message.get("content", ""), "invalid_message_content")
    reasoning = message.get("reasoning_content")
    if reasoning is not None:
        reasoning = _text(reasoning, "invalid_reasoning")
        if content.lstrip().startswith("<think>"):
            raise TokenizationError("duplicate_reasoning_representations")
        _reasoning(builder, reasoning, loss)
    elif content.lstrip().startswith("<think>"):
        if "</think>" not in content:
            raise TokenizationError("unclosed_embedded_reasoning")
    else:
        builder.add("<think>\n\n</think>\n\n", loss)
    builder.add(content, loss)
    calls = message.get("tool_calls")
    if calls is not None:
        if not isinstance(calls, list):
            raise TokenizationError("invalid_tool_calls")
        for index, call in enumerate(calls):
            if content or index:
                builder.add("\n\n" if index == 0 else "\n", loss)
            builder.add(_call_text(call), loss)


def render_training_text(record: dict) -> tuple[str, list[list[int]]]:
    """Return exact model-visible text and supervised character intervals."""
    builder = _Builder()
    kind = record.get("format")
    if kind == "text":
        text = _text(record.get("text"), "invalid_document_text")
        if not text:
            raise TokenizationError("empty_document")
        builder.add(text, True)
        if not text.endswith(IM_END):
            builder.add(IM_END, True)
        return builder.finish()
    if kind != "messages":
        raise TokenizationError("unknown_training_format", str(kind))
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise TokenizationError("empty_or_invalid_messages")
    options = record.get("training_options", {})
    if not isinstance(options, dict):
        raise TokenizationError("invalid_training_options")
    partial = _bool(options.get("partial_completion", False), "invalid_partial_completion_option")
    association = options.get("tool_response_mapping", "strict")
    if association not in {"strict", "source_order_no_explicit_ids"}:
        raise TokenizationError("unknown_tool_response_mapping")
    if partial and messages[-1].get("role") != "assistant":
        raise TokenizationError("partial_completion_requires_last_assistant")
    tools = record.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise TokenizationError("tools_must_be_list")
    if tools:
        if any(not isinstance(t, dict) for t in tools):
            raise TokenizationError("invalid_tool_schema")
        builder.add(IM_START + "system\n", False)
        builder.add(TOOL_PROMPT.format(tools="\n".join(canonical_json(t) for t in tools)), False)
        if messages[0].get("role") == "system":
            msg = messages[0]
            active = _bool(msg.get("loss"), "missing_or_invalid_message_loss")
            builder.add("\n", False)
            builder.add(_text(msg.get("content", ""), "invalid_system_content"), active)
        builder.add(IM_END + "\n", False)
    tool_group = False
    pending_calls: list[dict] = []
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise TokenizationError("invalid_message")
        role = message.get("role")
        if role not in ROLES:
            raise TokenizationError("unknown_message_role", str(role))
        active = _bool(message.get("loss"), "missing_or_invalid_message_loss")
        if role == "system":
            if i != 0:
                raise TokenizationError("system_message_not_first")
            if tools:
                continue
        if role != "assistant" and any(
            message.get(k) not in (None, "", []) for k in ("reasoning_content", "tool_calls", "segments")
        ):
            raise TokenizationError("nonassistant_structured_body")
        if role == "tool":
            identity = []
            call_id, name = message.get("tool_call_id"), message.get("name")
            if call_id is not None:
                _text(call_id, "invalid_tool_call_id")
            if name is not None:
                _text(name, "invalid_tool_name")
            available = [c for c in pending_calls if not c["used"]]
            if call_id is not None:
                candidates = [c for c in available if c["id"] == call_id]
            elif name is not None:
                candidates = [c for c in available if c["name"] == name]
            else:
                candidates = available
            anonymous_source_group = (
                association == "source_order_no_explicit_ids"
                and call_id is None
                and name is None
                and available
                and all(c["id"] is None for c in pending_calls)
            )
            if anonymous_source_group:
                # Count observations to reject extra responses, but do not infer
                # or emit a call-to-response correspondence absent in the source.
                available[0]["used"] = True
            elif pending_calls or call_id is not None:
                if len(candidates) != 1:
                    raise TokenizationError("ambiguous_tool_response_association")
                matched = candidates[0]
                if name is not None and name != matched["name"]:
                    raise TokenizationError("tool_response_name_mismatch")
                matched["used"] = True
                identity = [("tool_name", matched["name"]), ("call_index", str(matched["index"]))]
            elif name is not None:
                identity = [("tool_name", name)]
            if not tool_group:
                builder.add(IM_START + "user", False)
            builder.add("\n<tool_response>\n", active)
            for tag, value in identity:
                builder.add("<" + tag + ">" + html.escape(value) + "</" + tag + ">\n", active)
            builder.add(_text(message.get("content", ""), "invalid_tool_content"), active)
            builder.add("\n</tool_response>", active)
            tool_group = i + 1 < len(messages) and messages[i + 1].get("role") == "tool"
            if not tool_group:
                builder.add(IM_END, active)
                builder.add("\n", False)
            continue
        builder.add(IM_START + role + "\n", False)
        if role == "assistant":
            _assistant_body(builder, message, active, partial=partial and i == len(messages) - 1)
            calls = message.get("tool_calls") or [
                s["tool_call"] for s in message.get("segments", []) if s.get("type") == "tool_call"
            ]
            if calls:
                pending_calls = []
                seen_ids = set()
                for index, call in enumerate(calls, 1):
                    function = call.get("function", call)
                    call_id = call.get("id", function.get("id"))
                    if call_id is not None:
                        if call_id in seen_ids:
                            raise TokenizationError("duplicate_tool_call_id")
                        seen_ids.add(call_id)
                    pending_calls.append({"id": call_id, "name": function["name"], "index": index, "used": False})
        else:
            builder.add(_text(message.get("content", ""), "invalid_message_content"), active)
        if not (partial and i == len(messages) - 1):
            builder.add(IM_END, active)
            builder.add("\n", False)
    return builder.finish()


def validate_ranges(ranges: list, length: int):
    previous = 0
    for pair in ranges:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise TokenizationError("invalid_loss_range")
        start, end = pair
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= length or start < previous:
            raise TokenizationError("invalid_loss_range_bounds")
        previous = end


def labels_from_ranges(input_ids: list[int], loss_ranges: list[list[int]]) -> list[int]:
    validate_ranges(loss_ranges, len(input_ids))
    labels = [IGNORE_INDEX] * len(input_ids)
    for start, end in loss_ranges:
        labels[start:end] = input_ids[start:end]
    return labels


def render_inference_prompt(record: dict, *, enable_thinking: bool = True) -> str:
    """Use the same history/tools rendering at inference, then open assistant.

    Caller supplies canonical messages, including explicit loss flags (ignored for generation). Historical reasoning is
    retained exactly as in training. This helper is intentionally separate from the unchanged HF inference template
    bundled with the source tokenizer.
    """
    if record.get("format") != "messages" or not record.get("messages"):
        raise TokenizationError("inference_requires_messages")
    if record["messages"][-1].get("role") not in {"user", "tool"}:
        raise TokenizationError("inference_requires_user_or_tool_last")
    text, _ = render_training_text(record)
    return text + IM_START + "assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")


class Qwen35Tokenizer:
    def __init__(self, tokenizer_path: str | Path = DEFAULT_TOKENIZER):
        from tokenizers import Tokenizer

        self.path = Path(tokenizer_path)
        asset = self.path / "tokenizer.json" if self.path.is_dir() else self.path
        if hashlib.sha256(asset.read_bytes()).hexdigest() != TOKENIZER_SHA256:
            raise TokenizationError("tokenizer_hash_mismatch")
        self.tokenizer = Tokenizer.from_file(str(asset))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        for token, expected in ((IM_START, 248045), (IM_END, 248046), ("<|endoftext|>", 248044)):
            if self.tokenizer.token_to_id(token) != expected:
                raise TokenizationError("special_token_id_mismatch")

    def encode(
        self,
        record: dict,
        *,
        include_labels: bool = False,
        include_rendered_text: bool = False,
        include_text: bool = False,
    ) -> dict:
        text, char_ranges = render_training_text(record)
        # Rust NFC offsets can map a composed character only to its starter
        # (e + combining acute -> offset covering just e). Reject a supervision
        # transition inside such a composition instead of leaking its mask.
        for boundary in {b for pair in char_ranges for b in pair}:
            if 0 < boundary < len(text):
                left_char, right_char = text[boundary - 1], text[boundary]
                if unicodedata.combining(right_char) or unicodedata.normalize(
                    "NFC", left_char + right_char
                ) != unicodedata.normalize("NFC", left_char) + unicodedata.normalize("NFC", right_char):
                    raise TokenizationError("unicode_normalization_crosses_mask_boundary")
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        ids, offsets = encoding.ids, encoding.offsets
        ranges: list[list[int]] = []
        index, boundary_masked = 0, 0
        first_target_masked_count = 0
        for token_index, (start, end) in enumerate(offsets):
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
            # Per-document boundary: no prediction of first token from a previous document.
            if token_index == 0 and active:
                active = False
                first_target_masked_count = 1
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
            "first_token_masked_count": first_target_masked_count,
            "training_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "tokenizer_sha256": TOKENIZER_SHA256,
            "template_version": TEMPLATE_VERSION,
        }
        if include_labels:
            output["labels"] = labels_from_ranges(ids, ranges)
        if include_rendered_text or include_text:
            output["rendered_text"] = text
            output["supervised_char_ranges"] = char_ranges
        return output


def tokenize_record(record: dict, tokenizer: Qwen35Tokenizer | None = None, **kwargs) -> dict:
    return (tokenizer or Qwen35Tokenizer()).encode(record, **kwargs)
