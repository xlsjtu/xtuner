"""Canonical segment fields shared by admission and both rendering profiles.

``source_field`` is provenance, not model-visible text. ``loss`` overrides the
message default; each renderer still owns role and value validation.
"""

SEGMENT_FIELDS = {
    "text": frozenset({"text", "source_field"}),
    "reasoning": frozenset({"text", "source_field"}),
    "tools_schema": frozenset({"tools"}),
    "tool_call": frozenset({"tool_call"}),
    "tool_response": frozenset({"tool_response"}),
}
V1_SEGMENT_TYPES = frozenset({"text", "reasoning", "tool_call"})


def validate_segment(
    segment, error, *, kinds=None, unknown="unknown_v4_message_segment", unconsumed="unconsumed_v4_segment_fields"
):
    if not isinstance(segment, dict):
        raise error("invalid_segment")
    kind = segment.get("type")
    if not isinstance(kind, str) or kind not in (SEGMENT_FIELDS if kinds is None else kinds):
        raise error(unknown)
    if set(segment) - (SEGMENT_FIELDS[kind] | {"type", "loss"}):
        raise error(unconsumed)
    return kind
