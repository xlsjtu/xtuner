"""Partition already shifted native labels without losing boundary targets."""

import hashlib
import sys
from array import array
from copy import deepcopy

from .label_contract import validate_shifted


CURSOR_KEY = "lumia_window"
POLICY = "full_bpe_shift_once_then_token_windows_v1"


def validate_limit(limit):
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid_window_length")


def encoding_digest(ids, labels):
    validate_shifted(ids, labels)
    state = hashlib.sha256()
    for values in (ids, labels):
        values = array("q", values)
        if sys.byteorder != "little":
            values.byteswap()
        state.update(values.tobytes())
    return state.hexdigest()


def validate_retention(retention):
    if retention not in ("all", "supervised"):
        raise ValueError("unknown_window_retention")


def window_metrics(encoded, limit, retention="all"):
    validate_limit(limit)
    validate_retention(retention)
    ids, labels = encoded["input_ids"], encoded["labels"]
    kept = inputs = loss = count = 0
    for start in range(0, len(ids), limit):
        part = labels[start : start + limit]
        targets = sum(v != -100 for v in part)
        count += 1
        if retention == "all" or targets:
            kept += 1
            inputs += len(part)
            loss += targets
    return dict(
        window_retention=retention,
        window_count=count,
        retained_window_count=kept,
        dropped_window_count=count - kept,
        retained_input_token_count=inputs,
        dropped_input_token_count=len(ids) - inputs,
        retained_loss_token_count=loss,
    )


def windows(encoded, limit, *, resume=None, retention="all"):
    """Slice a full record with already SHIFTED labels; never shift again.

    The nonfinal window's last label predicts the next window's first token. There is no extra EOS, overlap, per-window
    shift or target duplication. Attention context restarts at each window; this is not full-history attention.
    """
    validate_limit(limit)
    validate_retention(retention)
    ids, labels = encoded["input_ids"], encoded["labels"]
    identity = encoding_digest(ids, labels)
    count = (len(ids) + limit - 1) // limit
    common = dict(
        policy=POLICY, context_length=limit, record_tokens=len(ids), encoding_sha256=identity, window_count=count
    )
    # Preserve existing all-window checkpoint cursors byte for byte.
    if retention != "all":
        common["window_retention"] = retention
    first = 0
    if resume is not None:
        if not isinstance(resume, dict) or set(resume) != set(common) | {"window_index"}:
            raise ValueError("invalid_window_resume_state")
        if any(type(resume[k]) is not type(v) or resume[k] != v for k, v in common.items()):
            raise ValueError("window_resume_input_or_policy_changed")
        first = resume["window_index"]
        if type(first) is not int or not 0 <= first < count:
            raise ValueError("invalid_window_resume_index")
    for index in range(first, count):
        start, end = index * limit, min((index + 1) * limit, len(ids))
        if retention == "supervised" and not any(v != -100 for v in labels[start:end]):
            if resume is not None and index == first:
                raise ValueError("window_resume_points_to_dropped_window")
            continue
        yield ({"input_ids": ids[start:end], "labels": labels[start:end]}, dict(common, window_index=index))


def stream_windows(dataset, convert, limit, *, resume=None, keep_extra_info=False, retention="all"):
    """Keep native current-record anchors and add the current window index."""
    pending = resume
    for item in dataset:
        anchor = {k: v for k, v in item.items() if k != "data"}
        if CURSOR_KEY in anchor:
            raise ValueError("window_state_name_collision")
        encoded = convert(item["data"])
        for data, cursor in windows(encoded, limit, resume=pending, retention=retention):
            output = {"data": data, "tokenization_states": {**deepcopy(anchor), CURSOR_KEY: cursor}}
            if keep_extra_info:
                output["extra_info"] = item["data"]
            yield output
        pending = None
    if pending is not None:
        raise ValueError("window_resume_record_missing")
