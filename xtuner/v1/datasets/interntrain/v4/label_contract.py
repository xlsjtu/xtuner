"""Full-record causal label contracts, independent of tokenizer vocabulary.

Encoders emit unshifted labels: a supervised label equals its own input token.
Only the messages adapter shifts, once, before slicing windows. Nonfinal window
ends may predict the next window's first token; never validate a slice as a full record.
"""


def validate_unshifted(ids, labels, error=ValueError):
    if len(ids) != len(labels) or not ids or labels[0] != -100:
        raise error("invalid_frozen_v4_label_contract")
    if any(label != -100 and label != token for label, token in zip(labels, ids)):
        raise error("invalid_frozen_v4_label_alignment")


def shift_labels_once(encoded, error=ValueError):
    if encoded.get("labels_shifted") is not False:
        raise error("expected_explicit_unshifted_labels")
    validate_unshifted(encoded["input_ids"], encoded["labels"], error)
    return encoded["labels"][1:] + [-100]


def validate_shifted(ids, labels):
    if len(ids) != len(labels) or not ids or labels[-1] != -100:
        raise ValueError("invalid_shifted_encoding")
    if any(label != -100 and label != ids[i + 1] for i, label in enumerate(labels[:-1])):
        raise ValueError("labels_must_already_be_shifted_once")
