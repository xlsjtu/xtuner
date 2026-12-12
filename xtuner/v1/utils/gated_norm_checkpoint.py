"""Checkpoint format checks for gated RMSNorm direct gain and stored gamma."""

import json
from pathlib import Path
from typing import Literal

import torch.distributed as dist
from torch import nn

from xtuner.v1.ops.gated_deltanet.fused_rms_norm_gated import FusedRMSNormGated
from xtuner.v1.utils.logger import log_rank0
from xtuner.v1.utils.misc import clean_param_name


GATED_NORM_METADATA_FILE = "gated_rms_norm.json"
_FORMAT = "xtuner-gated-rms-norm-v1"
NormType = Literal["default", "zero_centered"]


def gated_norm_formats(model: nn.Module, *, hf: bool = False) -> dict[str, NormType]:
    """Describe stored gated-norm weights without inspecting their values.

    Args:
        model (nn.Module): Model or one child of a composed model.
        hf (bool): Use checkpoint HF keys instead of native parameter names.

    Returns:
        dict[str, NormType]: Direct-gain or stored-gamma format for each weight.
    """
    formats: dict[str, NormType] = {}
    hf_keys: dict[str, list[str]] = {}
    if hf:
        # Composed models own mappings in their children; both parent async saves
        # and child synchronous saves must describe the same HF keys.
        for prefix, owner in model.named_modules():
            for name, spec in getattr(owner, "load_spec_mapping", {}).items():
                key = clean_param_name(f"{prefix}.{name}" if prefix else name)
                hf_keys[key] = spec.global_hf_keys
    for name, module in model.named_modules():
        if not isinstance(module, FusedRMSNormGated) or module.weight is None:
            continue
        key = clean_param_name(f"{name}.weight" if name else "weight")
        keys = hf_keys[key] if hf else [key]
        for checkpoint_key in keys:
            formats[checkpoint_key] = "zero_centered" if module.zero_centered else "default"
    return formats


def write_gated_norm_metadata(model: nn.Module, directory: str | Path, *, hf: bool = False) -> None:
    """Write a versioned format sidecar on the checkpoint writer rank.

    Args:
        model (nn.Module): Model being saved.
        directory (str | Path): Checkpoint directory, including async staging directories.
        hf (bool): Use HF keys and preserve entries written by sibling models.
    """
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    formats = gated_norm_formats(model, hf=hf)
    if not formats:
        return
    path = Path(directory) / GATED_NORM_METADATA_FILE
    if hf and path.exists():
        saved = _read_metadata(path)
        formats = {**saved, **formats}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": _FORMAT, "weights": formats}, indent=2) + "\n")


def check_gated_norm_metadata(model: nn.Module, directory: str | Path, *, hf: bool = False) -> None:
    """Reject known format changes and warn about ambiguous legacy gamma loads.

    This never converts weights or guesses their meaning from keys or values.

    Args:
        model (nn.Module): Destination model.
        directory (str | Path): Source checkpoint directory.
        hf (bool): Validate the current child's HF keys, allowing sibling keys.
    """
    expected = gated_norm_formats(model, hf=hf)
    if not expected:
        return
    path = Path(directory) / GATED_NORM_METADATA_FILE
    if not path.exists():
        if "zero_centered" in expected.values():
            log_rank0.warning(
                f"Checkpoint {directory} has no gated RMSNorm format metadata. Zero-centered gated norms "
                "interpret weight as gamma (gain = 1 + gamma); legacy direct-gain weights would add an incorrect 1. "
                "Verify the source format before continuing. For a confirmed direct-gain source, explicitly convert "
                "only the selected gated-norm weights with gated_rms_norm_gain_to_gamma() and save a new checkpoint "
                "with matching metadata. Do not convert official gamma weights or claim an exact optimizer resume."
            )
        return
    saved = _read_metadata(path)
    mismatched = [name for name, norm_type in expected.items() if saved.get(name) != norm_type]
    if not hf:
        mismatched.extend(saved.keys() - expected.keys())
    if mismatched:
        raise ValueError(
            "Gated RMSNorm checkpoint format differs from the configured model for "
            f"{sorted(mismatched)}. Restore the matching norm types; explicit weight conversion is required "
            "to change direct gain to stored gamma, and is not an exact optimizer resume."
        )


def _read_metadata(path: Path) -> dict[str, NormType]:
    metadata = json.loads(path.read_text())
    if not isinstance(metadata, dict) or metadata.get("format") != _FORMAT:
        raise ValueError(f"Unsupported gated RMSNorm checkpoint metadata: {path}")
    weights = metadata.get("weights")
    if not isinstance(weights, dict) or any(
        not isinstance(key, str) or value not in ("default", "zero_centered") for key, value in weights.items()
    ):
        raise ValueError(f"Invalid gated RMSNorm checkpoint metadata: {path}")
    return weights
