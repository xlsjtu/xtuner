"""Training RNG sidecars, independent of model and optimizer checkpoint
formats."""

import json
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .device import get_device, get_torch_device_module


def capture_rng_state() -> dict[str, Any]:
    """Capture process RNGs and this rank's current accelerator RNG."""
    numpy_state = np.random.get_state()
    device = get_device()
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch_cpu": torch.get_rng_state().clone(),
        "device_type": device,
        "torch_device": None if device == "cpu" else get_torch_device_module().get_rng_state().cpu().clone(),
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore saved streams after initialization, before the next data/forward
    step."""
    if state["device_type"] != get_device():
        raise ValueError(f"RNG device mismatch: saved {state['device_type']}, current {get_device()}")
    numpy_state = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state(
        (
            numpy_state["algorithm"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch_cpu"].cpu())
    if get_device() != "cpu":
        get_torch_device_module().set_rng_state(state["torch_device"].cpu())


def save_rank_rng_state(directory: Path, rank: int) -> None:
    """Write one rank atomically; the trainer publishes metadata after its
    barrier."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rank_{rank}.pt"
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"rank": rank, "state": capture_rng_state()}, temporary)
    temporary.replace(path)


def publish_rng_metadata(directory: Path, topology: dict[str, Any], step: int) -> None:
    """Mark RNG sidecars complete only after all ranks and DCP have
    finished."""
    for rank in range(topology["world_size"]):
        if not (directory / f"rank_{rank}.pt").is_file():
            raise FileNotFoundError(f"Missing RNG state for rank {rank} in {directory}")
    metadata = {"version": 1, "topology": topology, "step": step}
    temporary = directory / "metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(directory / "metadata.json")


def load_rank_rng_state(
    directory: Path, rank: int, topology: dict[str, Any], step: int, *, required: bool = False
) -> dict[str, Any] | None:
    """Accept legacy checkpoints without RNG; reject incomplete new
    sidecars."""
    if not directory.exists():
        if required:
            raise FileNotFoundError(f"Incomplete RNG checkpoint: missing {directory}")
        if rank == 0:
            warnings.warn(
                "Checkpoint has no RNG state (legacy checkpoint). Data/optimizer state can resume, "
                "but the original random streams cannot be reproduced.",
                RuntimeWarning,
                stacklevel=2,
            )
        return None
    metadata_path = directory / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Incomplete RNG checkpoint: missing {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("version") != 1:
        raise ValueError(f"Unsupported RNG checkpoint version: {metadata.get('version')}")
    if metadata["topology"] != topology:
        raise ValueError(f"RNG checkpoint topology mismatch: saved {metadata['topology']}, current {topology}")
    if metadata["step"] != step:
        raise ValueError(f"RNG checkpoint step {metadata['step']} does not match trainer step {step}")
    for saved_rank in range(topology["world_size"]):
        if not (directory / f"rank_{saved_rank}.pt").is_file():
            raise FileNotFoundError(f"Incomplete RNG checkpoint: missing rank {saved_rank} in {directory}")
    payload = torch.load(directory / f"rank_{rank}.pt", map_location="cpu", weights_only=True)
    if payload["rank"] != rank:
        raise ValueError(f"RNG state rank mismatch: expected {rank}, got {payload['rank']}")
    return payload["state"]
