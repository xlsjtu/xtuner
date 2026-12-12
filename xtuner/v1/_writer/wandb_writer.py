"""Optional W&B mirroring for the trainer's existing local scalar writers."""

import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.utils.experiment_artifacts import sanitize_metadata


if TYPE_CHECKING:
    from . import Writer


class WandbConfig(BaseModel):
    """Configure optional W&B tracking without changing local scalar output.

    Sync completed offline segments chronologically with ``wandb sync --append
    <offline-run-directory>`` so resumed segments append to the same run. Credentials
    belong in the submit/sync environment, never in a training configuration. An
    omitted ID is generated once per experiment and reused by automatic resume.
    """

    model_config = ConfigDict(extra="forbid")
    project: str = Field(min_length=1)
    entity: str | None = None
    name: str | None = None
    id: str | None = Field(default=None, min_length=1)
    mode: Literal["offline", "online", "disabled"] = "offline"
    group: str | None = None
    job_type: str | None = None


class WandbWriter:
    """Mirror scalar rows to W&B while retaining the selected local writer.

    Construct this writer only on rank zero. Other ranks keep their normal
    local writers. ``train/step`` is the chart axis so offline resume segments
    retain the training update count even when W&B's internal step restarts.

    Args:
        writer (Writer): Existing JSONL, TensorBoard, or combined local writer.
        wandb_cfg (WandbConfig): Optional service configuration.
        exp_dir (Path): Experiment directory containing persistent run identity.
        log_dir (Path): Directory for W&B's local run files.
        config (dict): Complete resolved training configuration.
    """

    def __init__(
        self,
        writer: "Writer",
        *,
        wandb_cfg: WandbConfig,
        exp_dir: Path,
        log_dir: Path,
        config: dict[str, Any],
    ) -> None:
        self._writer = writer
        self._run: Any = None
        self._closed = False
        if wandb_cfg.mode == "disabled":
            return
        try:
            try:
                wandb = importlib.import_module("wandb")
            except ModuleNotFoundError as exc:
                if exc.name != "wandb":
                    raise
                raise RuntimeError(
                    "wandb_cfg requires the optional wandb package in the training environment. "
                    "Install it before submission or set wandb_cfg=None."
                ) from exc
            identity = self._resolve_identity(wandb_cfg, exp_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            kwargs: dict[str, Any] = {
                **identity,
                "name": wandb_cfg.name or exp_dir.name,
                "mode": wandb_cfg.mode,
                "group": wandb_cfg.group,
                "job_type": wandb_cfg.job_type,
                "dir": str(log_dir),
                "config": sanitize_metadata(config),
                "allow_val_change": True,
            }
            if wandb_cfg.mode == "online":
                kwargs["resume"] = "allow"
            self._run = wandb.init(**kwargs)
            if self._run is None:
                raise RuntimeError("W&B initialization did not return a run")
            self._run.define_metric("train/step")
            self._run.define_metric("*", step_metric="train/step")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _resolve_identity(wandb_cfg: WandbConfig, exp_dir: Path) -> dict[str, str | None]:
        identity_path = exp_dir / "wandb_run.json"
        requested = {"id": wandb_cfg.id, "project": wandb_cfg.project, "entity": wandb_cfg.entity}
        if identity_path.exists():
            identity = json.loads(identity_path.read_text())
            if not isinstance(identity, dict) or not isinstance(identity.get("id"), str):
                raise ValueError(f"Invalid W&B run identity in {identity_path}")
            for key, value in requested.items():
                if value is not None and value != identity.get(key):
                    raise ValueError(
                        f"W&B {key} differs from the saved experiment identity in {identity_path}; "
                        "use a new experiment directory for a separate run"
                    )
            return {key: identity.get(key) for key in requested}
        identity = {**requested, "id": wandb_cfg.id or uuid4().hex[:8]}
        exp_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = identity_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(identity, indent=2) + "\n")
        temporary_path.replace(identity_path)
        return identity

    def add_scalar(self, *, tag: str, scalar_value: float, global_step: int) -> None:
        """Record one scalar in both local and W&B output."""
        self.add_scalars(tag_scalar_dict={tag: scalar_value}, global_step=global_step)

    def add_scalars(self, *, tag_scalar_dict: dict[str, float], global_step: int) -> None:
        """Record metrics using the completed training update as their axis."""
        self._writer.add_scalars(tag_scalar_dict=tag_scalar_dict, global_step=global_step)
        if self._run is not None:
            self._run.log({**tag_scalar_dict, "train/step": global_step})

    def close(self) -> None:
        """Flush local output and finish the W&B run exactly once."""
        if self._closed:
            return
        self._closed = True
        try:
            self._writer.close()
        finally:
            if self._run is not None:
                self._run.finish(exit_code=1 if sys.exc_info()[0] is not None else 0)
