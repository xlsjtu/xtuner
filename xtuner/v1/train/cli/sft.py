import sys
from pathlib import Path
from typing import Annotated

import torch
import torch.distributed as dist
from cyclopts import App, Parameter
from cyclopts.group import Group

from xtuner.v1.train.arguments import TrainingArguments
from xtuner.v1.train.trainer import Trainer
from xtuner.v1.utils import Config
from xtuner.v1.utils.experiment_artifacts import record_experiment
from xtuner.v1.utils.misc import monkey_patch_hf_modules_cache


app = App(
    help="XTuner's entry point for fine-tuning and training, launched using configuration files or arguments.",
)


@app.default()
def main(
    *,
    config: Annotated[Path | None, Parameter(group=Group("config-path", sort_key=0))] = None,
    arguments: Annotated[
        TrainingArguments | None, Parameter(group=Group("Training Arguments", sort_key=1), name="*")
    ] = None,
):
    # Torch 2.9's recursive dict watchers can dereference freed dictionaries in
    # Py_FinalizeEx, even after compiler.reset(). Keep normal guards and compile.
    if torch.__version__.startswith("2.9.") and sys.version_info >= (3, 12):
        setattr(torch._dynamo.config, "use_recursive_dict_tags_for_guards", False)
    monkey_patch_hf_modules_cache()

    if arguments is not None:
        if config is not None:
            raise ValueError("Cannot specify both `config` and `arguments`.")
        trainer_cfg = arguments.to_trainer_config()
    else:
        if config is None:
            raise ValueError("Must specify either `config` or `arguments`.")
        trainer_cfg = Config.fromfile(config)["trainer"]

    trainer = None
    try:
        trainer = Trainer.from_config(trainer_cfg)
        # All ranks must finish provenance capture before training starts.
        snapshot_error: list[str | None] = [None]
        if trainer.rank == 0:
            try:
                record_experiment(
                    trainer.exp_dir,
                    trainer._resolved_training_config(),
                    source_root=Path(__file__).resolve().parents[4],
                    config_path=config,
                )
            except Exception as error:
                snapshot_error[0] = type(error).__name__
        if dist.is_initialized():
            dist.broadcast_object_list(snapshot_error, src=0)
        if snapshot_error[0] is not None:
            raise RuntimeError(f"Experiment snapshot failed ({snapshot_error[0]}); training has not started")
    except BaseException:
        try:
            if trainer is not None:
                trainer._exp_tracker.close()
        finally:
            # Release Dynamo's dictionary watchers while Python objects are alive.
            # Leaving these until Py_FinalizeEx can crash compiled training on exit.
            try:
                torch.compiler.reset()
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()
        raise
    try:
        trainer.fit()
    finally:
        # Release Dynamo's dictionary watchers while Python objects are alive.
        # Leaving these until Py_FinalizeEx can crash compiled training on exit.
        try:
            torch.compiler.reset()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    app(exit_on_error=False)
