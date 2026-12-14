"""Attach to a model TrainerConfig; model/optimizer policy belongs to its
recipe."""

import os

from xtuner.v1.datasets.interntrain import HNativeDataloaderConfig


dataloader = HNativeDataloaderConfig(
    source_root=os.environ["H_IT_NATIVE"],
    config_path=os.environ["H_IT_PLAN"],
    context_length=int(os.environ.get("H_IT_CONTEXT", "8192")),
    sequence_parallel_size=int(os.environ.get("H_IT_SP_SIZE", "1")),
    workers=0,
)
# Set trainer.dataloader_cfg = dataloader. Match trainer.sp_size to H_IT_SP_SIZE.
# Build a plan for any positive number of sources with tools/interntrain/prepare_plan.py.
