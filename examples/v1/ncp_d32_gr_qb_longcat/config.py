"""D32 NCP-GR/VQ/QB + LongCat with the measured 256-GPU training settings."""

import os
import runpy
from pathlib import Path


if int(os.environ["WORLD_SIZE"]) != 256:
    raise ValueError("This recipe requires WORLD_SIZE=256; use ncp_d32_gr for other world sizes")

base_config = runpy.run_path(str(Path(__file__).resolve().parents[1] / "ncp_d32_gr/longcat_config.py"))
trainer = base_config["trainer"]
if trainer.intra_layer_micro_batch != 2:
    raise ValueError("This recipe requires INTRA_LAYER_MICRO_BATCH=2")
if trainer.fsdp_cfg.hsdp_sharding_size != 32 or not trainer.model_cfg.concept_pack_lm_head:
    raise ValueError("This recipe requires NCP_GR_HSDP_SIZE=32 and NCP_GR_PACK_LM_HEAD=1")

# Preserve the table budget actually used by the formal run, rather than the
# newer base recipe's full-backbone budget. These shapes determine DCP resume.
TABLE_PARAMETER_BUDGET = 15_056_021_248
ngram = trainer.model_cfg.longcat_ngram
trainer.model_cfg.longcat_ngram = type(ngram)(
    **{**ngram.model_dump(), "table_parameter_budget": TABLE_PARAMETER_BUDGET}
)
trainer.model_cfg.embed_reshard_after_forward = True
trainer.model_cfg.concept_pack_lm_head = True
trainer.loss_cfg.chunk_size = 8192
trainer.loss_cfg.chunk_inplace_backward = True
trainer.model_cfg.lm_loss_cfg = trainer.loss_cfg
trainer.fsdp_cfg.hsdp_sharding_size = 32
trainer.fsdp_cfg.reshard_after_forward = False
trainer.fsdp_cfg.gradient_accumulation_no_sync = True
trainer.fsdp_cfg.recompute_ratio = 0.0
trainer.checkpoint_maxkeep = 2
trainer.async_checkpoint = False
if trainer.checkpoint_interval is None or trainer.checkpoint_interval < 1:
    raise ValueError("CHECKPOINT_INTERVAL must be positive")

ngram = trainer.model_cfg.longcat_ngram
rows, width = ngram.table_shape(trainer.model_cfg.vocab_size, trainer.model_cfg.hidden_size)
table_parameters = sum(rows) * width
assert table_parameters == 15_056_019_264
projection_parameters = len(rows) * width * trainer.model_cfg.hidden_size
run_contract = {
    **base_config["run_contract"],
    "recipe": "ncp_d32_gr_qb_longcat",
    "table_parameter_budget": TABLE_PARAMETER_BUDGET,
    "table_parameters": table_parameters,
    "projection_parameters": projection_parameters,
    "total_parameters": base_config["BASE_PARAMETERS"] + table_parameters + projection_parameters,
    "world_size": 256,
    "hsdp_sharding_size": 32,
    "loss_chunk_size": 8192,
    "embed_reshard_after_forward": True,
    "checkpoint_interval": trainer.checkpoint_interval,
    "checkpoint_maxkeep": 2,
}
