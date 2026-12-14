import os
import runpy
from dataclasses import replace
from pathlib import Path


os.environ.setdefault("DATALOADER_CONFIG", str(Path(__file__).with_name("online_config.py")))
os.environ.setdefault("INTRA_LAYER_MICRO_BATCH", "8")

official = runpy.run_path(str(Path(__file__).with_name("config.py")))
official_trainer = official["trainer"]
run_contract = official["run_contract"]


def enabled(name, default="0"):
    value = os.environ.get(name, default)
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


trainer = official_trainer.model_copy(deep=True)
model = trainer.model_cfg
trainer.optimizer_metrics_cfg = trainer.optimizer_metrics_cfg if enabled("OPTIMIZER_METRICS") else None
trainer.internal_metrics_cfg = trainer.internal_metrics_cfg if enabled("INTERNAL_METRICS") else None
trainer.fsdp_cfg.recompute_ratio = float(os.environ.get("RECOMPUTE_RATIO", str(44 / 48)))
trainer.fsdp_cfg.reshard_after_forward = enabled("RESHARD_AFTER_FORWARD", "1")
trainer.fsdp_cfg.gradient_accumulation_no_sync = enabled("FSDP_GRAD_ACCUMULATION_NO_SYNC")
trainer.loss_cfg.chunk_size = int(os.environ.get("LOSS_CHUNK_SIZE", "4096"))
model.lm_loss_cfg = trainer.loss_cfg
model.gr_config = replace(
    model.gr_config,
    compile_mode=os.environ.get("GR_COMPILE_MODE", "max-autotune-no-cudagraphs"),
    fused_read=enabled("GR_FUSED_READ", "1"),
)
model.linear_attention.save_on_checkpoint_replay = enabled("KDA_SAVE_ON_CHECKPOINT_REPLAY")
model.log_per_layer_maxvio = enabled("LOG_PER_LAYER_MAXVIO")
run_contract.update(
    data_pipeline="online_obfd_reader_local_s2_tensor_scatter",
    global_tokens=trainer.global_batch_size * official["sequence_length"],
    tokens_per_gpu=trainer.global_batch_size * official["sequence_length"] // int(os.environ["WORLD_SIZE"]),
    native_intra_layer_micro_batch=trainer.intra_layer_micro_batch,
    grad_accumulation_steps=trainer.global_batch_size
    // (int(os.environ["WORLD_SIZE"]) * trainer.intra_layer_micro_batch),
    recomputed_layers=int(model.num_hidden_layers * trainer.fsdp_cfg.recompute_ratio),
    optimizer_metrics=trainer.optimizer_metrics_cfg is not None,
    internal_metrics=trainer.internal_metrics_cfg is not None,
    gr_compile_mode=model.gr_config.compile_mode,
)
