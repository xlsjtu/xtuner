"""Portable d32 target recipe from jyhuang's run 2ea38616857f5955
(9892ab2e)."""

import json
import os
from pathlib import Path

from examples.v1.scaling_ladder.model_configs import model_config
from examples.v1.vanilla_d32.data import DATA_IDENTITY, prepared_dataloader
from xtuner.v1._writer import WandbConfig
from xtuner.v1.config import FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.train import TrainerConfig
from xtuner.v1.train.evaluation import EvaluationConfig
from xtuner.v1.utils.internal_metrics import InternalMetricsConfig


prepared = Path(os.environ["DATA_DIR"])
ready = json.loads((prepared / "ready.json").read_text())
if ready.get("identity") != DATA_IDENTITY or ready.get("total_steps") != 16465:
    raise ValueError("DATA_DIR does not identify the audited full A276 preparation")
world = int(os.environ.get("WORLD_SIZE", "256"))
micro_batch = int(os.environ.get("INTRA_LAYER_MICRO_BATCH", "1"))
global_batch = 2048
if world < 1 or micro_batch < 1 or global_batch % (world * micro_batch):
    raise ValueError("2048 must be divisible by WORLD_SIZE * INTRA_LAYER_MICRO_BATCH")
# Formal defaults are fixed by the source run; shorter test horizons are explicit.
total = int(os.environ.get("TOTAL_STEP", "16465"))
warmup = int(os.environ.get("WARMUP_STEPS", "1600"))
if not 0 <= warmup < total:
    raise ValueError("Require 0 <= WARMUP_STEPS < TOTAL_STEP")
lr = 5e-4
loss = CELossConfig(
    mode="chunk", chunk_size=8192, ce_kernel="flash_attn", loss_reduction="token", logits_z_loss_alpha=1e-5
)
model = model_config("d32", kda=True)
model.lm_loss_cfg = loss
provenance = Path(os.environ["TOKENIZER_PROVENANCE"])
evaluation_data = prepared_dataloader(prepared / "validation_450M/prefixes.txt", provenance)
evaluation_data.shuffle = False
evaluation_data.round_up = False
evaluation_data.pad_token_id = 248044

trainer = TrainerConfig(
    model_cfg=model,
    tokenizer_path=os.environ["TOKENIZER_PATH"],
    dataloader_cfg=prepared_dataloader(prepared / "train_full/prefixes.txt", provenance),
    optim_cfg=MuonConfig(
        lr=lr,
        adamw_params_lr=lr,
        embed_lr=lr,
        lm_head_lr=lr,
        momentum_type="ema",
        ns_coeff_type="fp16_polar_express_5",
        fp32_update_scaling=True,
        momentum=0.95,
        nesterov=True,
        ns_epsilon=1e-7,
        betas=(0.9, 0.95),
        eps=1e-8,
        adjust_lr="rms_norm",
        extra_scale_factor=0.2,
        enable_all2all=True,
        clip_grad_mode="all",
        max_grad_norm=1.0,
        adamw_foreach=True,
        weight_decay=0.1,
        one_d_weight_decay=0.0,
        embedding_weight_decay=0.0,
        lm_head_weight_decay=0.0,
        param_overrides={
            r"(?:^|\.)(?:norm|input_layernorm|post_attention_layernorm|q_norm|k_norm|o_norm)\.weight$": {
                "algorithm": "adamw",
                "weight_decay": 0.1,
            },
            r"^layers\.\d+\.(?:gate|shared_expert_gate)\.weight$": {
                "algorithm": "adamw",
                "weight_decay": 0.1,
            },
            r"^layers\.\d+\.self_attn\.[qkv]_conv1d\.weight$": {
                "algorithm": "adamw",
                "weight_decay": 0.1,
            },
        },
    ),
    lr_cfg=LRConfig(lr_type="cosine", warmup_steps=warmup, decay_steps=total, lr_min=1e-4),
    loss_cfg=loss,
    fsdp_cfg=FSDPConfig(
        tp_size=1,
        ep_size=1,
        cpu_offload=False,
        reshard_after_forward=False,
        gradient_accumulation_no_sync=True,
        recompute_ratio=0.0,
        vision_recompute_ratio=0.0,
        checkpoint_preserve_rng_state=True,
        torch_compile=False,
    ),
    evaluation_cfg=EvaluationConfig(
        dataloader_cfg=evaluation_data,
        interval=1000,
        expected_tokens=ready["splits"]["validation_450M"]["tokens"],
    ),
    sp_size=1,
    intra_layer_micro_batch=micro_batch,
    global_batch_size=global_batch,
    total_step=total,
    work_dir=Path(os.environ["WORK_DIR"]),
    seed=1234,
    checkpoint_interval=1000,
    checkpoint_maxkeep=5,
    hf_interval=None,
    auto_resume=os.environ.get("AUTO_RESUME", "0") == "1",
    profile_time=False,
    exp_tracker="jsonl",
    wandb_cfg=WandbConfig(
        project=os.environ["WANDB_PROJECT"],
        entity=os.environ.get("WANDB_ENTITY"),
        name=os.environ.get("WANDB_NAME"),
        mode=os.environ.get("WANDB_MODE", "offline"),
    ),
    internal_metrics_cfg=InternalMetricsConfig(collection_mode="training", internal_metrics_interval=100),
)
run_contract = {
    "source_commit": "9892ab2e62f7a40a150b32433435dbe601d04eeb",
    "source_wandb_run": "2ea38616857f5955",
    "data_identity": DATA_IDENTITY,
    "input_tokens_per_step": global_batch * 8192,
    "max_targets_per_step": global_batch * 8192,
    "contexts_per_rank": global_batch // world,
    "layer_groups_per_rank": global_batch // (world * micro_batch),
}
