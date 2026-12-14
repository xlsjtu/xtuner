"""Two-stage vanilla d16 recipe adapted from jyhuang's e558d9ed/54214975
runs."""

import json
import os
from pathlib import Path

from examples.v1.optim import moe_optimizer_overrides
from examples.v1.scaling_ladder.data import DATA_HASHES, verify_data_contract
from examples.v1.scaling_ladder.model_configs import model_config
from xtuner.v1._writer import WandbConfig
from xtuner.v1.config import FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import PretrainTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.train import LoadCheckpointConfig, TrainerConfig
from xtuner.v1.utils.internal_metrics import InternalMetricsConfig


stage = os.environ.get("STAGE", "pretrain")
if stage not in ("pretrain", "zloss"):
    raise ValueError("STAGE must be pretrain or zloss")
world = int(os.environ.get("WORLD_SIZE", "32" if stage == "pretrain" else "64"))
batch = 512
micro_batch = 8
branch_step = int(os.environ.get("BRANCH_STEP", "28000"))
horizon = 35763
total = int(os.environ.get("TOTAL_STEP", str(branch_step if stage == "pretrain" else horizon)))
if world < 1 or batch % (world * micro_batch):
    raise ValueError("GBS512 must be divisible by WORLD_SIZE * ILMB8")
if not 0 < branch_step < horizon or not 0 < total <= horizon:
    raise ValueError("Require 0 < BRANCH_STEP < 35763 and 0 < TOTAL_STEP <= 35763")
if stage == "pretrain" and total > branch_step:
    raise ValueError("Pretrain must stop at or before BRANCH_STEP")
checkpoint = os.environ.get("RESUME_CHECKPOINT") or None
load_checkpoint = LoadCheckpointConfig(checkpoint_path=checkpoint)
if stage == "zloss":
    if checkpoint is None or total <= branch_step:
        raise ValueError("The zloss stage requires RESUME_CHECKPOINT and TOTAL_STEP > BRANCH_STEP")
    saved = json.loads((Path(checkpoint) / "train_state.json").read_text())
    if saved["cur_step"] != branch_step or saved["total_consumed_tokens"] != branch_step * batch * 8192:
        raise ValueError("The transition checkpoint must preserve BRANCH_STEP and consumed-token accounting")
    if "rng_state_version" not in saved:
        raise ValueError("Use a current-code stage-one checkpoint; historical checkpoint migration is not supported")
    # DP32 -> DP64 has no one-to-one RNG mapping. Same-topology auto-resume
    # re-enables RNG restoration in the native Trainer after this transition.
    load_checkpoint.load_rng_state = False

prepared = Path(os.environ["DATA_DIR"])
verify_data_contract(prepared)
model = model_config("d16", kda=True)
# The November 4/5 model predates the later zero-centered KDA output norm.
model.linear_attention.rms_norm_type = "default"
# This policy also controls runtime FSDP casting. The source keeps KDA A_log
# in FP32; dt_bias and o_norm follow the BF16 forward policy.
model.hf_save_cfg.fp32_keys_pattern = [
    r"model\.language_model\.layers\.\d+\.linear_attn\.norm\.weight",
    r"model\.language_model\.layers\.\d+\.linear_attn\.A_log",
]
loss = CELossConfig(
    mode="chunk",
    chunk_size=1024,
    ce_kernel="torch",
    loss_reduction="token",
    logits_z_loss_alpha=1e-5 if stage == "zloss" else 0.0,
)
model.lm_loss_cfg = loss
trainer = TrainerConfig(
    model_cfg=model,
    tokenizer_path=os.environ["TOKENIZER_PATH"],
    dataloader_cfg=DataloaderConfig(
        dataset_config_list=[
            {
                "dataset": DatasetConfig(
                    name="olmo_500b_qwen35",
                    anno_path=prepared / "data_args_path.txt",
                    class_name="MegatronIndexedDataset",
                    sequence_length=8193,
                    tokenizer_provenance_path=os.environ["TOKENIZER_PROVENANCE"],
                ),
                "tokenize_fn": PretrainTokenizeFunctionConfig(),
            }
        ],
        collator="sft_llm_collator",
        pack_level="none",
        pack_max_length=8193,
        pack_to_max_length=False,
        group_by_length=False,
        num_workers=2,
    ),
    optim_cfg=MuonConfig(
        lr=0.001,
        adamw_params_lr=0.001,
        embed_lr=0.001,
        lm_head_lr=0.001,
        momentum_type="classical",
        ns_coeff_type="bf16_quintic_5",
        fp32_update_scaling=False,
        momentum=0.95,
        nesterov=True,
        betas=(0.9, 0.95),
        eps=1e-8,
        ns_epsilon=1e-8,
        adjust_lr="rms_norm",
        extra_scale_factor=0.2,
        enable_all2all=True,
        weight_decay=0.1,
        embedding_weight_decay=0.0,
        one_d_weight_decay=0.0,
        lm_head_weight_decay=0.0,
        param_overrides={
            **moe_optimizer_overrides(model),
            r"^layers\.\d+\.shared_expert_gate\.weight$": {"algorithm": "adamw", "weight_decay": 0.1},
            r"^layers\.\d+\.self_attn\.[qkv]_conv1d\.weight$": {"algorithm": "adamw", "weight_decay": 0.1},
        },
        clip_grad_mode="all",
        max_grad_norm=1.0,
        adamw_foreach=True,
    ),
    lr_cfg=LRConfig(lr_type="cosine", initial_step=0, warmup_steps=2000, decay_steps=horizon, lr_min=0.0001),
    loss_cfg=loss,
    fsdp_cfg=FSDPConfig(
        tp_size=1,
        ep_size=1,
        cpu_offload=False,
        reshard_after_forward=True,
        gradient_accumulation_no_sync=True,
        recompute_ratio=0.0,
        vision_recompute_ratio=0.0,
        checkpoint_preserve_rng_state=True,
        torch_compile=False,
    ),
    sp_size=1,
    global_batch_size=batch,
    intra_layer_micro_batch=micro_batch,
    total_step=total,
    work_dir=Path(os.environ["WORK_DIR"]),
    seed=1234,
    checkpoint_interval=7000,
    checkpoint_maxkeep=5,
    hf_interval=None,
    auto_resume=os.environ.get("AUTO_RESUME", "1") == "1",
    load_checkpoint_cfg=load_checkpoint,
    profile_time=False,
    exp_tracker="jsonl",
    internal_metrics_cfg=InternalMetricsConfig(
        collection_mode="training", internal_metrics_interval=100, groups=("A", "B")
    ),
    wandb_cfg=WandbConfig(
        project=os.environ["WANDB_PROJECT"],
        entity=os.environ.get("WANDB_ENTITY"),
        name=os.environ.get("WANDB_NAME"),
        mode=os.environ.get("WANDB_MODE", "offline"),
    ),
)
run_contract = {
    "source_commit": "e558d9edb43bdce50af7589d59509b0734d83d19"
    if stage == "pretrain"
    else "54214975377fa6b8de4c6417d86391eca95d7b0d",
    "stage": stage,
    "reference_world_size": 32 if stage == "pretrain" else 64,
    "branch_step": branch_step,
    "schedule_horizon": horizon,
    "input_tokens_per_step": batch * 8192,
    "stage_target_tokens": (total if stage == "pretrain" else total - branch_step) * batch * 8192,
    "total_target_tokens": horizon * batch * 8192,
    "contexts_per_rank": batch // world,
    "layer_groups_per_rank": batch // (world * micro_batch),
    "data_hashes": DATA_HASHES,
}
