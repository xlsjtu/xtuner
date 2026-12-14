"""Portable 100-step Qwen3.5 48-layer benchmark composition."""

import os
from pathlib import Path

from examples.v1.optim import moe_optimizer_overrides
from examples.v1.qwen35_48l.model_configs import SOURCE_COMMIT, SOURCE_VARIANTS, model_config
from examples.v1.scaling_ladder.data import DATA_HASHES, LadderDataloaderConfig, verify_data_contract
from xtuner.v1._writer import WandbConfig
from xtuner.v1.config import FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import PretrainTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.train import TrainerConfig
from xtuner.v1.train.evaluation import EvaluationConfig
from xtuner.v1.utils.internal_metrics import InternalMetricsConfig


variant = os.environ.get("VARIANT", "vanilla")
longcat = os.environ.get("LONGCAT", "0")
if longcat not in ("0", "1"):
    raise ValueError("LONGCAT must be 0 or 1")
world = int(os.environ.get("WORLD_SIZE", "32"))
global_batch = int(os.environ.get("GLOBAL_BATCH_SIZE", "128"))
physical_batch = int(os.environ.get("PHYSICAL_MICRO_BATCH", "4"))
total = int(os.environ.get("TOTAL_STEP", "100"))
warmup = int(os.environ.get("WARMUP_STEPS", "20"))
if min(world, global_batch, physical_batch) < 1 or global_batch % (world * physical_batch):
    raise ValueError("GLOBAL_BATCH_SIZE must be divisible by WORLD_SIZE * PHYSICAL_MICRO_BATCH")
if not 0 <= warmup < total:
    raise ValueError("Require 0 <= WARMUP_STEPS < TOTAL_STEP")
prepared = Path(os.environ["DATA_DIR"])
validation = verify_data_contract(prepared)
model = model_config(variant, longcat=longcat == "1")
ce_kernel = os.environ.get("CE_KERNEL", "torch")
if ce_kernel not in ("torch", "flash_attn"):
    raise ValueError("CE_KERNEL must be torch or flash_attn")
loss = CELossConfig(
    mode="chunk",
    ce_kernel=ce_kernel,
    chunk_size=int(os.environ.get("LOSS_CHUNK_SIZE", "1024")),
    loss_reduction="token",
)
model.lm_loss_cfg = loss
lr = 0.0014239


def dataset(prefix: Path, *, sequence_length: int | None) -> list[dict]:
    """Keep source L+1 records and explicit tokenizer provenance.

    Args:
        prefix (Path): Indexed dataset prefix or ordered manifest.
        sequence_length (int | None): Reblock training to8193; retain eval records.

    Returns:
        list[dict]: One native indexed-dataset declaration.
    """
    return [
        {
            "dataset": DatasetConfig(
                anno_path=prefix,
                class_name="MegatronIndexedDataset",
                name="qwen35_48l_tokens",
                sequence_length=sequence_length,
                tokenizer_provenance_path=os.environ["TOKENIZER_PROVENANCE"],
            ),
            "tokenize_fn": PretrainTokenizeFunctionConfig(),
        }
    ]


training_data = LadderDataloaderConfig(
    dataset_config_list=dataset(prepared / "data_args_path.txt", sequence_length=8193),
    pack_level="none",
    pack_max_length=8193,
    pack_to_max_length=False,
    group_by_length=False,
    collator="sft_llm_collator",
    num_workers=2,
    physical_micro_batch=physical_batch,
)
evaluation_data = DataloaderConfig(
    dataset_config_list=dataset(prepared / "eval/heldout_100m/samples_8193", sequence_length=None),
    pack_level="none",
    pack_max_length=8193,
    pack_to_max_length=False,
    group_by_length=False,
    collator="sft_llm_collator",
    num_workers=0,
    shuffle=False,
    round_up=False,
    pad_token_id=0,
)
trainer = TrainerConfig(
    model_cfg=model,
    tokenizer_path=os.environ["TOKENIZER_PATH"],
    dataloader_cfg=training_data,
    optim_cfg=MuonConfig(
        lr=lr,
        adamw_params_lr=lr,
        embed_lr=lr,
        lm_head_lr=lr,
        momentum_type="classical",
        ns_coeff_type="bf16_quintic_5",
        fp32_update_scaling=False,
        momentum=0.95,
        nesterov=True,
        betas=(0.9, 0.95),
        eps=1e-8,
        adjust_lr="rms_norm",
        extra_scale_factor=0.2,
        enable_all2all=True,
        weight_decay=0.1,
        embedding_weight_decay=0.0,
        one_d_weight_decay=0.0,
        lm_head_weight_decay=0.1,
        param_overrides=moe_optimizer_overrides(model),
        clip_grad_mode="all",
        max_grad_norm=1.0,
        adamw_foreach=True,
    ),
    lr_cfg=LRConfig(lr_type="cosine", warmup_steps=warmup, decay_steps=total, lr_min=lr * 0.1),
    loss_cfg=loss,
    fsdp_cfg=FSDPConfig(
        tp_size=1,
        ep_size=1,
        cpu_offload=False,
        reshard_after_forward=True,
        gradient_accumulation_no_sync=False,
        recompute_ratio=1.0,
        vision_recompute_ratio=1.0,
        checkpoint_preserve_rng_state=True,
        torch_compile=False,
    ),
    evaluation_cfg=EvaluationConfig(
        dataloader_cfg=evaluation_data,
        interval=total,
        expected_tokens=validation["eval_tokens"],
    ),
    sp_size=1,
    intra_layer_micro_batch=1,
    global_batch_size=global_batch,
    total_step=total,
    work_dir=Path(os.environ["WORK_DIR"]),
    seed=1234,
    checkpoint_interval=total,
    checkpoint_maxkeep=1,
    hf_interval=None,
    auto_resume=os.environ.get("AUTO_RESUME", "0") == "1",
    profile_time=False,
    internal_metrics_cfg=InternalMetricsConfig(
        collection_mode="training",
        internal_metrics_interval=100,
        groups=("A", "B"),
    ),
    wandb_cfg=WandbConfig(
        project=os.environ["WANDB_PROJECT"],
        entity=os.environ.get("WANDB_ENTITY"),
        name=os.environ.get("WANDB_NAME"),
        mode=os.environ.get("WANDB_MODE", "offline"),
    ),
)
run_contract = {
    "source_commit": SOURCE_COMMIT,
    "source_variant": SOURCE_VARIANTS[variant],
    "longcat": longcat == "1",
    "data_hashes": DATA_HASHES,
    "physical_micro_batch": physical_batch,
    "input_tokens_per_step": global_batch * 8192,
    "gradient_accumulation": global_batch // (world * physical_batch),
}
