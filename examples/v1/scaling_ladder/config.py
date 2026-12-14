"""Portable vanilla WSD/cosine or grouped-KDA NCP cosine ladder run."""

import os
from pathlib import Path

from examples.v1.optim import moe_optimizer_overrides
from examples.v1.scaling_ladder.data import DATA_HASHES, LadderDataloaderConfig, verify_data_contract
from examples.v1.scaling_ladder.longcat_schedule import SOURCE_COMMIT as LONGCAT_SOURCE_COMMIT
from examples.v1.scaling_ladder.longcat_schedule import longcat_ladder_plan
from examples.v1.scaling_ladder.model_configs import NCP_SHAPES, model_config, ncp_model_config
from examples.v1.scaling_ladder.schedule import ladder_plan
from xtuner.v1._writer import WandbConfig
from xtuner.v1.config import FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import PretrainTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig
from xtuner.v1.train import TrainerConfig
from xtuner.v1.train.evaluation import EvaluationConfig
from xtuner.v1.utils.internal_metrics import InternalMetricsConfig


world = int(os.environ.get("WORLD_SIZE", "8"))
longcat = os.environ.get("LONGCAT", "0")
if longcat not in ("0", "1"):
    raise ValueError("LONGCAT must be 0 or 1")
longcat = longcat == "1"
model_id = os.environ.get("MODEL", "d8")
compute = int(float(os.environ.get("COMPUTE_BUDGET", "1e19")))
schedule = os.environ.get("SCHEDULE", "cosine")
options = dict(
    batch=int(os.environ["GLOBAL_BATCH_SIZE"]) if "GLOBAL_BATCH_SIZE" in os.environ else None,
    lr=float(os.environ["LR"]) if "LR" in os.environ else None,
    micro_batch=int(os.environ["INTRA_LAYER_MICRO_BATCH"]) if "INTRA_LAYER_MICRO_BATCH" in os.environ else None,
)
if longcat and schedule != "cosine":
    raise ValueError("The frozen LongCat ladder uses SCHEDULE=cosine")
run_contract = (
    longcat_ladder_plan(model_id, compute, world, **options)
    if longcat
    else ladder_plan(model_id, compute, schedule, world, **options)
)
prepared = Path(os.environ["DATA_DIR"])
validation = verify_data_contract(prepared)
cosine = run_contract["schedule"] == "cosine"
is_ncp = run_contract["model"] in NCP_SHAPES
lr = run_contract["lr"]
model = ncp_model_config(run_contract["model"]) if is_ncp else model_config(run_contract["model"])
if longcat:
    model.longcat_ngram = LongCatNgramConfig(table_parameter_budget=run_contract["table_parameter_budget"])
loss = CELossConfig(mode="chunk", chunk_size=1024, loss_reduction="token", logits_z_loss_alpha=1e-5 if is_ncp else 0.0)
model.lm_loss_cfg = loss


def dataset(prefix: Path, *, sequence_length: int | None) -> list[dict]:
    return [
        {
            "dataset": DatasetConfig(
                anno_path=prefix,
                class_name="MegatronIndexedDataset",
                name="ladder_tokens",
                sequence_length=sequence_length,
                tokenizer_provenance_path=os.environ["TOKENIZER_PROVENANCE"],
            ),
            "tokenize_fn": PretrainTokenizeFunctionConfig(),
        }
    ]


# Vanilla combines physical minibatches into one router balancing context.
# NCP retains one independent context per sequence, grouped by native ILMB.
loader_type = DataloaderConfig if is_ncp else LadderDataloaderConfig
loader_options = {} if is_ncp else {"physical_micro_batch": run_contract["intra_layer_micro_batch"]}
training_data = loader_type(
    dataset_config_list=dataset(prepared / "data_args_path.txt", sequence_length=8193),
    pack_level="none",
    pack_max_length=8193,
    pack_to_max_length=False,
    group_by_length=False,
    collator="sft_llm_collator",
    num_workers=2,
    **loader_options,
)
# Eval samples are already independent L+1 records: never reblock their concatenation.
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
overrides = {
    **moe_optimizer_overrides(model, router_weight_decay=0.0 if cosine else None),
    **({r"^layers\.\d+\.shared_expert_gate\.(?:weight|bias)$": {"weight_decay": 0.0}} if cosine else {}),
}
if is_ncp:
    overrides.update(
        {
            r"^concept_quantizer\.codebook\.\d+$": {"algorithm": "adamw", "weight_decay": 0.1},
            r"^layers\.\d+\.self_attn\.[qkv]_conv1d\.weight$": {"algorithm": "adamw", "weight_decay": 0.1},
        }
    )
checkpoint_interval = (
    -1 if is_ncp else int(os.environ.get("CHECKPOINT_INTERVAL", str((run_contract["total_step"] + 9) // 10)))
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
        momentum_type="ema",
        ns_coeff_type="fp16_polar_express_5",
        fp32_update_scaling=True,
        momentum=0.95,
        nesterov=True,
        ns_epsilon=1e-7,
        adjust_lr="rms_norm",
        extra_scale_factor=0.2,
        weight_decay=0.1,
        embedding_weight_decay=0.0,
        one_d_weight_decay=0.0,
        lm_head_weight_decay=0.0 if cosine else 0.1,
        param_overrides=overrides,
        clip_grad_mode="all",
        max_grad_norm=1.0,
    ),
    lr_cfg=LRConfig(
        lr_type="cosine" if cosine else "wsd_minus_sqrt",
        initial_step=1,
        warmup_steps=run_contract["warmup_steps"],
        decay_steps=run_contract["total_step"],
        wsd_decay_steps=None if cosine else run_contract["decay_steps"],
        lr_min=lr * 0.1,
        wsd_min_lr_ratio=0.1,
    ),
    loss_cfg=loss,
    fsdp_cfg=FSDPConfig(
        tp_size=1,
        ep_size=1,
        cpu_offload=False,
        reshard_after_forward=True,
        gradient_accumulation_no_sync=not is_ncp,
        recompute_ratio=0.0,
        vision_recompute_ratio=0.0,
        checkpoint_preserve_rng_state=True,
        torch_compile=False,
    ),
    evaluation_cfg=EvaluationConfig(
        dataloader_cfg=evaluation_data,
        interval=(run_contract["total_step"] if is_ncp else checkpoint_interval) if cosine else None,
        steps=() if cosine else tuple((k * run_contract["total_step"] + 9) // 10 for k in range(1, 11)),
        expected_tokens=validation["eval_tokens"],
    ),
    sp_size=1,
    intra_layer_micro_batch=run_contract["intra_layer_micro_batch"] if is_ncp else 1,
    global_batch_size=run_contract["global_batch_size"],
    total_step=run_contract["total_step"],
    work_dir=Path(os.environ["WORK_DIR"]),
    seed=1234,
    checkpoint_interval=checkpoint_interval,
    checkpoint_steps=() if cosine else (run_contract["total_step"] - run_contract["decay_steps"],),
    checkpoint_maxkeep=1 if is_ncp or longcat else (5 if cosine else None),
    hf_interval=None,
    auto_resume=os.environ.get("AUTO_RESUME", "0") == "1",
    profile_time=False,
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
run_contract.update(
    source_commit=LONGCAT_SOURCE_COMMIT if longcat else "9892ab2e62f7a40a150b32433435dbe601d04eeb",
    data_hashes=DATA_HASHES,
    longcat=longcat,
)
