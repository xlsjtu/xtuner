"""NCP-GR E8/P16/D8 with VQ/HLM on the original D32 backbone."""

import json
import os
from pathlib import Path

from examples.v1.optim import moe_optimizer_overrides
from examples.v1.scaling_ladder.model_configs import model_config
from examples.v1.vanilla_d32.data import DATA_IDENTITY, prepared_dataloader
from xtuner.v1._writer import WandbConfig
from xtuner.v1.config import FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.moe.ncp_moe.ncp_moe_gr import ConceptLMQwen35MoEGRConfig
from xtuner.v1.module.residual.gated_residual import GRConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.train import LoadCheckpointConfig, TrainerConfig
from xtuner.v1.train.evaluation import EvaluationConfig
from xtuner.v1.utils.internal_metrics import InternalMetricsConfig


prepared = Path(os.environ["DATA_DIR"])
ready = json.loads((prepared / "ready.json").read_text())
if ready.get("identity") != DATA_IDENTITY or ready.get("total_steps") != 16465:
    raise ValueError("DATA_DIR must identify the audited full A276 preparation")
world = int(os.environ.get("WORLD_SIZE", "128"))
tower_depths = (8, 16, 8)
micro_batch = int(os.environ.get("INTRA_LAYER_MICRO_BATCH", "2"))
batch = 2048
# HSDP shards within each group and replicates the shards across groups.
tuned_dp256 = world == 256 and micro_batch == 2
default_sharding = 32 if tuned_dp256 else 0
sharding_size = int(os.environ.get("NCP_GR_HSDP_SIZE", str(default_sharding)))
if sharding_size < 0 or (sharding_size and world % sharding_size):
    raise ValueError("NCP_GR_HSDP_SIZE must be zero or a positive divisor of WORLD_SIZE")
if world < 1 or micro_batch < 1 or batch % (world * micro_batch):
    raise ValueError("2048 must be divisible by WORLD_SIZE * INTRA_LAYER_MICRO_BATCH")
horizon = 16465
total = int(os.environ.get("TOTAL_STEP", str(horizon)))
eval_interval = int(os.environ.get("EVAL_INTERVAL", "1000"))
if not 0 < total <= horizon or eval_interval < 0:
    raise ValueError("Require 0 < TOTAL_STEP <= 16465 and EVAL_INTERVAL >= 0")

pack_lm_head = micro_batch > 1 and os.environ.get("NCP_GR_PACK_LM_HEAD", "1" if tuned_dp256 else "0") == "1"
loss = CELossConfig(
    mode="chunk",
    chunk_size=8192 if pack_lm_head else 16384,
    chunk_inplace_backward=pack_lm_head,
    ce_kernel="flash_attn",
    loss_reduction="token",
    logits_z_loss_alpha=1e-5,
)
base = model_config("d32", kda=True)
base.lm_loss_cfg = loss
base.num_hidden_layers = base.max_window_layers = sum(tower_depths)
base.sonicmoe_cfg.merge_micro_batches = micro_batch > 1
compile_gr = os.environ.get("NCP_GR_COMPILE_ROUTE", "1") == "1"
gr = GRConfig(
    compile_route=compile_gr,
    allow_eager_fallback=False,
    checkpoint_cache_scales=True,
    fused_read=compile_gr,
)
model = ConceptLMQwen35MoEGRConfig(
    **{
        name: getattr(base, name)
        for name in type(base).model_fields
        if name not in {"model_type", "router", "balancing_loss_cfg", "log_per_layer_maxvio"}
    },
    router=NoAuxRouterConfig(
        scoring_func="sigmoid",
        norm_topk_prob=True,
        # Moonlight Appendix C, Figure 6, calibrated for sigmoid Top-8 of 128.
        router_scaling_factor=2.826119,
        n_group=1,
        topk_group=1,
        bias_update_method="quantile",
        quantile_num_bins=1000,
        router_bias_update_speed=0.0,
    ),
    balancing_loss_cfg=None,
    log_per_layer_maxvio=True,
    gr_config=gr,
    concept_main_streams=True,
    concept_main_stream_vq=True,
    concept_batch_towers=micro_batch > 1,
    concept_pack_towers=micro_batch > 1,
    concept_pack_lm_head=pack_lm_head,
    concept_encoder_layers=tower_depths[0],
    concept_predictor_layers=tower_depths[1],
    concept_decoder_layers=tower_depths[2],
    concept_chunk_size=4,
    concept_chunk_merge_method="meanpooling",
    concept_shift_feature=True,
    concept_num_codebooks=32,
    concept_codebook_size=128,
    concept_commitment_cost=0.25,
    concept_merge_mode="raw_logits",
    concept_detach_hlm_target=True,
    concept_vq_loss_weight=1.0,
    concept_hlm_loss_weight=1.0,
)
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
        lr=5e-4,
        adamw_params_lr=5e-4,
        embed_lr=5e-4,
        lm_head_lr=5e-4,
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
        weight_decay=0.1,
        embedding_weight_decay=0.0,
        lm_head_weight_decay=0.0,
        one_d_weight_decay=0.0,
        param_overrides={
            **moe_optimizer_overrides(model),
            r"^concept_quantizer\.codebook\.\d+$": {"algorithm": "adamw", "weight_decay": 0.1},
            r"^layers\.\d+\.shared_expert_gate\.weight$": {"algorithm": "adamw", "weight_decay": 0.1},
            r"^layers\.\d+\.self_attn\.[qkv]_conv1d\.weight$": {"algorithm": "adamw", "weight_decay": 0.1},
        },
        clip_grad_mode="all",
        max_grad_norm=1.0,
        adamw_foreach=True,
    ),
    lr_cfg=LRConfig(lr_type="cosine", initial_step=0, warmup_steps=1600, decay_steps=horizon, lr_min=1e-4),
    loss_cfg=loss,
    fsdp_cfg=FSDPConfig(
        tp_size=1,
        ep_size=1,
        cpu_offload=False,
        reshard_after_forward=False,
        hsdp_sharding_size=sharding_size or None,
        gradient_accumulation_no_sync=True,
        recompute_ratio=0.0,
        vision_recompute_ratio=0.0,
        checkpoint_preserve_rng_state=True,
        torch_compile=False,
    ),
    evaluation_cfg=EvaluationConfig(
        dataloader_cfg=evaluation_data,
        interval=eval_interval,
        expected_tokens=ready["splits"]["validation_450M"]["tokens"],
    )
    if eval_interval
    else None,
    sp_size=1,
    global_batch_size=batch,
    intra_layer_micro_batch=micro_batch,
    total_step=total,
    work_dir=Path(os.environ["WORK_DIR"]),
    seed=1234,
    checkpoint_interval=int(os.environ.get("CHECKPOINT_INTERVAL", "1000")),
    checkpoint_maxkeep=3,
    hf_interval=None,
    auto_resume=os.environ.get("AUTO_RESUME", "0") == "1",
    load_checkpoint_cfg=LoadCheckpointConfig(checkpoint_path=os.environ.get("RESUME_CHECKPOINT") or None),
    profile_time=False,
    exp_tracker=os.environ.get("EXP_TRACKER", "jsonl"),
    internal_metrics_cfg=InternalMetricsConfig(
        collection_mode="training", internal_metrics_interval=100, groups=("A", "B"), monitor_moe_stability=True
    ),
    wandb_cfg=WandbConfig(
        project=os.environ["WANDB_PROJECT"],
        entity=os.environ.get("WANDB_ENTITY"),
        name=os.environ.get("WANDB_NAME"),
        mode=os.environ.get("WANDB_MODE", "offline"),
    ),
)
run_contract = {
    "data_identity": DATA_IDENTITY,
    "tower_depths": tower_depths,
    "input_tokens_per_step": batch * 8192,
    "max_targets_per_step": batch * 8192,
    "contexts_per_rank": batch // world,
    "layer_groups_per_rank": batch // (world * micro_batch),
    "schedule_horizon": horizon,
}
