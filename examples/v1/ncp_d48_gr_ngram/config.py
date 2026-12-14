"""D48 NCP-GR/VQ/QB + LongCat, external pretraining data, 100B slots."""

import hashlib
import importlib.util
import math
import os
import sys
from pathlib import Path

from examples.v1.optim import moe_optimizer_overrides
from examples.v1.scaling_ladder.model_configs import model_config
from xtuner.v1._writer import WandbConfig
from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.moe.ncp_moe.ncp_moe_gr import ConceptLMQwen35MoEGRConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig
from xtuner.v1.module.residual.gated_residual import GRConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.optim.update_metrics import OptimizerMetricsConfig
from xtuner.v1.train import LoadCheckpointConfig, TrainerConfig
from xtuner.v1.utils.internal_metrics import InternalMetricsConfig


# Data preparation and readers are managed outside this model/optimizer recipe.
data_config_path = Path(
    os.environ.get(
        "DATALOADER_CONFIG",
        "/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/data/ncp-d48-j20-offline-500b/"
        "code-formal/examples/v1/ncp_d48_gr_ngram/offline/config.py",
    )
).resolve(strict=True)
data_module_name = "_ncp_d48_training_data_" + hashlib.sha256(str(data_config_path).encode()).hexdigest()[:16]
data_spec = importlib.util.spec_from_file_location(
    data_module_name, data_config_path, submodule_search_locations=[str(data_config_path.parent)]
)
if data_spec is None or data_spec.loader is None:
    raise ValueError(f"Cannot load external training data config: {data_config_path}")
data_module = importlib.util.module_from_spec(data_spec)
sys.modules[data_spec.name] = data_module
data_spec.loader.exec_module(data_module)


smoke_flag = os.environ.get("SMOKE_TEST", "0")
if smoke_flag not in ("0", "1"):
    raise ValueError("SMOKE_TEST must be 0 or 1")
smoke = smoke_flag == "1"
world = int(os.environ.get("WORLD_SIZE", "16" if smoke else "256"))
tower_depths = (12, 24, 12)
batch = int(os.environ.get("GLOBAL_BATCH_SIZE", "16" if smoke else "2048"))
sequence_length = int(os.environ.get("SEQUENCE_LENGTH", "8192"))
micro_batch = int(os.environ.get("INTRA_LAYER_MICRO_BATCH", "1" if smoke else "2"))
token_budget = int(os.environ.get("TRAIN_TOKENS", "100000000000"))
if sequence_length < 4 or sequence_length % 4:
    raise ValueError("Require a positive 4-token-aligned SEQUENCE_LENGTH")
if min(world, batch, micro_batch, token_budget) < 1 or batch % (world * micro_batch):
    raise ValueError("Require positive sizes and GBS divisible by WORLD_SIZE * INTRA_LAYER_MICRO_BATCH")
horizon = math.ceil(token_budget / (batch * sequence_length))
total = int(os.environ.get("TOTAL_STEP", "3" if smoke else str(horizon)))
if smoke and not 1 <= total <= 10:
    raise ValueError("Smoke must be bounded to 1–10 steps")
warmup = int(os.environ.get("WARMUP_STEPS", "600"))
if not 0 < total <= horizon or not 0 <= warmup < horizon:
    raise ValueError("Require 0 < TOTAL_STEP <= budget horizon and 0 <= WARMUP_STEPS < horizon")
longcat = os.environ.get("LONGCAT_NGRAM", "1")
if longcat != "1":
    raise ValueError("This optimizer comparison requires LONGCAT_NGRAM=1")
optimizer_kind = os.environ.get("OPTIMIZER", "adamw")
if optimizer_kind not in ("adamw", "muon"):
    raise ValueError("OPTIMIZER must be adamw or muon")
pack_lm_head = micro_batch > 1
loss = CELossConfig(
    mode="chunk",
    chunk_size=4096,
    chunk_inplace_backward=pack_lm_head,
    ce_kernel="flash_attn",
    loss_reduction="token",
    logits_z_loss_alpha=1e-5,
)
base = model_config("d32", kda=True)
base.lm_loss_cfg = loss
base.num_hidden_layers = base.max_window_layers = sum(tower_depths)
base.n_routed_experts = 256
base.with_shared_expert_gate = False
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
        # Sigmoid Top-8 of 256; same unit-variance calibration as the D32 recipe.
        router_scaling_factor=2.827289,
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
BASE_PARAMETERS = 41_635_593_856
if longcat == "1":
    model.longcat_ngram = LongCatNgramConfig(
        max_order=4,
        num_subtables=4,
        vocab_size_ratio=None,
        table_parameter_budget=20_000_000_000,
        embedding_dim=176,
        amplification="sqrt_hidden",
    )

muon = MuonConfig(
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
    extra_scale_factor=float(os.environ.get("MUON_EXTRA_SCALE", "0.18")),
    enable_all2all=True,
    weight_decay=0.1,
    embedding_weight_decay=0.0,
    lm_head_weight_decay=0.0,
    one_d_weight_decay=0.0,
    param_overrides={
        **moe_optimizer_overrides(model),
        r"^concept_quantizer\.codebook\.\d+$": {"algorithm": "adamw", "weight_decay": 0.1},
        r"^layers\.\d+\.self_attn\.[qkv]_conv1d\.weight$": {"algorithm": "adamw", "weight_decay": 0.1},
    },
    clip_grad_mode="all",
    max_grad_norm=1.0,
    adamw_foreach=True,
)
optimizer = (
    muon
    if optimizer_kind == "muon"
    else AdamWConfig(
        lr=5e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        embedding_weight_decay=0.0,
        lm_head_weight_decay=0.0,
        one_d_weight_decay=0.0,
        max_grad_norm=1.0,
        foreach=True,
        param_overrides=muon.param_overrides,
    )
)

trainer = TrainerConfig(
    model_cfg=model,
    tokenizer_path=os.environ["TOKENIZER_PATH"],
    dataloader_cfg=data_module.OfflineOBFDConfig(
        manifest_path=os.environ.get(
            "OFFLINE_DATA_MANIFEST",
            "/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/data/ncp-d48-j20-offline-500b/manifest.json",
        ),
        context_length=sequence_length,
    ),
    optim_cfg=optimizer,
    lr_cfg=LRConfig(lr_type="cosine", initial_step=0, warmup_steps=warmup, decay_steps=horizon, lr_min=5e-5),
    loss_cfg=loss,
    fsdp_cfg=FSDPConfig(
        tp_size=1,
        ep_size=1,
        cpu_offload=False,
        reshard_after_forward=True,
        hsdp_sharding_size=None,
        gradient_accumulation_no_sync=False,
        recompute_ratio=44 / 48,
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
    checkpoint_interval=None if smoke else int(os.environ.get("CHECKPOINT_INTERVAL", "1000")),
    checkpoint_maxkeep=1,
    checkpoint_steps=() if smoke else (total,),
    hf_interval=None,
    auto_resume=os.environ.get("AUTO_RESUME", "0") == "1",
    load_checkpoint_cfg=LoadCheckpointConfig(checkpoint_path=os.environ.get("RESUME_CHECKPOINT") or None),
    profile_time=False,
    exp_tracker=os.environ.get("EXP_TRACKER", "jsonl"),
    optimizer_metrics_cfg=OptimizerMetricsConfig(interval=int(os.environ.get("UPDATE_METRICS_INTERVAL", "1"))),
    internal_metrics_cfg=InternalMetricsConfig(
        collection_mode="training",
        internal_metrics_interval=100,
        ngram_metrics_interval=100 if longcat == "1" else 0,
        groups=("A", "B"),
        monitor_moe_stability=True,
    ),
    wandb_cfg=WandbConfig(
        project=os.environ.get("WANDB_PROJECT", "NCP-MoE"),
        entity=os.environ.get("WANDB_ENTITY"),
        name=os.environ.get("WANDB_NAME"),
        mode=os.environ.get("WANDB_MODE", "offline"),
    ),
)
table_parameters = projection_parameters = 0
if model.longcat_ngram is not None:
    rows, width = model.longcat_ngram.table_shape(model.vocab_size, model.hidden_size)
    table_parameters = sum(rows) * width
    projection_parameters = len(rows) * width * model.hidden_size
run_contract = {
    "smoke": smoke,
    "optimizer": optimizer_kind,
    "muon_extra_scale": muon.extra_scale_factor if optimizer_kind == "muon" else None,
    "tower_depths": tower_depths,
    "input_slots_per_step": batch * sequence_length,
    "requested_slots": token_budget,
    "scheduled_slots": horizon * batch * sequence_length,
    "contexts_per_rank": batch // world,
    "layer_groups_per_rank": batch // (world * micro_batch),
    "schedule_horizon": horizon,
    "base_parameters": BASE_PARAMETERS,
    "table_parameters": table_parameters,
    "projection_parameters": projection_parameters,
    "total_parameters": BASE_PARAMETERS + table_parameters + projection_parameters,
}
