#!/usr/bin/env bash
# Unified two-stage Muon entry. submit.py only allocates resources and freezes source.
set -Eeuo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CODE_DIR="${CODE_DIR:-$(cd "$ROOT/../../../.." && pwd)}"
export NNODES="${NNODES:-${NODE_COUNT:-${KUBEBRAIN_REPLICA_TOTAL:-4}}}"
export NODE_RANK="${NODE_RANK:-${KUBEBRAIN_REPLICA:-0}}"
export RUN_MASTER_PORT="${RUN_MASTER_PORT:-31813}"
export NCP_STAGES="${NCP_STAGES:-1,2}"
export PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python}"
export FLA_SITE="${FLA_SITE:-/mnt/shared-storage-gpfs2/plm-gpfs/kyyang/qwen35_h_temp_sweep_20261027/.runtime-image-py312-fla051/site-packages}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-/mnt/shared-storage-user/linzhouhan/kyyang/hf_ckpts/ncp_qwen35_v3_step475k_traininit}"
data_root=/mnt/shared-storage-user/linzhouhan/kyyang/longctx_40b/ncp_40b_two_stage_v1/data/packed
export STAGE1_DATA="${STAGE1_DATA:-$data_root/64k-s0-stage1-v1}"
export STAGE2_DATA="${STAGE2_DATA:-$data_root/256k-s0-stage2-v1}"
fail() { echo "worker: $*" >&2; exit 2; }
positive() { [[ "$2" =~ ^[1-9][0-9]*$ ]] || fail "$1 must be a positive integer"; }
case "$NCP_STAGES" in 1|2|1,2) ;; *) fail 'NCP_STAGES must be 1, 2, or 1,2' ;; esac
export PERF_ONLY="${PERF_ONLY:-0}"
case "$PERF_ONLY" in 0|1) ;; *) fail 'PERF_ONLY must be 0 or 1' ;; esac
if [[ "$PERF_ONLY" == 1 ]]; then
  [[ "$NCP_STAGES" != 1,2 ]] || fail 'PERF_ONLY requires one stage and explicit Stage2 initialization'
  case "${FORMAL_100B:-0}" in 1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss])
    fail 'PERF_ONLY cannot be used for FORMAL_100B' ;; esac
fi
positive NNODES "$NNODES"
[[ "$NODE_RANK" =~ ^[0-9]+$ && "$NODE_RANK" -lt "$NNODES" ]] || fail 'Invalid NODE_RANK'
world_size=$((NNODES * 8))
if [[ "$NCP_STAGES" == 1,2 && ( -n "${TOTAL_STEP:-}" || -n "${PHASE_STEPS:-}" ) ]]; then
  fail 'For two stages use STAGE1/2_STEPS and STAGE1/2_PHASE_STEPS, not TOTAL_STEP/PHASE_STEPS'
fi
export STAGE1_STEPS="${STAGE1_STEPS:-${TOTAL_STEP:-4768}}"
export STAGE2_STEPS="${STAGE2_STEPS:-${TOTAL_STEP:-1414}}"
stage1_target="${STAGE1_PHASE_STEPS:-${PHASE_STEPS:-$STAGE1_STEPS}}"
stage2_target="${STAGE2_PHASE_STEPS:-${PHASE_STEPS:-$STAGE2_STEPS}}"
for pair in STAGE1_STEPS STAGE2_STEPS stage1_target stage2_target; do positive "$pair" "${!pair}"; done
(( stage1_target <= STAGE1_STEPS && stage2_target <= STAGE2_STEPS )) || fail 'Phase target exceeds stage horizon'
if [[ "$NCP_STAGES" == 1,2 && "$stage1_target" != "$STAGE1_STEPS" ]]; then
  fail 'Stage2 requires the completed Stage1 horizon; use NCP_STAGES=1 for a partial Stage1 run'
fi
if [[ "${DIRECT_STAGE2:-0}" == 1 && ( "$NCP_STAGES" != 2 || -z "${START_STAGE2_FROM:-}" ) ]]; then
  fail 'DIRECT_STAGE2=1 requires NCP_STAGES=2 and START_STAGE2_FROM'
fi
if [[ -n "${START_STAGE2_FROM:-}" && "$NCP_STAGES" != 2 ]]; then
  fail 'START_STAGE2_FROM is only for standalone Stage2; paired stages use their own Stage1 result'
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  export RUN_ID="${RUN_ID:-longctx-dry-run}"
  export RUN_DIR="${RUN_DIR:-/mnt/shared-storage-user/linzhouhan/kyyang/xtuner_runs/$RUN_ID}"
  export MASTER_ADDR="${MASTER_ADDR:-<master-address>}"
else
  : "${RUN_ID:?}" "${RUN_DIR:?}" "${MASTER_ADDR:?}"
fi
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR}"
case "$OUTPUT_ROOT" in /mnt/shared-storage-user/linzhouhan/kyyang/*|/mnt/shared-storage-user/zhongxiaolong/*|/mnt/shared-storage-user/llmrazor-share/*) ;; *) fail 'OUTPUT_ROOT must use approved storage' ;; esac
common_gbs="${GLOBAL_BATCH_SIZE:-}"
common_sp="${SP_SIZE:-}"
common_reshard="${RESHARD_AFTER_FORWARD:-}"
common_hsdp_sharding_size="${HSDP_SHARDING_SIZE:-}"
common_no_sync="${GRADIENT_ACCUMULATION_NO_SYNC:-${NO_SYNC:-}}"
common_all2all="${MUON_ENABLE_ALL2ALL:-}"
common_mbs="${MICRO_BATCH_SIZE:-1}"
common_interval="${CHECKPOINT_INTERVAL:-}"
# Capture caller settings before the stage loop so Stage1 defaults cannot leak into Stage2.
common_dynamic_sequence="${XTUNER_Q35V2_DYNAMIC_SEQUENCE:-0}"
common_warmup_plan="${XTUNER_COMPILE_WARMUP_PLAN:-}"
common_fla_cache_mode="${FLA_CACHE_MODE:-}"
common_warmup_gc="${XTUNER_COMPILE_WARMUP_GC_COLLECT:-}"
common_warmup_release="${XTUNER_COMPILE_WARMUP_RELEASE_CUDA_CACHE:-}"
batch_tokens="${GLOBAL_BATCH_TOKENS:-}"
if [[ -z "$batch_tokens" ]]; then
  case "$NNODES" in
    4) batch_tokens=1048576 ;;   # 32 GPUs: 1M, proportional to 1024 GPUs / 32M.
    16) batch_tokens=4194304 ;;  # 128 GPUs: 4M, with the same per-GPU token budget.
    128) batch_tokens=33554432 ;;
  esac
fi
[[ -z "$batch_tokens" ]] || positive GLOBAL_BATCH_TOKENS "$batch_tokens"
unset PYTHONHOME PYTHONOPTIMIZE MUON_CPU_PREFLIGHT
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PYTHONPATH="$CODE_DIR:$FLA_SITE"
if [ -n "${NCP_TORCH_OVERRIDE:-}" ]; then
  export PYTHONPATH="$NCP_TORCH_OVERRIDE:$PYTHONPATH"
fi
export XTUNER_HF_IMPL=false XTUNER_USE_FA3=${XTUNER_USE_FA3:-1} XTUNER_MUON_USE_TRITON=0
export XTUNER_CHUNK_GRAD_ACCUMULATION=true NCP_AUX_LOSS_CHUNK_SIZE=1024
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XTUNER_GDN_CUSTOM_OP=1 XTUNER_GDN_FUSED_QK_L2=1 XTUNER_GDN_FUSED_NORM_GATE=1
export NCP_Q35V2_CACHE_CROSS_SOURCE_RMS=0 NCP_Q35V2_TRITON_DUAL_CROSS_MUDD=0
export NCP_Q35V2_TORCH_RMS=1 NCP_Q35V2_MUDD_RMS=1 NCP_Q35V2_GDN_TORCH_INPUT_NORM=1
export NCP_Q35V2_PACKED_SP_COMM=0 NCP_Q35V2_FUSED_MUDD_MIX=0
export NCP_Q35V2_SELF_RMS_STATS=0 NCP_Q35V2_GDN_MERGED_Q_PROJ=0
export NCP_OPT_PROFILE="${NCP_OPT_PROFILE:-infra}"
case "$NCP_OPT_PROFILE" in infra) optimized=1 ;; reference) optimized=0 ;; *) fail 'Invalid NCP_OPT_PROFILE' ;; esac
export NCP_Q35V2_NATIVE_RMS_BACKWARD="$optimized" NCP_Q35V2_TRITON_SOURCE_SCALE="$optimized"
export NCP_Q35V2_LOCAL_OUTPUT_SHARD="$optimized" NCP_Q35V2_LOCAL_CONCEPT_SP="$optimized"
export XTUNER_DETERMINISTIC=false
export OPTIMIZER=muon SWAP_OPTIMIZER=false LR=6e-5
export DEBUG_SKIP_SAVE="${NCP_DEBUG_SKIP_SAVE:-false}" AUTO_RESUME="${NCP_AUTO_RESUME:-true}" SEED=42
if [[ "$PERF_ONLY" == 1 ]]; then export DEBUG_SKIP_SAVE="${NCP_DEBUG_SKIP_SAVE:-true}" AUTO_RESUME="${NCP_AUTO_RESUME:-false}"; fi
export LOSS_CHUNK_SIZE="${LOSS_CHUNK_SIZE:-512}" DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
export HSDP_SHARDING_SIZE="${HSDP_SHARDING_SIZE:-}"
export PROFILE_STEP="${PROFILE_STEP:-}" PROFILE_TIME="${PROFILE_TIME:-false}" PROFILE_MEMORY="${PROFILE_MEMORY:-false}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_ENABLE_MONITORING=1 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="/tmp/$RUN_ID/node-$NODE_RANK/triton"
export TORCHINDUCTOR_CACHE_DIR="/tmp/$RUN_ID/node-$NODE_RANK/inductor"
scripts="$CODE_DIR/examples/v1/scripts/qwen35_9b_longctx"
export MUON_GROUP_CONTRACT="$scripts/optimizer_group_contract.json"
config="$CODE_DIR/examples/v1/config/ncp_qwen35_v3_muon_self475k_s1s2.py"
if [[ -n "${CONFIG_PATH:-}" && "$CONFIG_PATH" != "$config" && "$CONFIG_PATH" != examples/v1/config/ncp_qwen35_v3_muon_self475k_s1s2.py ]]; then
  fail 'This worker uses the formal two-stage recipe; CONFIG_PATH conflicts with it'
fi
if [[ -n "${NCP_GDB_LOCAL_RANKS:-}" ]]; then
  cmd=("$PYTHON_BIN" -m torch.distributed.run --nnodes="$NNODES" --nproc-per-node=8
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$RUN_MASTER_PORT"
    --max-restarts=0 --monitor-interval=2 --no-python
    bash "$scripts/gdb_rank.sh" "$PYTHON_BIN" -m xtuner.v1.train.cli.sft --config "$config")
else
  cmd=("$PYTHON_BIN" -m torch.distributed.run --nnodes="$NNODES" --nproc-per-node=8
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$RUN_MASTER_PORT"
    --max-restarts=0 --monitor-interval=2 -m xtuner.v1.train.cli.sft --config "$config")
fi
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  # Validate both stages before any CUDA import or training (e.g. SP16 on 8 GPUs).
  DRY_RUN=1 bash "$scripts/worker.sh" >/dev/null
  mkdir -p "$RUN_DIR/node-$NODE_RANK"
  exec > >(tee -a "$RUN_DIR/node-$NODE_RANK/worker.log") 2>&1
  phase=preflight
  finish() {
    rc=$?; trap - EXIT
    printf '{"phase":"%s","exit_code":%d}\n' "$phase" "$rc" > "$RUN_DIR/node-$NODE_RANK/status.json.tmp"
    mv "$RUN_DIR/node-$NODE_RANK/status.json.tmp" "$RUN_DIR/node-$NODE_RANK/status.json"
    exit "$rc"
  }
  trap finish EXIT
  cd "$CODE_DIR"
  SOURCE_SHA256=$("$PYTHON_BIN" "$scripts/training_guard.py" source-sha)
  export SOURCE_SHA256
  "$PYTHON_BIN" - <<'PY'
import importlib.metadata as md
import os
import torch
_alt = bool(os.environ.get('NCP_TORCH_OVERRIDE'))
if _alt:
    assert torch.__version__.startswith('2.12.'), torch.__version__
    from flash_attn.flash_attn_interface import flash_attn_gpu as _fa2
    assert callable(_fa2.varlen_fwd)
else:
    import flash_attn_interface
    assert torch.__version__.startswith('2.9.1'), torch.__version__
    assert callable(flash_attn_interface.flash_attn_varlen_func)
assert md.version('fla-core') == md.version('flash-linear-attention') == '0.5.1'
assert torch.cuda.device_count() == 8
PY
fi
run_phase() {
  export PHASE_STEPS="$1"
  "${cmd[@]}" 2>&1 | tee -a "$RUN_DIR/node-$NODE_RANK/stage$NCP_STAGE.log"
}
IFS=, read -r -a stages <<< "$NCP_STAGES"
for NCP_STAGE in "${stages[@]}"; do
  export NCP_STAGE WORK_DIR="$OUTPUT_ROOT/stage$NCP_STAGE/work_dir"
  stage_hsdp_key="STAGE${NCP_STAGE}_HSDP_SHARDING_SIZE"
  stage_hsdp_default="$common_hsdp_sharding_size"
  # Validated 128-GPU Stage1 winner: shard64 x replica2. Other sizes keep Full FSDP.
  if [[ "$NCP_STAGE" == 1 && "$world_size" == 128 && -z "$stage_hsdp_default" ]]; then
    stage_hsdp_default=64
  fi
  export HSDP_SHARDING_SIZE="${!stage_hsdp_key:-$stage_hsdp_default}"
  # "full" explicitly overrides a common HSDP setting for just this stage.
  if [[ "$HSDP_SHARDING_SIZE" == full ]]; then export HSDP_SHARDING_SIZE=""; fi
  if [[ "$NCP_STAGE" == 1 ]]; then
    export SEQUENCE_LENGTH=65536 NCP_MODEL_PATH="$INIT_CHECKPOINT" NCP_PACK_PATH="$STAGE1_DATA"
    # 2026-11-06 / 128 GPUs: SP8, MBS1, HSDP64x2, no_sync won the staged scan.
    # Explicit stage/common HSDP overrides remain supported.
    export SP_SIZE="${STAGE1_SP_SIZE:-${common_sp:-8}}" TOTAL_STEP="$STAGE1_STEPS"
    export XTUNER_Q35V2_DYNAMIC_SEQUENCE="${XTUNER_STAGE1_DYNAMIC_SEQUENCE:-${XTUNER_Q35V2_DYNAMIC_SEQUENCE:-1}}"
    export XTUNER_GDN_L2NORM_STABLE_BUCKET="${XTUNER_GDN_L2NORM_STABLE_BUCKET:-1}"
    export XTUNER_MUDD_SOURCE_SCALE_DYNAMIC_ROWS="${XTUNER_MUDD_SOURCE_SCALE_DYNAMIC_ROWS:-1}"
    export FLA_CACHE_MODE="${common_fla_cache_mode:-disabled}"
    export XTUNER_COMPILE_WARMUP_PLAN="${XTUNER_STAGE1_COMPILE_WARMUP_PLAN:-$common_warmup_plan}"
    case "${XTUNER_STAGE1_COMPILE_WARMUP:-1}" in
      0) unset XTUNER_COMPILE_WARMUP_PLAN ;;
      1)
        if [[ -z "$XTUNER_COMPILE_WARMUP_PLAN" && "$SP_SIZE" == 8 ]]; then
          export XTUNER_COMPILE_WARMUP_PLAN="$scripts/stage1_compile_warmup_sp8.json"
        fi ;;
      *) fail 'XTUNER_STAGE1_COMPILE_WARMUP must be 0 or 1' ;;
    esac
    export XTUNER_COMPILE_WARMUP_GC_COLLECT="${XTUNER_STAGE1_COMPILE_WARMUP_GC_COLLECT:-${common_warmup_gc:-0}}"
    export XTUNER_COMPILE_WARMUP_RELEASE_CUDA_CACHE="${XTUNER_STAGE1_COMPILE_WARMUP_RELEASE_CUDA_CACHE:-${common_warmup_release:-0}}"
    export RESHARD_AFTER_FORWARD="${STAGE1_RESHARD_AFTER_FORWARD:-${common_reshard:-false}}"
    export GRADIENT_ACCUMULATION_NO_SYNC="${STAGE1_NO_SYNC:-${common_no_sync:-true}}"
    export MUON_ENABLE_ALL2ALL="${STAGE1_MUON_ENABLE_ALL2ALL:-${common_all2all:-false}}"
    export MICRO_BATCH_SIZE="${STAGE1_MICRO_BATCH_SIZE:-$common_mbs}"
    export MODEL_COMPILE="${MODEL_COMPILE:-true}" RECOMPUTE_RATIO="${RECOMPUTE_RATIO:-0}" NCP_DP_LOAD_BALANCE=1
    export NCP_SHUFFLE="${STAGE1_SHUFFLE:-false}"
    export CHECKPOINT_INTERVAL="${STAGE1_CHECKPOINT_INTERVAL:-${common_interval:-1000}}"
    requested_gbs="${STAGE1_GLOBAL_BATCH_SIZE:-$common_gbs}"
    target="$stage1_target"
  else
    # Paired Stage2 inherits the completed Stage1 HF weights (default hf-4768),
    # then creates fresh optimizer/LR states in its own work_dir.
    # START_STAGE2_FROM selects a parent only for standalone Stage2.
    if [[ -n "${START_STAGE2_FROM:-}" ]]; then
      parent="$START_STAGE2_FROM"
    elif [[ "${DRY_RUN:-0}" == 1 ]]; then
      parent="$OUTPUT_ROOT/stage1/work_dir/<completed-hf-$STAGE1_STEPS>"
    else
      parent=$(WORK_DIR="$OUTPUT_ROOT/stage1/work_dir" NCP_STAGE=1 PHASE_STEPS="$STAGE1_STEPS" \
        "$PYTHON_BIN" "$scripts/training_guard.py" verify "$STAGE1_STEPS")
    fi
    export SEQUENCE_LENGTH=262144 NCP_MODEL_PATH="$parent" NCP_PACK_PATH="$STAGE2_DATA"
    export SP_SIZE="${STAGE2_SP_SIZE:-${common_sp:-16}}" TOTAL_STEP="$STAGE2_STEPS"
    export XTUNER_Q35V2_DYNAMIC_SEQUENCE="${XTUNER_STAGE2_DYNAMIC_SEQUENCE:-$common_dynamic_sequence}"
    export XTUNER_GDN_L2NORM_STABLE_BUCKET="${XTUNER_GDN_L2NORM_STABLE_BUCKET:-1}"
    export XTUNER_MUDD_SOURCE_SCALE_DYNAMIC_ROWS="${XTUNER_MUDD_SOURCE_SCALE_DYNAMIC_ROWS:-1}"
    export FLA_CACHE_MODE="${common_fla_cache_mode:-disabled}"
    export XTUNER_COMPILE_WARMUP_PLAN="${XTUNER_STAGE2_COMPILE_WARMUP_PLAN:-$common_warmup_plan}"
    case "${XTUNER_STAGE2_COMPILE_WARMUP:-1}" in
      0) unset XTUNER_COMPILE_WARMUP_PLAN ;;
      1)
        if [[ -z "$XTUNER_COMPILE_WARMUP_PLAN" ]]; then
          [[ "$SP_SIZE" == 16 ]] || fail 'Stage2 warmup requires XTUNER_STAGE2_COMPILE_WARMUP_PLAN for SP other than 16; use XTUNER_STAGE2_COMPILE_WARMUP=0 to disable'
          export XTUNER_COMPILE_WARMUP_PLAN="$scripts/stage2_compile_warmup_sp16.json"
        fi ;;
      *) fail 'XTUNER_STAGE2_COMPILE_WARMUP must be 0 or 1' ;;
    esac
    # Collect unreachable compiler temporaries, then retain warmed allocator blocks.
    export XTUNER_COMPILE_WARMUP_GC_COLLECT="${XTUNER_STAGE2_COMPILE_WARMUP_GC_COLLECT:-${common_warmup_gc:-1}}"
    export XTUNER_COMPILE_WARMUP_RELEASE_CUDA_CACHE="${XTUNER_STAGE2_COMPILE_WARMUP_RELEASE_CUDA_CACHE:-${common_warmup_release:-0}}"
    export RESHARD_AFTER_FORWARD="${STAGE2_RESHARD_AFTER_FORWARD:-${common_reshard:-false}}"
    export GRADIENT_ACCUMULATION_NO_SYNC="${STAGE2_NO_SYNC:-${common_no_sync:-false}}"
    export MUON_ENABLE_ALL2ALL="${STAGE2_MUON_ENABLE_ALL2ALL:-${common_all2all:-true}}"
    export MICRO_BATCH_SIZE="${STAGE2_MICRO_BATCH_SIZE:-$common_mbs}"
    export MODEL_COMPILE="${MODEL_COMPILE:-true}" RECOMPUTE_RATIO="${RECOMPUTE_RATIO:-0}" NCP_DP_LOAD_BALANCE=1
    export NCP_SHUFFLE="${STAGE2_SHUFFLE:-false}"
    export CHECKPOINT_INTERVAL="${STAGE2_CHECKPOINT_INTERVAL:-${common_interval:-200}}"
    requested_gbs="${STAGE2_GLOBAL_BATCH_SIZE:-$common_gbs}"
    target="$stage2_target"
  fi
  formal="${FORMAL_100B:-0}"
  case "${formal,,}" in 1|true|yes) export CHECKPOINT_INTERVAL=5000 ;; esac
  positive SP_SIZE "$SP_SIZE"
  case "$NCP_STAGE:$SP_SIZE" in 1:8|1:16|1:32|2:16|2:32) ;; *) fail 'Unsupported SP for this stage' ;; esac
  (( world_size % SP_SIZE == 0 )) || fail 'WORLD_SIZE must be divisible by SP_SIZE'
  if [[ -n "$batch_tokens" ]]; then
    (( batch_tokens % SEQUENCE_LENGTH == 0 )) || fail 'GLOBAL_BATCH_TOKENS must divide by sequence length'
    gbs=$((batch_tokens / SEQUENCE_LENGTH))
    [[ -z "$requested_gbs" || "$requested_gbs" == "$gbs" ]] || fail 'GBS conflicts with GLOBAL_BATCH_TOKENS'
  else
    gbs="${requested_gbs:-64}"
  fi
  positive GLOBAL_BATCH_SIZE "$gbs"
  export GLOBAL_BATCH_SIZE="$gbs" PHASE_STEPS="$target"
  (( gbs % (world_size / SP_SIZE) == 0 )) || fail 'GBS must be divisible by WORLD_SIZE/SP_SIZE'
  positive MICRO_BATCH_SIZE "$MICRO_BATCH_SIZE"
  packs_per_dp=$((gbs / (world_size / SP_SIZE)))
  (( packs_per_dp % MICRO_BATCH_SIZE == 0 )) || fail 'MICRO_BATCH_SIZE must divide packs per DP replica (GBS / DP)'
  gas=$((packs_per_dp / MICRO_BATCH_SIZE))
  positive CHECKPOINT_INTERVAL "$CHECKPOINT_INTERVAL"
  if [[ -n "$HSDP_SHARDING_SIZE" ]]; then
    positive HSDP_SHARDING_SIZE "$HSDP_SHARDING_SIZE"
    (( world_size % HSDP_SHARDING_SIZE == 0 )) || fail 'HSDP shard size must divide WORLD_SIZE'
  fi
  printf 'STAGE=%s WORLD_SIZE=%s SP=%s GBS=%s TOKENS=%s SEQUENCE=%s MBS=%s GAS=%s HORIZON=%s TARGET=%s RECOMPUTE=%s COMPILE=%s CHECKPOINT_INTERVAL=%s DP_BALANCE=%s\n' \
    "$NCP_STAGE" "$world_size" "$SP_SIZE" "$gbs" "$((gbs * SEQUENCE_LENGTH))" "$SEQUENCE_LENGTH" "$MICRO_BATCH_SIZE" "$gas" "$TOTAL_STEP" "$target" "$RECOMPUTE_RATIO" "$MODEL_COMPILE" "$CHECKPOINT_INTERVAL" "$NCP_DP_LOAD_BALANCE"
  printf 'HSDP_SHARDING_SIZE=%s NO_SYNC=%s RESHARD_AFTER_FORWARD=%s MUON_ALL2ALL=%s INTRA_LAYER_MBS=1\n' \
    "${HSDP_SHARDING_SIZE:-full-world}" "$GRADIENT_ACCUMULATION_NO_SYNC" "$RESHARD_AFTER_FORWARD" "$MUON_ENABLE_ALL2ALL"
  printf 'DYNAMIC_SEQUENCE=%s COMPILE_WARMUP_PLAN=%s FLA_CACHE_MODE=%s\n' \
    "$XTUNER_Q35V2_DYNAMIC_SEQUENCE" "${XTUNER_COMPILE_WARMUP_PLAN:-off}" "${FLA_CACHE_MODE:-library-default}"
  printf 'WARMUP_GC=%s WARMUP_RELEASE_CUDA_CACHE=%s\n' \
    "$XTUNER_COMPILE_WARMUP_GC_COLLECT" "$XTUNER_COMPILE_WARMUP_RELEASE_CUDA_CACHE"
  printf 'PERF_ONLY=%s DEBUG_SKIP_SAVE=%s AUTO_RESUME=%s\n' "$PERF_ONLY" "$DEBUG_SKIP_SAVE" "$AUTO_RESUME"
  printf 'INIT=%s\nDATA=%s\nWORK_DIR=%s\n'  "$NCP_MODEL_PATH" "$NCP_PACK_PATH" "$WORK_DIR"
  if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; continue; fi
  test -f "$NCP_MODEL_PATH/config.json"
  test -f "$NCP_PACK_PATH/manifest.json"
  "$PYTHON_BIN" "$scripts/training_guard.py" prepare
  if [[ "$PERF_ONLY" == 1 ]]; then
    phase="stage${NCP_STAGE}_performance"
    run_phase "$target"
    continue
  fi
  current=$("$PYTHON_BIN" "$scripts/training_guard.py" current-step)
  (( current <= target )) || fail "Checkpoint step $current exceeds requested target $target"
  if (( current < 2 && target >= 2 )); then
    phase="stage${NCP_STAGE}_save_gate"
    run_phase 2
    "$PYTHON_BIN" "$scripts/training_guard.py" verify 2
    current=2
  fi
  if (( current < target )); then
    phase="stage${NCP_STAGE}_resume_or_train"
    run_phase "$target"
  fi
  export PHASE_STEPS="$target"
  "$PYTHON_BIN" "$scripts/training_guard.py" verify "$target"
done
phase=completed
