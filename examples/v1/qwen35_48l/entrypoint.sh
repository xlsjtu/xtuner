#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$SOURCE_ROOT"

# Preview submissions with RJob; never turn an old preview into training.
if [[ "${DRY_RUN:-false}" != false && "${DRY_RUN:-0}" != 0 ]]; then
    echo "Use DRY_RUN=true bash $SCRIPT_DIR/rjob.sh to preview a submission." >&2
    exit 2
fi

# Shared dataset defaults; override worker settings explicitly with rjob -e.
export WORK_DIR="${WORK_DIR:-$SOURCE_ROOT/work_dirs/qwen35_48l/${JOB_NAME:-qwen35-48l}}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-/mnt/shared-storage-gpfs2/plm-gpfs/public_data_model/data/dolma3_mix-150B-1025/megatron_qwen35_8192/tokenizer/Qwen3.5-0.8B-Base}"
export TOKENIZER_PROVENANCE="${TOKENIZER_PROVENANCE:-$SCRIPT_DIR/../scaling_ladder/tokenizer_provenance.json}"
export DATA_DIR="${DATA_DIR:-/mnt/shared-storage-user/linzhouhan/public_data/olmo-500B-qwen35-tokenized}"
export WANDB_PROJECT="${WANDB_PROJECT:-NCP-MoE}"
export PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Backend defaults from the pinned benchmark; caller overrides remain explicit.
rmsnorm_default=1
if [[ "${1:-$SCRIPT_DIR/config.py}" == "$SCRIPT_DIR/config.py" && "${VARIANT:-vanilla}" == ncp && "${LONGCAT:-0}" == 0 ]]; then
    rmsnorm_default=0
fi
export XTUNER_USE_NATIVE_RMSNORM="${XTUNER_USE_NATIVE_RMSNORM:-$rmsnorm_default}"
export XTUNER_USE_FA3="${XTUNER_USE_FA3:-1}"
export XTUNER_MUON_USE_TRITON="${XTUNER_MUON_USE_TRITON:-0}"
export XTUNER_HF_IMPL="${XTUNER_HF_IMPL:-0}"
export XTUNER_DETERMINISTIC="${XTUNER_DETERMINISTIC:-true}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:16:8}"
export QUACK_COMPILE_WORKERS="${QUACK_COMPILE_WORKERS:-1}"

# RJob supplies these coordinates; a direct one-node launch uses local defaults.
NODE_COUNT="${NODE_COUNT:-1}"
PROC_PER_NODE="${PROC_PER_NODE:-8}"
if (( NODE_COUNT > 1 )); then
    : "${NODE_RANK:?set NODE_RANK for multiple nodes}" "${MASTER_ADDR:?set MASTER_ADDR for multiple nodes}"
fi
export WORLD_SIZE=$((NODE_COUNT * PROC_PER_NODE))

exec torchrun \
    --nnodes="$NODE_COUNT" \
    --node-rank="${NODE_RANK:-0}" \
    --master-addr="${MASTER_ADDR:-127.0.0.1}" \
    --master-port="${MASTER_PORT:-29500}" \
    --nproc-per-node="$PROC_PER_NODE" \
    -m xtuner.v1.train.cli.sft \
    --config="${1:-$SCRIPT_DIR/config.py}"
