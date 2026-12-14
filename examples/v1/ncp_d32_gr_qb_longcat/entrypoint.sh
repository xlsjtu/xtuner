#!/usr/bin/env bash
set -euo pipefail
if [[ "$(id -u)" == 0 && "${XTUNER_SUBMIT_UID:?}" != 0 ]]; then
    exec setpriv --reuid "$XTUNER_SUBMIT_UID" --regid "${XTUNER_SUBMIT_GID:?}" \
        --groups "${XTUNER_SUBMIT_GROUPS:?}" bash "$0" "$@"
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${DRY_RUN:-false}" != false && "${DRY_RUN:-0}" != 0 ]]; then
    echo "Use DRY_RUN=true bash $script_dir/rjob.sh to preview a submission." >&2
    exit 2
fi
source "$script_dir/env.sh"
source_root="$(cd "$script_dir/../../.." && pwd)"
cd "$source_root"
export NODE_COUNT="${DIRECT_POOL_NNODES:?Holder node count is required}"
export PROC_PER_NODE="${DIRECT_POOL_GPUS_PER_NODE:?Holder GPU count is required}"
export NODE_RANK="${DIRECT_POOL_NODE_RANK:?Holder node rank is required}"
: "${MASTER_ADDR:?Holder rendezvous address is required}" "${MASTER_PORT:?Holder rendezvous port is required}"
export LOGNAME="${XTUNER_SUBMIT_USERNAME:?}" USER="$XTUNER_SUBMIT_USERNAME"
export PATH="$TRAIN_ENV/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$source_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export QUACK_COMPILE_WORKERS=1 TORCHINDUCTOR_COMPILE_THREADS=1 MLIR_DISABLE_MULTITHREADING=1
export NCP_SERIAL_CUTLASS_MLIR=1 NCP_CPUS_PER_RANK=12
cache_dir="$(mktemp -d "${TMPDIR:-/tmp}/ncp-d32-gr-qb-longcat.XXXXXXXX")"
export XDG_CACHE_HOME="$cache_dir/xdg" HF_HOME="$cache_dir/huggingface"
export TRITON_HOME="$cache_dir/triton-home" TRITON_CACHE_DIR="$cache_dir/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache_dir/inductor" QUACK_CACHE_DIR="$cache_dir/quack"
export WANDB_CONFIG_DIR="$cache_dir/wandb-config" WANDB_CACHE_DIR="$cache_dir/wandb-cache" WANDB_DATA_DIR="$cache_dir/wandb-data"
mkdir -p "${WORK_DIR:?}/node-logs" "$WANDB_CONFIG_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
exec >>"$WORK_DIR/node-logs/node-$NODE_RANK-${DIRECT_POOL_RUN_ID:?}.log" 2>&1

# Reuse GR's CPU-affinity and compiler setup; Holder supplies rendezvous.
exec torchrun --nnodes="$NODE_COUNT" --nproc-per-node="$PROC_PER_NODE" \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    -m examples.v1.ncp_d32_gr.gr_worker --config="${1:-$script_dir/config.py}"
