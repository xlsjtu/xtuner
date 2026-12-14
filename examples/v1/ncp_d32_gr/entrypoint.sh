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
case "${LONGCAT_NGRAM:-0}" in
    0) ncp_config="$script_dir/config.py" ;;
    1) ncp_config="$script_dir/longcat_config.py" ;;
    *) echo "LONGCAT_NGRAM must be 0 or 1" >&2; exit 2 ;;
esac
ncp_config="${1:-${NCP_CONFIG:-$ncp_config}}"
SOURCE_ROOT="$(cd "$script_dir/../../.." && pwd)"
cd "$SOURCE_ROOT"
export NODE_RANK="${KUBEBRAIN_REPLICA:?Missing RJob replica rank}"
export LOGNAME="${XTUNER_SUBMIT_USERNAME:?}" USER="${XTUNER_SUBMIT_USERNAME:?}"
export PATH="${TRAIN_ENV:?}/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export QUACK_COMPILE_WORKERS=1 TORCHINDUCTOR_COMPILE_THREADS=1 MLIR_DISABLE_MULTITHREADING=1
export NCP_SERIAL_CUTLASS_MLIR=1 NCP_CPUS_PER_RANK="${NCP_CPUS_PER_RANK:-12}"
cache_dir="$(mktemp -d "${TMPDIR:-/tmp}/ncp-gr.XXXXXXXX")"
export XDG_CACHE_HOME="$cache_dir/xdg" HF_HOME="$cache_dir/huggingface"
export TRITON_HOME="$cache_dir/triton-home" TRITON_CACHE_DIR="$cache_dir/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache_dir/inductor" QUACK_CACHE_DIR="$cache_dir/quack"
export WANDB_CONFIG_DIR="$cache_dir/wandb-config" WANDB_CACHE_DIR="$cache_dir/wandb-cache" WANDB_DATA_DIR="$cache_dir/wandb-data"
mkdir -p "${WORK_DIR:?}/node-logs" "$WANDB_CONFIG_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
exec >>"$WORK_DIR/node-logs/node-$NODE_RANK.log" 2>&1
endpoint="$("$TRAIN_ENV/bin/python" "$script_dir/gr_rendezvous.py")"
read -r MASTER_ADDR MASTER_PORT <<<"$endpoint"
export MASTER_ADDR MASTER_PORT
printf '[%s] RJob rank %s/%s on %s, torchrun rendezvous %s:%s\n' \
    "$(date -Is)" "$NODE_RANK" "$NODE_COUNT" "$(hostname)" "$MASTER_ADDR" "$MASTER_PORT"

export DATA_DIR="${DATA_DIR:-/mnt/shared-storage-user/linzhouhan/public_data/A_rebalanced_276B/tokenized/a276-indexed-selected-v3}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-/mnt/shared-storage-gpfs2/plm-gpfs/public_data_model/data/dolma3_mix-150B-1025/megatron_qwen35_8192/tokenizer/Qwen3.5-0.8B-Base}"
export TOKENIZER_PROVENANCE="${TOKENIZER_PROVENANCE:-$script_dir/../scaling_ladder/tokenizer_provenance.json}"
export WANDB_PROJECT="${WANDB_PROJECT:-NCP-MoE}"
export PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export XTUNER_USE_NATIVE_RMSNORM="${XTUNER_USE_NATIVE_RMSNORM:-0}"
export XTUNER_MUON_USE_TRITON="${XTUNER_MUON_USE_TRITON:-0}"
export XTUNER_USE_CUTLASS_GROUP_GEMM="${XTUNER_USE_CUTLASS_GROUP_GEMM:-0}"
export XTUNER_DETERMINISTIC="${XTUNER_DETERMINISTIC:-true}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:16:8}"
export QUACK_COMPILE_WORKERS="${QUACK_COMPILE_WORKERS:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:False}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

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
    -m examples.v1.ncp_d32_gr.gr_worker \
    --config="$ncp_config"
