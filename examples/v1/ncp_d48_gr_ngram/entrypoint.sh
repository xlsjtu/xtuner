#!/usr/bin/env bash
set -euo pipefail
if [[ "$(id -u)" == 0 && "${XTUNER_SUBMIT_UID:?}" != 0 ]]; then
    exec setpriv --reuid "$XTUNER_SUBMIT_UID" --regid "${XTUNER_SUBMIT_GID:?}" \
        --groups "${XTUNER_SUBMIT_GROUPS:?}" bash "$0" "$@"
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cache_dir="$(mktemp -d "${TMPDIR:-/tmp}/ncp-d48.XXXXXXXX")"
export XDG_CACHE_HOME="$cache_dir/xdg" HF_HOME="$cache_dir/huggingface"
export TRITON_HOME="$cache_dir/triton-home" TRITON_CACHE_DIR="$cache_dir/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache_dir/inductor" QUACK_CACHE_DIR="$cache_dir/quack"
export TORCH_EXTENSIONS_DIR="$cache_dir/torch-extensions"
export WANDB_CONFIG_DIR="$cache_dir/wandb-config" WANDB_CACHE_DIR="$cache_dir/wandb-cache" WANDB_DATA_DIR="$cache_dir/wandb-data"
mkdir -p "${WORK_DIR:?}/node-logs" "$WANDB_CONFIG_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
exec >>"$WORK_DIR/node-logs/${RUN_NAME:?}-node-$NODE_RANK.log" 2>&1
if [[ "$SMOKE_TEST" != 1 && -n "${SMOKE_RECEIPT:-}" ]]; then
    python -u - <<'PY_GATE'
import json
import os
import time
from pathlib import Path
receipt = Path(os.environ["SMOKE_RECEIPT"])
deadline = time.monotonic() + int(os.environ.get("SMOKE_WAIT_SECONDS", "3600"))
while True:
    result = json.loads(receipt.read_text()) if receipt.exists() else {}
    if result.get("status") == "passed":
        print("Smoke passed:", result.get("job_name"), flush=True)
        break
    if result.get("status") == "failed":
        raise SystemExit("Smoke failed; formal training will not start")
    if time.monotonic() >= deadline:
        raise SystemExit("Timed out waiting for the smoke receipt")
    print("Waiting for smoke validation:", receipt, flush=True)
    time.sleep(30)
PY_GATE
fi
# Holder owns rendezvous and network selection; torchrun sets worker WORLD_SIZE/RANK.
export XTUNER_USE_NATIVE_RMSNORM="${XTUNER_USE_NATIVE_RMSNORM:-0}"
export XTUNER_MUON_USE_TRITON="${XTUNER_MUON_USE_TRITON:-0}"
export XTUNER_USE_CUTLASS_GROUP_GEMM="${XTUNER_USE_CUTLASS_GROUP_GEMM:-0}"
export XTUNER_DETERMINISTIC=false CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_ALLOC_CONF=expandable_segments:False
# The external data config owns pretraining masks and OBFD input.
exec torchrun --nnodes="$NODE_COUNT" --nproc-per-node="$PROC_PER_NODE" \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    -m examples.v1.ncp_d32_gr.gr_worker --config="${D48_CONFIG_PATH:-$script_dir/config.py}"
