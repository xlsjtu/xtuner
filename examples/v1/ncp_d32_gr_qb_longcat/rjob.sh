#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/env.sh"
: "${JOB_NAME:?Set a unique RJob name}" "${WORK_DIR:?Set a shared output directory on GPFS1}"
NAMESPACE="${NAMESPACE:-ailab-llmarchitecture}"
CHARGED_GROUP="${CHARGED_GROUP:-llmarchitecture_gpu_pool}"
NUM_NODES="${NUM_NODES:-32}"
PROC_PER_NODE="${PROC_PER_NODE:-8}"
DRY_RUN="${DRY_RUN:-true}"
if [[ "$DRY_RUN" != true && "$DRY_RUN" != false ]]; then
    echo 'DRY_RUN must be true or false' >&2; exit 2
fi
if [[ "$WORK_DIR" != /* ]]; then
    echo 'WORK_DIR must be an absolute shared output path' >&2; exit 2
fi
if (( NUM_NODES * PROC_PER_NODE != 256 )); then
    echo 'This recipe requires 256 GPUs' >&2; exit 2
fi
export KUBEBRAIN_CLUSTER_ENTRY=http://wangyixiuan-cpu.linzhouhan.ailab-llmarchitecture.svc.pjlab.local:11451
export KUBEBRAIN_NAMESPACE="$NAMESPACE" KUBEBRAIN_WORKSPACE_NAMESPACE="$NAMESPACE"
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy

# Forward only recipe settings; additional worker overrides use explicit -e.
env_args=()
for name in TRAIN_ENV DATA_DIR TOKENIZER_PATH TOKENIZER_PROVENANCE INTRA_LAYER_MICRO_BATCH \
    NCP_GR_HSDP_SIZE NCP_GR_PACK_LM_HEAD NCP_GR_COMPILE_ROUTE TOTAL_STEP EVAL_INTERVAL \
    CHECKPOINT_INTERVAL AUTO_RESUME RESUME_CHECKPOINT EXP_TRACKER WANDB_PROJECT WANDB_ENTITY \
    NCCL_IB_DISABLE NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_HCA NCCL_DEBUG \
    TORCH_NCCL_ASYNC_ERROR_HANDLING XTUNER_USE_NATIVE_RMSNORM XTUNER_MUON_USE_TRITON \
    XTUNER_USE_CUTLASS_GROUP_GEMM XTUNER_DETERMINISTIC CUBLAS_WORKSPACE_CONFIG \
    CUDA_DEVICE_MAX_CONNECTIONS PYTORCH_ALLOC_CONF; do
    if [[ -v "$name" ]]; then env_args+=(-e "$name=${!name}"); fi
done
rjob submit \
    --name="$JOB_NAME" --namespace="$NAMESPACE" --charged-group="$CHARGED_GROUP" \
    --task-type=normal --priority="${PRIORITY:-5}" --private-machine=no \
    -P="$NUM_NODES" --gpu="$PROC_PER_NODE" --cpu="${CPUS_PER_NODE:-96}" --memory="${MEMORY_MIB:-524288}" \
    --restart-policy=never --auto-delete-duration=168h \
    --image="${IMAGE:-registry.h.pjlab.org.cn/ailab/ml-base:22.04-pjlab-20260323}" \
    --dry-run="$DRY_RUN" \
    -e "NODE_COUNT=$NUM_NODES" -e "PROC_PER_NODE=$PROC_PER_NODE" -e "WORK_DIR=$WORK_DIR" \
    -e "WANDB_NAME=$JOB_NAME" -e WANDB_MODE=offline \
    -e "XTUNER_SUBMIT_UID=$(id -u)" -e "XTUNER_SUBMIT_GID=$(id -g)" \
    -e "XTUNER_SUBMIT_GROUPS=$(id -G | tr ' ' ',')" -e "XTUNER_SUBMIT_USERNAME=$(id -un)" \
    "${env_args[@]}" "$@" -- bash "$script_dir/entrypoint.sh"
