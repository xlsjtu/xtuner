#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/env.sh"
: "${JOB_NAME:?Set a unique RJob name}" "${WORK_DIR:?Set a shared output directory}"
NAMESPACE="${NAMESPACE:-ailab-llmarchitecture}"
CHARGED_GROUP="${CHARGED_GROUP:-llmarchitecture_gpu_pool}"
NUM_NODES="${NUM_NODES:-32}"
PROC_PER_NODE="${PROC_PER_NODE:-8}"
DRY_RUN="${DRY_RUN:-true}"
if [[ "$LONGCAT_NGRAM" != 1 ]]; then
    echo 'This optimizer comparison requires LONGCAT_NGRAM=1' >&2; exit 2
fi
if [[ "$OPTIMIZER" != adamw && "$OPTIMIZER" != muon ]]; then
    echo 'OPTIMIZER must be adamw or muon' >&2; exit 2
fi
if [[ "$DRY_RUN" != true && "$DRY_RUN" != false ]]; then
    echo 'DRY_RUN must be true or false' >&2; exit 2
fi
if [[ "$NAMESPACE" != ailab-llmarchitecture || "$CHARGED_GROUP" != llmarchitecture_gpu_pool ]]; then
    echo 'This launcher targets the architecture Holder pool' >&2; exit 2
fi
export KUBEBRAIN_CLUSTER_ENTRY=http://wangyixiuan-cpu.linzhouhan.ailab-llmarchitecture.svc.pjlab.local:11451
export KUBEBRAIN_NAMESPACE="$NAMESPACE" KUBEBRAIN_WORKSPACE_NAMESPACE="$NAMESPACE"
export AUTO_RESUME="${AUTO_RESUME:-$((1 - SMOKE_TEST))}"
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
if [[ "$DRY_RUN" == false ]]; then
    for path in "$DATALOADER_CONFIG" "$OFFLINE_DATA_MANIFEST"; do
        if [[ ! -r "$path" ]]; then
            echo "Required external training data file is unavailable: $path" >&2
            exit 2
        fi
    done
fi
env_args=()
for name in TRAIN_ENV TOKENIZER_PATH DATALOADER_CONFIG OFFLINE_DATA_MANIFEST \
    OPTIMIZER MUON_EXTRA_SCALE UPDATE_METRICS_INTERVAL LONGCAT_NGRAM TRAIN_TOKENS GLOBAL_BATCH_SIZE INTRA_LAYER_MICRO_BATCH WARMUP_STEPS SEQUENCE_LENGTH \
    SMOKE_RECEIPT SMOKE_WAIT_SECONDS SMOKE_TEST TOTAL_STEP CHECKPOINT_INTERVAL AUTO_RESUME RESUME_CHECKPOINT EXP_TRACKER WANDB_PROJECT \
    WANDB_ENTITY; do
    if [[ -v "$name" ]]; then env_args+=(-e "$name=${!name}"); fi
done
rjob submit \
    --name="$JOB_NAME" --metadata-name="$JOB_NAME" --namespace="$NAMESPACE" --charged-group="$CHARGED_GROUP" \
    --task-type=normal --priority="${PRIORITY:-5}" --private-machine=no \
    -P="$NUM_NODES" --gpu="$PROC_PER_NODE" --cpu="${CPUS_PER_NODE:-96}" --memory="${MEMORY_MIB:-524288}" \
    --restart-policy=never \
    --image="${IMAGE:-registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20261127_ncp_gr_sonicmoe012}" \
    --dry-run="$DRY_RUN" \
    -e "NODE_COUNT=$NUM_NODES" -e "PROC_PER_NODE=$PROC_PER_NODE" -e "WORK_DIR=$WORK_DIR" \
    -e "RUN_NAME=$JOB_NAME" -e "WANDB_NAME=$JOB_NAME" -e WANDB_MODE=offline \
    -e "XTUNER_SUBMIT_UID=$(id -u)" -e "XTUNER_SUBMIT_GID=$(id -g)" \
    -e "XTUNER_SUBMIT_GROUPS=$(id -G | tr ' ' ',')" -e "XTUNER_SUBMIT_USERNAME=$(id -un)" \
    "${env_args[@]}" "$@" -- bash "$script_dir/entrypoint.sh"
