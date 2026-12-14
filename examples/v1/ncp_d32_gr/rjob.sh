#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 0: NCP-GR without LongCat; 1: original LongCat sqrt(D) with n-gram metrics.
LONGCAT_NGRAM="${LONGCAT_NGRAM:-0}"
if [[ "$LONGCAT_NGRAM" != 0 && "$LONGCAT_NGRAM" != 1 ]]; then
    echo "LONGCAT_NGRAM must be 0 or 1" >&2
    exit 2
fi

: "${JOB_NAME:?Set a unique RJob name}"
: "${WORK_DIR:?Set a fresh shared output directory}"
export KUBEBRAIN_CLUSTER_ENTRY=https://h.pjlab.org.cn
export KUBEBRAIN_NAMESPACE=ailab-llmshare KUBEBRAIN_WORKSPACE_NAMESPACE=ailab-llmshare
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
NAMESPACE="${NAMESPACE:-ailab-llmshare}"
CHARGED_GROUP="${CHARGED_GROUP:-llmshare_temp}"
NUM_NODES="${NUM_NODES:-16}"
PROC_PER_NODE="${PROC_PER_NODE:-8}"
CPUS_PER_NODE="${CPUS_PER_NODE:-64}"
MEMORY_MIB="${MEMORY_MIB:-524288}"
PRIORITY="${PRIORITY:-9}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20261105_76e7051}"
DRY_RUN="${DRY_RUN:-false}"

# Pass worker overrides explicitly, e.g. rjob.sh -e EXP_TRACKER=both.
rjob submit \
    --name="$JOB_NAME" \
    --namespace="$NAMESPACE" \
    --charged-group="$CHARGED_GROUP" \
    --task-type=normal \
    --priority="$PRIORITY" \
    --private-machine=group \
    -P="$NUM_NODES" --gpu="$PROC_PER_NODE" --cpu="$CPUS_PER_NODE" --memory="$MEMORY_MIB" \
    --gang-start=true \
    --restart-policy=never \
    --image="$IMAGE" \
    --host-network=true \
    --custom-resources rdma/mlnx_shared=8 \
    --custom-resources mellanox.com/mlnx_rdma=1 \
    --share-host-shm=True \
    --use-file-store=False \
    --mount=gpfs://gpfs1/linzhouhan:/mnt/shared-storage-user/linzhouhan \
    --mount=gpfs://gpfs2/plm-gpfs:/mnt/shared-storage-gpfs2/plm-gpfs \
    --dry-run="$DRY_RUN" \
    -e DISTRIBUTED_JOB=true \
    -e "NODE_COUNT=$NUM_NODES" \
    -e "PROC_PER_NODE=$PROC_PER_NODE" \
    -e "WORK_DIR=$WORK_DIR" \
    -e "LONGCAT_NGRAM=$LONGCAT_NGRAM" \
    -e "WANDB_NAME=$JOB_NAME" -e WANDB_MODE=offline \
    -e TRAIN_ENV=/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/miniconda3/envs/xtuner-ncp \
    -e "XTUNER_SUBMIT_UID=$(id -u)" -e "XTUNER_SUBMIT_GID=$(id -g)" \
    -e "XTUNER_SUBMIT_GROUPS=$(id -G | tr ' ' ',')" -e "XTUNER_SUBMIT_USERNAME=$(id -un)" \
    "$@" \
    -- bash "$SCRIPT_DIR/entrypoint.sh"
