#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# Edit these example settings or override them in the submitter shell.
JOB_NAME="${JOB_NAME:-vanilla-d16-pretrain}"
NAMESPACE="${NAMESPACE:-ailab-llmshare}"
CHARGED_GROUP="${CHARGED_GROUP:-llmshare_gpu}"
NUM_NODES="${NUM_NODES:-4}"
PROC_PER_NODE="${PROC_PER_NODE:-8}"
CPUS_PER_NODE="${CPUS_PER_NODE:-64}"
MEMORY_MIB="${MEMORY_MIB:-524288}"
PRIORITY="${PRIORITY:-5}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20261105_76e7051}"
WORK_DIR="${WORK_DIR:-$SOURCE_ROOT/work_dirs/vanilla_d16/$JOB_NAME}"
DRY_RUN="${DRY_RUN:-false}"

# Mount the dataset/source volume and tokenizer volume; edit for another deployment.
# Pass worker overrides explicitly, e.g. rjob.sh -e AUTO_RESUME=1.
rjob submit \
    --name="$JOB_NAME" \
    --namespace="$NAMESPACE" \
    --charged-group="$CHARGED_GROUP" \
    --task-type=normal \
    --priority="$PRIORITY" \
    --private-machine=group \
    -P="$NUM_NODES" --gpu="$PROC_PER_NODE" --cpu="$CPUS_PER_NODE" --memory="$MEMORY_MIB" \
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
    "$@" \
    -- bash "$SCRIPT_DIR/entrypoint.sh"
