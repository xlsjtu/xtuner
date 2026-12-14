#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SMOKE_TEST=1 OPTIMIZER=adamw LONGCAT_NGRAM=1 NUM_NODES=2 PROC_PER_NODE=8
export INTRA_LAYER_MICRO_BATCH="${INTRA_LAYER_MICRO_BATCH:-1}"
export GLOBAL_BATCH_SIZE=$((16 * INTRA_LAYER_MICRO_BATCH)) TOTAL_STEP="${TOTAL_STEP:-3}"
exec bash "$script_dir/rjob.sh" "$@"
