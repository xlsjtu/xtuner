#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPTIMIZER=adamw LONGCAT_NGRAM=1
exec bash "$script_dir/rjob.sh" "$@"
