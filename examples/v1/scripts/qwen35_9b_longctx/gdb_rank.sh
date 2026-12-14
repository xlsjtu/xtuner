#!/usr/bin/env bash
# torchrun --no-python helper: run selected local ranks under gdb, others directly.
set -u
case ",${NCP_GDB_LOCAL_RANKS:-}," in
  *",${LOCAL_RANK:-},"*) selected=1 ;;
  *) selected=0 ;;
esac
if [ "$selected" = 1 ] && command -v gdb >/dev/null 2>&1; then
  echo "NCP_GDB rank=${RANK:-?} local_rank=${LOCAL_RANK:-?} pid=$$ gdb=$(command -v gdb)"
  exec gdb -q -batch \
    -ex 'set pagination off' \
    -ex 'set confirm off' \
    -ex 'handle SIGTERM nostop noprint pass' \
    -ex 'handle SIGINT nostop noprint pass' \
    -ex run \
    -ex 'bt 80' \
    -ex 'thread apply all bt 30' \
    -ex 'info sharedlibrary' \
    --args "$@"
fi
if [ "$selected" = 1 ]; then echo "NCP_GDB requested but gdb is unavailable; running normally"; fi
exec "$@"
