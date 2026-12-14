"""Bound compiler thread pools to a rank's share of the replica CPUs before importing Torch."""

import os
import runpy


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    size = int(os.environ["LOCAL_WORLD_SIZE"])
    cap = int(os.environ.get("NCP_CPUS_PER_RANK", "6"))
    if not 0 <= rank < size or cap < 1:
        raise ValueError("Invalid local rank, local world size, or CPU cap")
    allowed = sorted(os.sched_getaffinity(0))
    selected = allowed[rank::size][:cap] or [allowed[rank % len(allowed)]]
    os.sched_setaffinity(0, selected)
    print(f"NCP GR rank {os.environ['RANK']} uses CPUs {selected}", flush=True)
    if os.environ.get("NCP_SERIAL_CUTLASS_MLIR") == "1":
        # CUTLASS DSL 4.4.2 explicitly enables its MLIR pool even when MLIR_DISABLE_MULTITHREADING=1.
        from cutlass._mlir import ir

        set_threading = ir.Context.enable_multithreading

        def set_serial_compilation(context, enabled):
            return set_threading(context, False)

        ir.Context.enable_multithreading = set_serial_compilation
    runpy.run_module("xtuner.v1.train.cli.sft", run_name="__main__", alter_sys=True)
