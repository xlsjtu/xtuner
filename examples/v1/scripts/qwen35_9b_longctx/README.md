# NCP Qwen3.5-9B Long-Context SFT (64K → 256K)

Two-stage supervised fine-tuning recipe for NCP Qwen3.5-9B with a 256K-token
context window, on the xtuner v1 training stack (FSDP2 + sequence parallel,
Muon optimizer, `torch.compile`).

## Recipe overview

| Stage | Sequence length | Parallel layout | Description |
|---|---|---|---|
| 1 | 64K | SP8, single 8-GPU node | Mid-length adaptation from the base checkpoint |
| 2 | 256K | SP16, 2× 8-GPU nodes | Full-window long-context SFT |

Measured on 16× H200 (2 nodes, 256K/SP16, compile on, 200-step run):

| Metric | Value |
|---|---|
| Steady step time | ~3.6 s (262144-token global batch) |
| Throughput | ~4500 tokens/s/GPU |
| Peak memory | ~73 GB/GPU |
| Zero crashes / loss parity | 200/200 steps; loss trajectory matches the reference run bit-for-bit at smoke length |

## Requirements

- 8× GPUs per node (H100/H200-class, ≥80 GB). Stage 2 needs two nodes.
- Python 3.10+, PyTorch 2.9+cu128, Triton 3.5.x
- `flash-linear-attention==0.5.2` and `tilelang==0.1.11` (see `pyproject.toml`).
  The gated-delta-net backward runs through the tilelang backend on
  Hopper-class GPUs; both packages are required.
- A base HF checkpoint of the NCP Qwen3.5-9B model (dense concept layout).
- Packed long-context data (see below).

## Data format

The trainers consume an offline **packed** dataset produced by the NCP packing
pipeline. Each stage takes its own dataset root:

- `manifest.json` — file list with per-file row counts; the manifest sha256 is
  recorded by the training guard and by any compile-warmup plan.
- packed sequence rows of exactly the stage's token budget (65536 for stage 1,
  262144 for stage 2), one `cu_seqlens` boundary list per row.

## Environment variables (required)

| Variable | Meaning |
|---|---|
| `INIT_CHECKPOINT` | Base HF checkpoint directory for the current stage |
| `DATA_ROOT` | Root containing `64k-*/` and `256k-*/` packed datasets |
| `STAGE1_DATA` / `STAGE2_DATA` | Absolute packed-dataset dirs (override `DATA_ROOT` composition) |
| `WORK_DIR` | Output directory (checkpoints, logs, HF exports) |
| `NCP_MODEL_PATH` | HF config dir describing the model to build |
| `NCP_PACK_PATH` | Packed dataset dir for the *other* stage (loaded to validate both-stage padding) |
| `RUN_ID`, `MASTER_ADDR`, `NNODES`, `NODE_RANK`, `RUN_MASTER_PORT` | Multi-node rendezvous |

Useful optional switches:

| Variable | Default | Meaning |
|---|---|---|
| `NCP_MODEL_COMPILE` | `true` | `torch.compile` the training graph |
| `NCP_SKIP_MOEBLOCK_COMPILE` | `1` | Keep MoEBlock forward out of the compile graph. Recommended: on Hopper + Triton ≥3.4 the MoEBlock fullgraph backward recompile has been observed to crash the process (native SIGSEGV, probabilistic); skipping it is the stable configuration used for all reference runs |
| `RECOMPUTE_RATIO` | `1.0` | Fraction of layers under activation checkpointing. `1.0` ≈ 73 GB/GPU at 256K; `0.5` trades +26 GB for ~6% faster steps |
| `XTUNER_STAGE2_COMPILE_WARMUP` | `1` | Pre-compile with an independent dataset before training (see below) |
| `XTUNER_STAGE2_COMPILE_WARMUP_PLAN` | — | Warmup plan JSON (rows of the *independent* warmup dataset). If unset or the plan's dataset manifest does not match, warmup is skipped with a warning |
| `XTUNER_GDN_FWD_H_BLOCKLIST` | `64,2,3;64,2,4` | Autotune candidates excluded for the GDN `fwd_h` kernels. Measured pathological configurations on H200 (up to 4.6× slower than the best candidate); set `off` to disable |

## Launching

Single node, stage 1:

```bash
export INIT_CHECKPOINT=/path/to/base-hf
export DATA_ROOT=/path/to/packed
export WORK_DIR=/path/to/outputs
RUN_ID=stage1 NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 RUN_MASTER_PORT=29531 \
  bash examples/v1/scripts/qwen35_9b_longctx/worker.sh
```

Two nodes, stage 2 (run on each node with its own `NODE_RANK`):

```bash
export NCP_STAGES=2 STAGE2_SP_SIZE=16 STAGE2_GLOBAL_BATCH_SIZE=1
export GLOBAL_BATCH_TOKENS=262144
RUN_ID=stage2 NNODES=2 NODE_RANK=$RANK MASTER_ADDR=$RANK0_IP RUN_MASTER_PORT=29531 \
  bash examples/v1/scripts/qwen35_9b_longctx/worker.sh
```

### Compile warmup

With `XTUNER_STAGE2_COMPILE_WARMUP=1` the trainer first replays a small plan
(two to four rows of an **independent** packed dataset) through the real
forward/backward to populate kernel and graph caches — without advancing the
optimizer, scheduler, step counter, or leaving gradients (all asserted after
the warmup). Benefits measured on 16× H200: first-step stall 272 s → 6 s,
200-step training wall time −30%, and recompile-window NCCL watchdog
timeouts disappear. Generate a plan for your own warmup dataset by recording
its `manifest_sha256`, `rows`, `repetitions`, `sequence_length` and `sp_size`
in a JSON of the `ncp_compile_warmup_v1` schema; if the plan's dataset
changes, training still starts — warmup simply degrades to a logged warning.

### Training guard

`training_guard.py` records the recipe (stage, horizon, knobs) next to
`WORK_DIR` and refuses to reuse an output directory whose recorded recipe
differs from the current one. This prevents silently mixing configurations;
move or clean the directory when you intentionally change the recipe.

## Configuration

`examples/v1/config/ncp_qwen35_v3_muon_self475k_s1s2.py` builds both stages
from the environment (Mu onSwitch optimizer, sequence-parallel concept
attention, YaRN-free full-window layout). `SEQUENCE_LENGTH` selects the stage
(65536 → stage 1, 262144 → stage 2); most knobs listed above are read there.

## Tests

The module-level tests used for this recipe's validation:

```bash
pytest tests/module/attention/test_concept_qwen35_gated_deltanet.py \
       tests/loss/test_ncp_concept_loss.py \
       tests/ops/test_qwen35_mla_attention.py \
       tests/utils/test_qwen35_compile_warmup_launcher.py -q
```

`test_concept_qwen35_gated_deltanet.py` covers the gated-delta-net module
end-to-end (fused checkpoint layout, gradients for all inputs, numeric
consistency), with the backward path running through the tilelang backend on
Hopper GPUs.

## Validation reference

The delivery branch was validated in a clean environment (pip-installed
`flash-linear-attention==0.5.2` + `tilelang==0.1.11`, H200):

- Full-tree compile: 1371/1371 Python files
- NCP import chain: 18/18 modules
- GDN forward+backward numeric sanity (tilelang backend): pass
- Module tests: 50/50 (GDN gated-delta-net incl. gradients/checkpoint layout,
  NCP concept loss, MLA attention, compile-warmup launcher, balanced sampler,
  training-storage guards)
- End-to-end (16x H200, 256K/SP16, 200 steps): zero crashes, loss trajectory
  bit-matched to the reference configuration, steady 3.6 s/step, 73 GB peak.
