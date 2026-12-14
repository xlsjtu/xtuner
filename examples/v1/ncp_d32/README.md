# NCP d32: E8/P16/D8 on A276B

This recipe uses the native NCP model, Muon and Trainer APIs, following
`../vanilla_d16` and `../vanilla_d32`. It composes the
`model_config("d32", kda=True)` backbone with `ConceptLMQwen35MoEConfig` for the
three towers. The model has 774 parameter tensors totaling 15,064,680,193 parameters.

## Recipe

The 32 layers split into encoder 8, predictor 16 and decoder 8. Each tower
restarts the three-KDA/one-full-attention schedule. Width is 2048, vocabulary
248320, routed experts 128 Top-8, shared experts 1 and expert width 512.
Full attention has 16 Q/2 KV heads of dimension 256; grouped KDA has 16 K/32 V
heads of dimension 128. Backbone, QK and KDA output norms are zero-centered.
Mean pooling compresses four tokens per concept, with 32 codebooks of size 128,
commitment 0.25, shifted features, raw-logit decoding and detached HLM targets.
VQ and HLM weights are both 1.0. Local softmax balancing is 0.001, with no
router z-loss. LM logits z-loss is 1e-5 and CE uses 16,384-token chunks.

Muon uses EMA momentum 0.95, Nesterov, five FP16 polar-express iterations,
FP32 update scaling, NS epsilon 1e-7 and RMS scaling factor 0.2. All peak LRs
are 5e-4; AdamW betas are (0.9, 0.95), epsilon 1e-8. Routers, shared gates and
KDA convolutions use AdamW and decay 0.1. Zero-centered stored gamma decays
0.1; embeddings, LM head, ordinary norm gains and biases have zero decay.
Codebooks use AdamW with decay 0.1. All-gradient clipping is 1.0.

The prepared A276 stream has 276,229,822,392 real training targets. Its padded
33,720,320 source blocks each contain 8193 tokens, becoming 8192 inputs/targets
before shard-tail and global-batch padding masks. GBS2048 gives 16,465 updates
and a nominal 16,777,216 input tokens/update. The config checks the preparation
identity and reuses `../vanilla_d32/data.py` for tail masks and tokenizer backend
verification. Full heldout evaluation covers 450,076,344 targets every 1000
updates and at completion.

Defaults are DP128, ILMB1, TP/EP/SP1, BF16 parameters/reductions, no reshard,
no-sync enabled, no recomputation/offload/compile, seed 1234. Warmup is 1600
updates. The current backbone's FP32 exceptions for KDA are inherited. The cosine
horizon is 16,465, floor LR 1e-4. Short tests keep that schedule.
`WORLD_SIZE * INTRA_LAYER_MICRO_BATCH` must divide 2048.

## Launch

`rjob.sh` follows the `vanilla_d16` organization and mounts only the data/source
and tokenizer volumes. Deployment inputs can be overridden with explicit worker
`-e KEY=value` arguments. The shared data/tokenizer defaults live in
`entrypoint.sh`. Use a unique job name/output directory for each fresh run.

```bash
DRY_RUN=true JOB_NAME=ncp-d32-pretrain bash examples/v1/ncp_d32/rjob.sh
JOB_NAME=ncp-d32-pretrain bash examples/v1/ncp_d32/rjob.sh
```

The default output is
`/mnt/shared-storage-user/linzhouhan/jyhuang/runs/ncp_d32/<JOB_NAME>`.
Override it with `WORK_DIR=/absolute/path` on the submitter. Direct launches use
`bash examples/v1/ncp_d32/entrypoint.sh`; multiple nodes must provide
`NODE_COUNT`, `NODE_RANK` and `MASTER_ADDR`.

Fresh runs default to `AUTO_RESUME=0`. Use `-e AUTO_RESUME=1` to retry this
recipe in the same output directory, or `-e RESUME_CHECKPOINT=/path/to/ckpt`
for an explicit checkpoint from the same recipe. Native recording saves
source/config/Git/environment artifacts and DCP checkpoints every 7000 updates
and at completion. HF export/generation is unsupported; `hf_interval=None`
keeps native DCP saving.

## Metrics

All scalars use the native Trainer writer. `EXP_TRACKER=jsonl` is the default;
set `-e EXP_TRACKER=tensorboard` or `-e EXP_TRACKER=both` for TensorBoard or
TensorBoard plus JSONL. W&B mirrors that same scalar stream on rank zero and
defaults to offline. Set `-e WANDB_MODE=disabled` to retain only local writers.

The native stream includes loss components (CE, logits z-loss, balancing,
NCP LM/VQ/HLM), LR, gradient norm, throughput, memory, timing and heldout CE.
`InternalMetricsConfig` additionally samples zero-centered norm gains (A) and
parameter/gradient statistics (B) on the first, last and every 100th update,
using real training steps. NCP currently supports these A/B groups; its token
and concept towers require separate masks before activation groups can be used.

```bash
JOB_NAME=ncp-d32-pretrain bash examples/v1/ncp_d32/rjob.sh -e EXP_TRACKER=both
```

Stage the optional W&B SDK before submission if the image lacks it, for example
`rjob.sh -e PYTHONPATH=/path/to/wandb-packages`. The entrypoint prepends this
checkout. Sync offline W&B segments from an authenticated host after training.
