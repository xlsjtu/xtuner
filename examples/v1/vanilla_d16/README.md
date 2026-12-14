# Vanilla d16: 150B-token two-stage recipe

This recipe adapts the configuration of jyhuang's November 4/5 vanilla d16
experiment using the current native model, Trainer and Muon APIs. The original
baseline is commit `e558d9edb43bdce50af7589d59509b0734d83d19`; the continuation is
`54214975377fa6b8de4c6417d86391eca95d7b0d`, run
`q35moe-vanilla-r28k-z1e5-share64-20261105-42ccd10d`.
The frozen source and logged shapes/metrics are recorded in
`tests/examples/fixtures/vanilla_d16_54214975.json`.

## Architecture and arithmetic

16 layers, width 1024, vocabulary 248320, untied embeddings/head, 128 routed
experts Top-8, and one gated shared expert; expert width 256. Each four-layer group
has three grouped-KDA layers (8 Q/K heads, 16 V heads, head dimension 128), then full attention
(8 Q heads, 1 KV head, head dimension 256). Backbone and QK norms are zero-centered; KDA output
normalization has ordinary gain. Local softmax balancing uses coefficient 0.001;
there is no router z-loss. `share64` refers to 64 GPUs, not 64 shared experts.

The model reuses `model_config("d16", kda=True)` and pins the archived KDA norm
and FSDP precision policy: `A_log` stays FP32; `dt_bias` and `o_norm.weight` use
BF16 during forward. Current general model defaults retain `dt_bias` in FP32. It has 339 parameter tensors totaling **2,266,968,768** parameters:
145,424,384 regular Muon, 1,610,612,736 routed-expert Muon, 510,931,648 AdamW.
The current recipe moves 2,097,152 router parameters from Muon to AdamW.

Muon now uses classical momentum 0.95 with Nesterov, BF16 quintic NS, and existing
update scaling. The archived baseline used momentum 0.9 without Nesterov; these
new defaults intentionally change its optimizer trajectory. Use the archived
source/config snapshot for exact baseline reproduction. Moving routers to AdamW
changes optimizer state/group layouts; old Muon-router optimizer checkpoints are
not compatible with this recipe. Resume historical runs from their saved source
and config instead of silently converting optimizer history.

All group peak LRs are 0.001. Zero-centered RMSNorm gamma uses AdamW with decay
0.1. Embeddings/head, ordinary KDA output gains, and other 1D parameters retain
zero decay. Routers, shared gates
and KDA convolutions use AdamW with decay 0.1. All-gradient clipping is 1.0.
The launcher preserves native RMSNorm and non-Triton Muon from the saved run.

## Two stages

| Setting | pretrain | zloss |
| --- | --- | --- |
| GPUs | 32 (4x8) | 64 (8x8) |
| Update interval | 1..28000 | 28001..35763 |
| Global batch / ILMB | 512 / 8 | 512 / 8 |
| Independent contexts per rank | 16 | 8 |
| Layer groups per rank | 2 | 1 |
| LM logits z-loss coefficient | 0 | 1e-5 |
| Target tokens in stage | 117,440,512,000 | 32,560,381,952 |

Every update consumes 512 * 8192 = 4,194,304 targets from 8193-token source blocks.
These are independent contexts grouped by native ILMB; they are not physically
concatenated into a larger router-balancing context. Total target tokens are
150,000,893,952. Both stages use seed 1234, SonicMoE general routing, EP/TP/SP 1,
BF16 parameter/reduction dtypes, reshard and no-sync enabled, no recomputation.

Both stages retain warmup 2000, cosine horizon 35763, peak 0.001, floor 0.0001 and
`initial_step=0`. Stopping stage one at 28000 does not shorten the decay horizon.
After 28000 completed updates the next-update LR is 0.00021238107887797938; the
archived recursive scheduler recorded 0.00021238107887800372 (difference 2.4e-17).

## Launch

The RJob defaults use `ailab-llmshare / llmshare_gpu`, the November image,
and speedtest-style storage/RDMA options. Only the two required volumes are
mounted: `linzhouhan` for data/source/output and `plm-gpfs` for the tokenizer.
The unused `llmrazor-share` volume requires separate access and is omitted.
Data and tokenizer defaults are
in `entrypoint.sh`: public `olmo-500B-qwen35-tokenized`, shared Qwen3.5 tokenizer,
and the verified producer identity from `../scaling_ladder`. Model/training
settings stay in Python; worker overrides are explicit `-e KEY=value` arguments.
Use `DRY_RUN=true` on either command to preview it without submitting.

```bash
JOB_NAME=vanilla-d16-pretrain bash examples/v1/vanilla_d16/rjob.sh

JOB_NAME=vanilla-d16-zloss NUM_NODES=8 bash examples/v1/vanilla_d16/rjob.sh \
  -e STAGE=zloss \
  -e RESUME_CHECKPOINT=/path/to/current-code/pretrain/checkpoints/ckpt-step-28000
```

Use the actual step 28000 checkpoint path emitted by stage one. Its config must
match this recipe; legacy source-branch optimizer/scheduler checkpoint migration
is not implemented. The source checkpoint used a different scheduler state
format and omitted RNG records. New stage-one checkpoints save all native state.

Give the stages separate job names/output directories. `AUTO_RESUME=1` is the
default for retries within a stage. The explicit stage transition restores model,
optimizer, scheduler and data progress, but starts new RNG streams because
DP32 and DP64 have different rank topologies. Native auto-resume restores RNG
on subsequent retries within stage two. This does not claim a bitwise replay
across the topology change or across the historical/current implementations.

For an 8-GPU smoke, set `NUM_NODES=1` and pass `-e BRANCH_STEP=2` to stage one;
then run stage two with `-e BRANCH_STEP=2 -e TOTAL_STEP=4` and its new checkpoint.
The schedule horizon stays 35763. A smoke checks real kernels, saving and resume;
it cannot establish convergence or historical loss-curve parity.

Native recording saves source/config/Git/environment artifacts and checkpoints.
W&B defaults to offline with resolved configs and per-parameter gradient norms
sampled every 100 updates. The November image requires the optional W&B SDK
to be staged before submission. Use a preinstalled package directory with
`rjob.sh -e PYTHONPATH=/path/to/wandb-packages`; the entrypoint prepends this
checkout automatically. Keep core training packages from the image, and do not
install dependencies inside a training job. Logs contain pure CE and LM logits z-loss separately.
Sync finished segments from an authenticated host; do not pass credentials to jobs.

## Archived comparison targets

| Metric | Baseline update 28000 | Resumed update 28001 | Final update 35763 | Last 1000 resumed updates mean |
| --- | --- | --- | --- | --- |
| Pure CE | 2.08498216 | 2.06508279 | 1.98097849 | 1.99922614633 |
| LM loss including z-loss | 2.08498216 | 2.12461448 | 1.98252308 | 2.00080469079 |
| Logits z-loss | 0 | 0.05953169 | 0.00154459 | 0.00157854478 |
| Balancing loss | 0.01612948 | 0.01618747 | 0.01624234 | 0.01616674104 |
| Gradient norm | 0.09070756 | 0.48468333 | 0.07491294 | 0.06799179227 |

These are reference measurements, not results from the new run. Numerical config,
parameter counts and schedule alignment are checked separately from runtime
qualification and training-curve alignment.
