# Qwen3.5 compute ladders

This folder ports the frozen vanilla GDN WSD/cosine and grouped-KDA NCP cosine ladders from jyhuang's source tree at `9892ab2e62f7a40a150b32433435dbe601d04eeb`. Config files own the model and equations; the entrypoint only launches the native trainer. Existing model, attention, expert, optimizer, and evaluation modules are reused.

The reference inputs are the source WSD `runs.csv`, cosine `runs_reduced_20.csv`, and NCP `runs.csv` plus native JSON files. The NCP native manifests were frozen at `58d3ea20` on October 30. Their routers used Muon with zero decay. Current recipes intentionally use AdamW routers while preserving the source decay values. Archived manifests remain unchanged as historical evidence.

| Setting | Vanilla WSD | Vanilla cosine | NCP cosine |
| --- | --- | --- | --- |
| Model IDs | d8, d12, d16, d20, d24 | Same | ncp16_h512, ncp32_h1024, ncp48_h1536 |
| Recurrent block | GDN | GDN | Grouped KDA, ordinary output norm |
| Muon momentum | EMA 0.95, Nesterov | Same | Same |
| LM-head decay | 0.1 | 0 | 0 |
| Router algorithm / decay | AdamW / 0.1 | AdamW / 0 | AdamW / 0 |
| Physical minibatch context | Concatenate sequences, retain document boundaries | Same | Independent sequences grouped by native ILMB |
| Checkpoints | Every ceil(T/10), decay-start branch point, final; retain all | Every ceil(T/10), final; retain 5 | Final only; retain 1 |
| Full heldout evaluation | ceil(k*T/10), k = 1..10 | Every ceil(T/10), final | Final only |

NCP uses chunk size 4, mean pooling, 32 codebooks of size 128, and the source VQ/HLM losses. Codebooks use AdamW with decay 0.1. All arms use EMA Muon with `ns_coeff_type="fp16_polar_express_5"` and `fp32_update_scaling=True`. Momentum 0.95 and Nesterov are the current defaults for all arms, including LongCat; the archived source used 0.9 without Nesterov. The separate `../vanilla_d32` recipe also uses these momentum settings with later KDA and all-gamma-decay settings.

Zero-centered RMSNorm gamma uses AdamW with weight decay 0.1. Ordinary GDN/KDA output gains and other 1D parameters keep their existing decay; LongCat tables keep their independent AdamW policy. The shared `../optim.py` helper selects gamma from model configuration rather than applying decay to every norm. Moving routers from Muon changes optimizer state/group layouts: use saved source/config snapshots to resume historical runs; no optimizer-state migration is implied.

## Equations and run inputs

Set `MODEL` (default `d8`), `COMPUTE_BUDGET` (default `1e19`), and `SCHEDULE` (default `cosine`). The launcher derives `WORLD_SIZE` from node count and GPUs per node. Config derives LR, global batch, physical microbatch, updates, warmup, and decay. Optional `LR`, `GLOBAL_BATCH_SIZE`, and `INTRA_LAYER_MICRO_BATCH` override their defaults with divisibility checks. `INTRA_LAYER_MICRO_BATCH` denotes the historical physical microbatch; vanilla packs it into one balancing context before native model preparation.

For compute budget C, FLOPs per token M, batch B, and sequence length 8192, `schedule.py` uses:

- c = C / 1e18; LR prior = 0.0025080894662149016 * c^(-0.12293771660489827).
- Raw batch prior = 12.29577079821253 + 39.183409830233366 * c^0.4129860615449002.
- T = ceil(C / (M * B * 8192)); actual tokens = T * B * 8192.
- WSD warmup = ceil(4096 / B), decay duration = ceil(T / 10), minus-square-root decay to 0.1 * peak LR.
- Cosine LR = 2 * prior; warmup = min(2000, max(20, round(T / 20))), with ties to even; cosine decay to 0.1 * peak LR. The NCP 7e19 point uses the source log interpolation of the neighboring winning LR values.

Historical batch and physical microbatch exceptions are explicit in `schedule.py`. Other budgets and explicit overrides define new experiments. FLOPs per token uses the source 3-times-forward convention, excluding vocabulary projections, routers, pointwise work, optimizer, communication, and recompute. Both schedules use `initial_step=1`: the first update consumes peak LR / warmup, and the final update consumes 0.1 * peak LR. Other native schedules retain their default `initial_step=0`.

## Data, launch, and monitoring

`entrypoint.sh` supplies the shared data and tokenizer defaults listed below; use explicit `-e KEY=value` worker overrides for other mounted inputs. W&B project defaults to `NCP-MoE`. `DATA_DIR` contains the original `config.json`, `summary.json`, ordered `data_args_path.txt`, indexed training shards, and `eval/heldout_100m` metadata and records. Config verifies metadata hashes and training-prefix order. Relocated manifests may point to the caller's paths while retaining the same shard identities and ordering.

`TOKENIZER_PROVENANCE` is the native version 1 tokenizer identity/settings manifest supplied by the data producer. It must describe the existing dataset tokenizer; the recipe does not generate it from an arbitrary replacement tokenizer. Training reads 8193-token blocks and shifts to 8192 model tokens. Evaluation preserves the 12,224 independent source records and verifies 100,139,008 valid targets. The d32 A276 preparation needs its separate padding-mask loader.

Run `bash examples/v1/scaling_ladder/entrypoint.sh` directly, or preview with `DRY_RUN=true bash examples/v1/scaling_ladder/rjob.sh`. The editable submission defaults use job name `scaling-ladder`, one node × 8 GPUs, 64 CPUs and 524288 MiB per node, namespace `ailab-llmarchitecture` and charged group `llmarchitecture_gpu`. Choose the topology for each ladder point explicitly. Output defaults to `work_dirs/scaling_ladder/$JOB_NAME` under this checkout; override `WORK_DIR` to choose another mounted location. The three shared storage mounts are included; pass additional mounts as ordinary script arguments. Native preview accepts `true`/`false`; replace the old `DRY_RUN=1` spelling. Direct entrypoints reject a truthy `DRY_RUN` before starting training. The image is `registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20261105_76e7051`. `CHECKPOINT_INTERVAL` may override the regular checkpoint cadence for vanilla runs; it also controls vanilla cosine evaluation cadence.

W&B is required by these experiment recipes and defaults to offline mode. Optional inputs are `WANDB_ENTITY`, `WANDB_NAME`, and `WANDB_MODE`; `WANDB_MODE=disabled` is an explicit opt-out. The native writer remains optional for other trainer users. Training diagnostics collect groups A/B every 100 updates, including per-parameter gradient norms; activation groups are omitted to limit overhead. These diagnostics are an additive monitoring choice, not a claim that historical runs collected identical metrics.

Set `AUTO_RESUME=1` for compatible native checkpoints. Each native CLI run saves resolved config and source artifacts, including the equations and their configured inputs. Sync every completed W&B segment in chronological order with `wandb sync --append <offline-run-directory>`, including the first segment. Do not sync segments for the same run ID in parallel. Credentials remain on the authenticated sync host and are not forwarded to compute jobs.

This is a configuration and data-semantics port checked against archived source manifests. Full training curves have not been reproduced, and source-branch optimizer checkpoints are not claimed to be directly compatible.

## Where settings belong

- `rjob.sh`: editable job name, namespace/group, resource counts, image, output directory and preview settings. `${NAME:-value}` uses the displayed value when no override is supplied.
- `entrypoint.sh`: shared data/tokenizer defaults and worker runtime environment. Override paths explicitly for other datasets.
- `config.py`: model, optimizer, batch, schedule, checkpoint, resume and logging defaults. Ladder equations stay in Python.

For scheduled runs, override worker settings explicitly:

```bash
DRY_RUN=true bash examples/v1/scaling_ladder/rjob.sh \
  -e DATA_DIR=/path/to/scaling-ladder-data \
  -e TOKENIZER_PATH=/path/to/tokenizer \
  -e TOKENIZER_PROVENANCE=/path/to/tokenizer-provenance.json \
  -e AUTO_RESUME=1
```

Only the output directory and process counts cross from the submitter automatically. Data/tokenizer paths, W&B settings and optional training/runtime settings use `-e KEY=value`; exporting them only in the submitter shell does not copy them into the job. Direct entrypoints still inherit ordinary exports. Quote values containing spaces and omit unspecified overrides to retain config defaults. `QUACK_COMPILE_WORKERS` and `PYTORCH_ALLOC_CONF` have no new recipe defaults. Credentials remain on the authenticated sync host.

For example, add `-e MODEL=d16 -e COMPUTE_BUDGET=5e19 -e SCHEDULE=wsd` to select a ladder point.


## Optional LongCat1x cosine ladder

Pass `-e LONGCAT=1` to select Rubin Wei's `rubin/scaling-ladder-engram` recipe
at `7135cf2bb6af6ce684d60918ea9fdbe47e6e9519`. This is a vanilla GDN cosine
ladder (`MODEL=d8/d12/d16/d20/d24`), not an NCP or WSD composition.
`longcat_schedule.py` derives the table budget from the full physical backbone
parameter count, including embeddings, head, gates, routers and norms. The 12
tables use `floor(H/12)` width; rounding may leave a few budget parameters unused.
Projections add `12*floor(H/12)*H` parameters and six times that many training
FLOPs/token. Lookup/table memory is not counted as dense projection FLOPs.

This source arm uses global batches 112/168/224/192 at compute 1e19/3e19/5e19/1e20,
not the existing reduced20 cosine batches. The d20/3e19 and d20/1e20 physical minibatch cap
is 3. The original selected rows are covered by regression tests. LR is 2x the
existing continuous prior; horizon is `ceil(C/(M*GBS*8192))`; warmup is rounded
5%, bounded 20..2000. Unselected model/budget pairs remain equation-derived runs,
not claimed historical benchmark winners.

The native LongCat module configures its FP32 tables as AdamW, 5x backbone LR,
no decay, and separate clipping. Projections follow Muon/backbone decay. All
arms use the current momentum 0.95/Nesterov policy above. The table AdamW policy
is independent of these Muon settings.

Save/evaluation occurs every `ceil(T/10)` steps with one native rotating
checkpoint. The source campaign also protected a midpoint outside Trainer;
that controller is intentionally not part of this portable recipe. Users
requiring two-point retention must arrange it explicitly; the recipe does not
claim the source campaign's external retention behavior. Existing `LONGCAT=0`
vanilla/NCP/WSD defaults remain unchanged.

## Shared storage defaults

`rjob.sh` mounts `gpfs1/llmrazor-share`, `gpfs1/linzhouhan` and `gpfs2/plm-gpfs`
at the same paths as `tzhu/speedtest`. The `linzhouhan` mount covers the shared
data and checkouts/output beneath `/mnt/shared-storage-user/linzhouhan`;
`plm-gpfs` covers the tokenizer. Checkouts or `WORK_DIR` values on another volume
need that volume's mount as well.

| Worker setting | Default |
| --- | --- |
| `DATA_DIR` | `/mnt/shared-storage-user/linzhouhan/public_data/olmo-500B-qwen35-tokenized` |
| `TOKENIZER_PATH` | `/mnt/shared-storage-gpfs2/plm-gpfs/public_data_model/data/dolma3_mix-150B-1025/megatron_qwen35_8192/tokenizer/Qwen3.5-0.8B-Base` |
| `TOKENIZER_PROVENANCE` | `examples/v1/scaling_ladder/tokenizer_provenance.json` in this checkout |

The fixed tokenizer identity and its producer evidence are documented in the
[ladder recipe](../scaling_ladder/README.md#tokenizer-identity). If replacing the
dataset/tokenizer, also provide that dataset's producer identity with
`-e TOKENIZER_PROVENANCE=/path/to/producer-identity.json`. Shared inputs are read
without modifying their data or metadata.

## Tokenizer identity

`tokenizer_provenance.json` is a fixed, portable normalization of the public
producer's tokenizer record, reused by all four recipes. It is not generated
from a consumer tokenizer during startup. The OLMo preparation archives the
backend in `tokenizer/hf_backend.json` and pins tokenizer asset hashes in
`provenance/original_tokenized_metadata/config.json`. Those assets match the
shared tokenizer byte for byte. The archived backend's parsed JSON equals the
reconstructed backend; serialization with transformers 5.14.1 / tokenizers
0.22.2 yields SHA256 `ffb7a28b27dabcc333662fd3e0b0005d9e79a1c22e31453ab5a3017fbd5f25c0`.
The A276 preparation independently records that same SHA256 in
`tokenizer_backend_provenance.json`. Special-token and padding settings match
the archived tokenizer assets. The generic indexed loader used by NCP, the ladder and the 48-layer recipe
validates both backend and settings. D32 retains its prepared-data loader
contract, which checks the recorded backend hash.
