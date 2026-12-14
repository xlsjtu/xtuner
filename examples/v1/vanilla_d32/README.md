# Vanilla d32 KDA MoE

This portable recipe ports the training settings of W&B run `2ea38616857f5955`, whose saved source was jyhuang's `9892ab2e62f7a40a150b32433435dbe601d04eeb`. The source snapshot differed only in W&B bridge metadata. Original implementation credit belongs to that commit; the recipe reuses XTuner's native model, scheduler, trainer, metrics, and W&B writer.

The model has 32 layers, width 2048, 128 experts with top-8 routing and one shared expert, and a repeated three-KDA/one-full-attention layout. All 105 RMSNorm weights use zero-centered gamma with decay 0.1. Muon uses EMA momentum 0.95/Nesterov, `ns_coeff_type="fp16_polar_express_5"`, `fp32_update_scaling=True`, and LR 5e-4. AdamW, embedding, and LM-head LRs are explicitly 5e-4. Embedding, head, and ordinary 1D parameters have no decay; routed routers, shared gates, and KDA convolutions use AdamW with decay 0.1.

Native cosine starts at zero, warms up for 1600 updates, and reaches a 1e-4 floor at horizon 16465. Global batch 2048 times 8192 model tokens gives 16,777,216 nominal targets per update. The reference topology is DP 256 and ILMB 1, with eight gradient accumulation steps. Changing topology can change numerical rounding.

| Setting | Earlier run 0ecf82fd5b7dc3f0 | Target run 2ea38616857f5955 |
| --- | --- | --- |
| Saved source | 6033cc9c | 9892ab2e plus W&B metadata patch |
| KDA output norm | Ordinary gain | Zero-centered gamma |
| Zero-centered gamma decay | Ordinary 1D treatment | 0.1 for all 105 RMSNorm weights |
| Diagnostics | Earlier collection behavior | Training-only sampling every 100 updates |
| Muon momentum | EMA 0.95, Nesterov | Same |

Missing subclass fields in the older resolved JSON are a serialization defect; its saved source supplies the reliable comparison. This table describes verified configuration differences, not a reproduction of either training curve.

## Data and launch

`entrypoint.sh` supplies the shared data and tokenizer defaults listed below; use explicit `-e KEY=value` worker overrides for other mounted inputs. The entrypoint defaults to W&B project `NCP-MoE` and eight local processes for a direct one-node launch. `DATA_DIR` must hold the original `ready.json`, `train_full/prefixes.txt`, `validation_450M/prefixes.txt`, shard `.idx`/`.bin` files, and `.json` sidecars. The ready identity and existing tokenizer backend SHA are checked. Sidecar target counts mask shard tails and padding; plain indexed loading changes the objective. The shared defaults are explicit; no runtime provenance generation is performed. The original backend was serialized with transformers 5.14.1 and tokenizers 0.22.2; the supplied tokenizer must reconstruct the recorded backend hash.

The editable `rjob.sh` defaults use job name `vanilla-d32`, 32 nodes × 8 GPUs for the reference DP256 topology, 64 CPUs and 524288 MiB per node, namespace `ailab-llmarchitecture` and charged group `llmarchitecture_gpu`. Output defaults to `work_dirs/vanilla_d32/$JOB_NAME` under this checkout; override `WORK_DIR` to choose another mounted location. The three shared storage mounts are included; pass additional mounts as ordinary script arguments. `DRY_RUN=true bash examples/v1/vanilla_d32/rjob.sh` previews the native submission (`false` submits); replace the old `DRY_RUN=1` spelling. Direct entrypoints reject a truthy `DRY_RUN` before starting training. The image is `registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20261105_76e7051`.

`TOTAL_STEP` and `WARMUP_STEPS` permit explicit short validation runs; omit both for the reference schedule. `AUTO_RESUME=1` resumes a compatible native checkpoint. Checkpoints are saved every 1000 updates and at completion, retaining five. Full heldout token-weighted CE uses 450,076,344 valid targets every 1000 updates and at completion. Native diagnostics sample training updates every 100 steps, preserving the target run's metric groups.

## W&B and reproducibility

W&B is required by this experiment recipe and defaults to offline mode. Optional inputs are `WANDB_ENTITY`, `WANDB_NAME`, and `WANDB_MODE`; `WANDB_MODE=disabled` is an explicit opt-out. The native writer remains optional for other trainer users. The native CLI saves resolved config and source artifacts; no backup subprocess or external W&B bridge is needed.

Sync every completed segment in chronological order with `wandb sync --append <offline-run-directory>`, including the first segment. Do not sync segments for the same run ID in parallel. Credentials remain on the authenticated sync host and are not forwarded through submission arguments.

This is a fresh-run configuration port checked against the archived numerical config and source. Full training curves have not been reproduced. It does not claim direct optimizer-checkpoint compatibility with source-branch checkpoints; any migration requires separate validation.

## Where settings belong

- `rjob.sh`: editable job name, namespace/group, resource counts, image, output directory and preview settings. `${NAME:-value}` uses the displayed value when no override is supplied.
- `entrypoint.sh`: shared data/tokenizer defaults and worker runtime environment. Override paths explicitly for other datasets.
- `config.py`: model, optimizer, batch, schedule, checkpoint, resume and logging defaults. Ladder equations stay in Python.

For scheduled runs, override worker settings explicitly:

```bash
DRY_RUN=true bash examples/v1/vanilla_d32/rjob.sh \
  -e DATA_DIR=/path/to/a276-prepared-data \
  -e TOKENIZER_PATH=/path/to/tokenizer \
  -e TOKENIZER_PROVENANCE=/path/to/tokenizer-provenance.json \
  -e AUTO_RESUME=1
```

Only the output directory and process counts cross from the submitter automatically. Data/tokenizer paths, W&B settings and optional training/runtime settings use `-e KEY=value`; exporting them only in the submitter shell does not copy them into the job. Direct entrypoints still inherit ordinary exports. Quote values containing spaces and omit unspecified overrides to retain config defaults. `QUACK_COMPILE_WORKERS` and `PYTORCH_ALLOC_CONF` have no new recipe defaults. Credentials remain on the authenticated sync host.

## Shared storage defaults

`rjob.sh` mounts `gpfs1/llmrazor-share`, `gpfs1/linzhouhan` and `gpfs2/plm-gpfs`
at the same paths as `tzhu/speedtest`. The `linzhouhan` mount covers the shared
data and checkouts/output beneath `/mnt/shared-storage-user/linzhouhan`;
`plm-gpfs` covers the tokenizer. Checkouts or `WORK_DIR` values on another volume
need that volume's mount as well.

| Worker setting | Default |
| --- | --- |
| `DATA_DIR` | `/mnt/shared-storage-user/linzhouhan/public_data/A_rebalanced_276B/tokenized/a276-indexed-selected-v3` |
| `TOKENIZER_PATH` | `/mnt/shared-storage-gpfs2/plm-gpfs/public_data_model/data/dolma3_mix-150B-1025/megatron_qwen35_8192/tokenizer/Qwen3.5-0.8B-Base` |
| `TOKENIZER_PROVENANCE` | `examples/v1/scaling_ladder/tokenizer_provenance.json` in this checkout |

The fixed tokenizer identity and its producer evidence are documented in the
[ladder recipe](../scaling_ladder/README.md#tokenizer-identity). If replacing the
dataset/tokenizer, also provide that dataset's producer identity with
`-e TOKENIZER_PROVENANCE=/path/to/producer-identity.json`. Shared inputs are read
without modifying their data or metadata.
