# D32 four-stream NCP-GR with VQ and HLM

This recipe uses **8 encoder + 16 concept + 8 decoder layers on 128 GPUs**
(16 nodes × 8), submitted to `llmshare_temp` at priority 9. Its model settings,
submission and worker entrypoint are all owned by this directory. The ordinary
[`ncp_d32`](../ncp_d32/README.md) recipe retains its original defaults.

| File | Responsibility |
| --- | --- |
| [`config.py`](config.py) | Fixed E8/P16/D8 GR topology, losses, optimizer and training defaults |
| [`rjob.sh`](rjob.sh) | RJob resource request and submission |
| [`entrypoint.sh`](entrypoint.sh) | Per-node environment, rendezvous and torchrun |
| [`gr_worker.py`](gr_worker.py) / [`gr_rendezvous.py`](gr_rendezvous.py) | GR runtime setup and leader discovery |

The model and config are `ConceptLMQwen35MoEGR` and
`ConceptLMQwen35MoEGRConfig`, implemented in
[`ncp_moe_gr.py`](../../../xtuner/v1/model/moe/ncp_moe/ncp_moe_gr.py).
The GR subclass reuses NCP execution/loss helpers and the existing decoder
layers; stream routing and E-to-C/C-to-D transitions belong to the GR module.

See the [complete model specification](model_spec.md) for projection shapes,
parameter counts, normalization, auxiliary losses and training defaults.

The measured 256-GPU NCP+GR+VQ+QB+LongCat formal settings have a dedicated
[`ncp_d32_gr_qb_longcat`](../ncp_d32_gr_qb_longcat/README.md) recipe, including
Holder launchers and the original run's table budget and two-checkpoint retention.

| Component | Configuration |
| --- | --- |
| Hidden size / vocabulary | 2048 / 248,320 |
| MoE | 128 routed experts, Top-8, 1 shared expert, expert intermediate size 512 |
| Full attention | 16 query heads, 2 key/value heads, head dimension 256 |
| KDA | 16 query/key heads, 32 value heads, head dimension 128, convolution size 4 |
| Attention schedule | 3 KDA layers per full-attention layer; 24 KDA + 8 full |
| GR | Four main streams in encoder/decoder; single-stream concept tower |
| Concept chunk / VQ | Chunk size 4; 32 codebooks, 128 entries of dimension 64 each |
| Objective | Token CE + LM logits z-loss + VQ + HLM (z-loss coefficient 1e-5, VQ/HLM weights 1.0) |

The teacher averages the four raw encoder streams, pools each document's
chunks, and applies parameter-free RMSNorm. The final concept residual output
passes through the prediction heads and VQ codebooks before the gated write
back to the main streams. HLM prediction also uses parameter-free RMSNorm.
The C-to-D boundary calls `GR.write` with document-local repeated/shifted
predictions and gates, without NCP fusion norms or alpha. Encoder/decoder
sublayers and the LM head consume GR reads directly, removing the extra
post-read RMSNorms. Concept single-stream pre-norms remain. The model has
15,208,574,720 parameters; checkpoints from the earlier double-normalization
topology are not exact resumes.
See the [model design](../../../docs/design/model/ncp_moe.md#four-main-streams-with-a-single-stream-concept-predictor)
for document boundaries and gradient paths.

At DP128, GBS is 2048, microbatch size is 2, and each rank uses 8 accumulation
groups. Tower packing and merged expert microbatches are enabled, preserving
document boundaries. Full-layer recomputation is disabled. Checkpoints save every 1000
updates and retain the latest three. The router uses FP32 sigmoid scores and a per-expert quantile bias updated
once per optimizer step from globally pooled histograms. Start a fresh run when
switching from the softmax recipe. Exact QB resume requires the saved router biases. LM logits z-loss is enabled with
coefficient `1e-5`; router z-loss is disabled. The dimensions and optimization
hyperparameters follow the original NCP D32 recipe, including its 128 routed
experts.

### Monitoring

Each optimizer step logs `loss/maxvio/layer0` through `loss/maxvio/layer31`
and `loss/maxvio/worst_layer`. The existing `loss/maxvio` is the layer mean.
A value of 1 means the busiest routed expert received twice its layer's average
assignments over the global step. Layers 0–7 and 24–31 count valid token positions.
Layers 8–23 count valid concept positions. The shared expert is excluded.

The first, last and every 100th optimizer step also log these diagnostics under
`internal/stability/layerN/`. The reductions include every rank and accumulation
microbatch of the sampled update.

| Measurements | Interpretation |
| --- | --- |
| `top_weight_mean`, `routing_entropy_mean`, `router_logsumexp_rms` | Mean largest normalized selected weight, mean Top-8 entropy in nats, and RMS logsumexp of all 128 raw router logits. Values near 1/8 and log(8) for the first two indicate nearly uniform mixing. |
| `expert_output_rms_min_over_median`, `expert_output_rms_max_over_median`, `expert_output_rms_median` | Unweighted outputs from up to 64 evenly spaced valid positions per local router invocation. Each chosen expert is evaluated separately. Read `experts_sampled` for coverage. Ratios require a positive median. |
| `idle_experts` | Experts with zero actual assignments across all valid routed positions in that layer during the sampled update. |
| `max_attention_logit` | Largest scaled post-RoPE query/key dot product across heads, valid causal pairs and ranks in each full-attention layer. Packed documents are isolated. |

The stability probes follow the [MoE training playbook](https://huggingface.co/spaces/huggingface/moe-blogpost).
The [model specification](model_spec.md#experts-and-router) includes the Moonlight simulation
for the D32 routed scale of 2.826119. The shared expert has its own sigmoid gate.

### LongCat sqrt(D) input

`longcat_config.py` composes this recipe with the LongCat sqrt(D) setup from
`xtuner-ncp-longcat-engram/examples/v1/longcat_d32/config.py`. It uses orders 2/3/4,
four subtables per order, row width 176 and a table budget equal to the full
15,208,574,720-parameter NCP-GR backbone. Each table projects to width 2048.
The original sequential fusion is
`sqrt(2048) * (token_embedding + sum(12 projected tables)) / 13`.
It runs once on raw tokens before GR stream expansion. Packed-document and EOS
boundaries reset history. The FP32 owner table uses AdamW, 5x backbone LR,
zero weight decay and separate clipping.

`rjob.sh` exposes a `LONGCAT_NGRAM` switch: `0` (default) selects `config.py`
without LongCat or n-gram metrics; `1` selects `longcat_config.py` with both.
Edit the switch's default in the script, or override it when launching:

```bash
LONGCAT_NGRAM=0 bash examples/v1/ncp_d32_gr/rjob.sh
LONGCAT_NGRAM=1 bash examples/v1/ncp_d32_gr/rjob.sh
```

Set `JOB_NAME` and `WORK_DIR` separately for each run. An explicit
`-e NCP_CONFIG=/absolute/path/to/config.py` overrides the switch.
Direct worker invocations accept `--config`; the first argument to
`entrypoint.sh` takes precedence over `NCP_CONFIG`.
Native DCP checkpoints include the LongCat parameters and optimizer state.

The training recorder also emits ByteFoundry's input n-gram metrics under
`engram/` every 10 optimizer steps. Each rank samples up to 256 valid positions
from its first microbatch, including EOS. The fields include
`ngram_{2,3,4}_rms_ratio`, `first_attention_input_rms_ratio`,
`ngram_{n}_sampled_coverage_percent`, `ngram_{n}_collision_percent` and
`ngram_{n}_joint_collision_percent`. Per-order RMS uses the sum of its four
projection outputs. First-attention RMS uses layer 0's actual projected KDA or
attention output before the GR write, divided by the fused input RMS.
Squared sums are pooled across ranks before taking ratios.

Coverage accumulates sampled bucket hits. Collisions compare distinct effective
token tuples with actual bucket IDs over the last 10 sampling steps. Explicit
packed boundaries and padding follow the XTuner input context. Rank zero keeps
the CPU bitmaps and saves `longcat_ngram_metrics.npz` alongside each checkpoint,
including async saves. Resume restores coverage and the collision window.
The same sampled window also reports row-visit distributions and access concentration.
For each order, `ngram_{n}_window_row_visits_{p50,p90,p99,max}` and
`ngram_{n}_window_singleton_rows_percent` summarize accessed rows pooled across
its subtables. Percentiles use linear interpolation. Repeated lookups count each
time. `ngram_{n}_window_top1pct_access_percent` is the share of window accesses
served by the busiest 1% of accessed rows in each subtable, rounding the number
of selected rows up, then combining their access totals across subtables.
These statistics are recomputed from the saved window on resume.
For older checkpoints, `engram/coverage_start_step` records where collection
starts. Set `internal_metrics_cfg.ngram_metrics_interval=0` to disable these probes.

Set a unique `JOB_NAME` and a fresh absolute `WORK_DIR` on GPFS1. The launcher
requires both. Preview the specification without submitting:

```bash
DRY_RUN=true JOB_NAME=ncp-gr-vq-e8p16d8 WORK_DIR=/path/on/gpfs1/ncp-gr-vq-e8p16d8 \
    bash examples/v1/ncp_d32_gr/rjob.sh
```

Remove `DRY_RUN=true` to submit. Additional worker options use `-e`, for example
`-e TOTAL_STEP=2 -e EVAL_INTERVAL=0`. The worker loads this directory's
[`config.py`](config.py) by default; set `LONGCAT_NGRAM=1` to select LongCat.
Topology is fixed in the base file; legacy environment
variables such as `NCP_GR_DEPTH` do not select another model.
