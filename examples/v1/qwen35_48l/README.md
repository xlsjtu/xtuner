# Qwen3.5 48-layer source recipes

Portable native-Trainer recipes adapted from Chet's `perf/qwen35-48l-ncp-kda-gr` at
`611934a08a8f95cd1fd4bfb3cd728e62930f2ff2`. Architecture composition lives in
`model_configs.py`; training values live in `config.py`; worker paths live in
`entrypoint.sh`; RJob resources and output live in `rjob.sh`.

| VARIANT | Source | Cumulative architecture |
| --- | --- | --- |
| vanilla | V1 / b0 | GDN, softmax + global-average balancing 0.001, shared gate, routed scale 1 |
| qb | V2 / m1 | Sigmoid quantile balancing (1000 bins), no auxiliary loss or shared gate, routed scale 2.6123214141498385 |
| kda | V3 / k1 | Equal 32-head KDA replaces GDN; ordinary KDA output gain |
| gr | V4 / r1 | Four-branch gated residual |
| ncp | V5 / n1 | GR NCP with 12/24/12 encoder/predictor/decoder; predictor at quarter token resolution |
| meta | V6 / x1 | Predictor: 192 local Top-4 + four interleaved 384-expert shared pools Top-4 |

`LONGCAT=1` selects the source input n-gram module for `ncp` or `meta`. NCP+LongCat
is source V7. Meta+LongCat is a supported source composition, without a separate
frozen benchmark result. These are cumulative recipe names, not independent
boolean ablations: QB also changes scoring, scaling and the shared gate. The new
NCP math includes GR and differs from the older ConceptLM NCP ladder.

## Exact geometry and counting

All variants have 48 layers, hidden width 2048, 256 routed experts (Top-8), one
shared expert and expert width 512, vocab 248320, and untied embeddings/head.
Each stack repeats three recurrent layers then one full attention layer. NCP
restarts this pattern at each 12/24/12 stage. Full attention has Q16/KV2 heads of
width 256; GDN has K16/V32 heads of width 128; KDA has equal 32 heads of width 128.
The source attention config retains `sliding_window=1024` with
`use_sliding_window=False`. RoPE is qwen3_vl, theta 1e7, partial 0.25, sections 11/11/10.

The historical label “41B-A4B” is not an exact uniform parameter/FLOPs count for
these variants. KDA adds projections; GR adds controllers; NCP changes token
resolution. The plain V1 GDN baseline has **41,389,308,672** parameters.
The current pinned V5/V6 each have **42,145,740,416** parameters. Partial Meta
preserves routed expert capacity because `24*192 + 4*384 == 24*256`.

Default LongCat has 12 tables of width `floor(2048/12)=170`, rows
`floor(78*248320)+2*i+1` for `i=0..11`, and 12 projections. It adds
**39,516,880,800** parameters (39,512,702,880 table +4,177,920 projection), yielding
**81,662,621,216** for NCP/Meta+LongCat. The source V7 document still lists the older V5/V6 count 41,865,211,712.
Commit `2f818c3ae8c424a3e1049711d3bfc549d7accb58` changed the 24-layer predictor
from all full attention to the same 3:1 KDA/full pattern as the other stages.
Its 18 replacements add `18 * (42,848,416 - 27,263,488) = 280,528,704`
parameters. The counts here reflect that implementation change, not the stale
documentation. The LongCat addition itself is unchanged.

Storage parameters and activated parameters
are distinct; no “same 41B” claim applies to LongCat.

## Training and portability

Defaults preserve 32 GPUs (4x8), GBS 128, physical MBS 4, sequence 8192, 100 steps,
20-step warmup, cosine LR 0.0014239 to 0.00014239, seed 1234, eager model execution,
SonicMoE general routing and EP/ETP/TP/SP1. The V5 `VARIANT=ncp LONGCAT=0` recipe selects fused Triton RMSNorm on CUDA.

For the 41B-A4B MBS8 run, pass `-e CE_KERNEL=flash_attn -e LOSS_CHUNK_SIZE=4096`
to `rjob.sh` to use FlashAttention cross-entropy on 4096-token chunks.
The recipe defaults to PyTorch cross-entropy and 1024-token chunks.
Set `XTUNER_USE_NATIVE_RMSNORM=1` on the worker to use native RMSNorm for comparison.
Other variants default to native RMSNorm. Runtime defaults retain FA3,
non-Triton Muon, deterministic mode, and one Quack compile worker from the pinned source. Every arm combines four independent
sequences into one physical context with preserved document boundaries and
source-row counts, then uses native ILMB 1. Reshard and full recompute are enabled;
no_sync is disabled. GR variants also recompute the last layer.

The benchmark uses **classical momentum, BF16 quintic NS and existing update
scaling**, momentum 0.95 with Nesterov, all-gradient clipping 1 and weight decay 0.1;
embedding and other 1D decay are 0, LM-head decay is 0.1.
Expert routers, including shared Meta-pool routers, use AdamW. Zero-centered
RMSNorm gamma uses AdamW with decay 0.1, including GR branch gamma and the NCP
concept norms. Ordinary GDN/KDA output gains retain zero decay. This differs from the earlier
d32/ladder EMA + FP16 Polar Express + FP32-scaling policy. The pinned source used
momentum 0.9 without Nesterov; current examples intentionally align these two
settings to the Qwen3-0.6B reference.

Changing router algorithms alters optimizer state/group layouts; historical
Muon-router optimizer checkpoints require their saved source/config for resume.

The portable run adds native checkpoint/resume, end-of-run held-out evaluation,
W&B (offline by default) and model metrics. The source timing benchmark skipped
checkpoint saves and had its own timing harness; these additions are not a claim
of bitwise end-to-end benchmark replay. No benchmark runtime or campaign
controller is copied. Data metadata/prefix order use the existing ladder's
identity checks; shared paths are explicit in the entrypoint. The approved image is
`registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20261105_76e7051`
(sonic-moe 0.1.2.post1, quack-kernels 0.4.1).

Review the visible defaults, then preview with
`DRY_RUN=true bash examples/v1/qwen35_48l/rjob.sh`. Pass worker overrides directly:
`bash examples/v1/qwen35_48l/rjob.sh -e VARIANT=ncp -e LONGCAT=1 -e DATA_DIR=/path/to/prepared-data`.
Use the same explicit `-e NAME=value` syntax for tokenizer and W&B settings.
Native DCP checkpoints support these research compositions. The stock HF LongCat
inference adapter supports vanilla GDN backbones; it rejects GR/NCP/meta/KDA/QB
compositions whose extra forward semantics are not represented by stock Qwen.
A preview is not a GPU smoke test or evidence of runtime throughput.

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
