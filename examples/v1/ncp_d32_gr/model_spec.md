# D32 NCP-GR VQ/HLM specification

This specification describes the default `ncp_d32_gr/rjob.sh` recipe on
`feat/ncp-gr-vq`. Counts were obtained from the actual model constructed on
the PyTorch meta device from this directory's [`config.py`](config.py), with
`WORLD_SIZE=128`. The config builds `ConceptLMQwen35MoEGR` from the separate
[`ncp_moe_gr.py`](../../../xtuner/v1/model/moe/ncp_moe/ncp_moe_gr.py) module.
It is a shape/configuration audit, not a GPU training measurement.

The D32 dimensions and optimization hyperparameters follow the original NCP
E8/P16/D8 recipe: 128 routed experts and LM logits z-loss coefficient `1e-5`.
These values were also checked against the archived run's
`20261118-200817/train/resolved_config.json` under
`ceph:jyhuang/runs/ncp-d32-e8p16d8-a276b-dp256-p9-metrics/`.
The current deployment keeps the requested 128 GPUs, MBS 2 and three-checkpoint
retention. That archived 256-GPU deployment used MBS 3 and retained five.

## Architecture

| Setting | Value |
| --- | --- |
| Encoder / concept / decoder layers | 8 / 16 / 8 |
| Hidden width | 2048 |
| Vocabulary | 248,320 |
| Token embedding / LM head | Separate matrices, each `[248320, 2048]` |
| Training token sequence / concept sequence | 8192 / 2048 positions |
| Encoder and decoder state | `[B, L, 4, 2048]` |
| Concept state | `[B, L/4, 2048]` |
| Attention schedule | Repeat KDA, KDA, KDA, full attention within each tower |
| Encoder attention layers | 6 KDA + 2 full |
| Concept attention layers | 12 KDA + 4 full |
| Decoder attention layers | 6 KDA + 2 full |
| Dense FFN layers / MoE layers | 0 / 32 |
| MTP / FP8 | Disabled / disabled |
| Configured maximum positions | 262,144; training uses 8192 |
| RoPE | `qwen3_vl`, theta `1e7`, rotary fraction 0.25, sections `[11, 11, 10]` |

The four streams share each layer's attention and MoE parameters. A GR read
produces one sublayer input; the sublayer is evaluated once and writes back
to the four streams. The concept tower uses ordinary single-stream residual
layers. The concept chunk pool and repeat/shift respect document boundaries.

## Attention dimensions

Projection arrows below denote input width to output width. Registered linear
weight shapes are `[output, input]`.

| Full attention setting | Value |
| --- | --- |
| Query / KV heads | 16 / 2 |
| Head dimension | 256 |
| Query / K / V widths | 4096 / 512 / 512 |
| Query and output-gate joint projection | `2048 -> 8192`, split into 4096 query + 4096 gate values |
| K and V projections | Each `2048 -> 512` |
| Output projection | `4096 -> 2048` |
| Q/K RMSNorm | Each has a shared 256-element gain |
| QKV/output bias / attention dropout | Disabled / 0 |
| Attention implementation | Flash Attention, causal, no sliding window |
| Parameters per full-attention module | 27,263,488 |

| KDA setting | Value |
| --- | --- |
| Q / K / V heads | 16 / 16 / 32 |
| Head dimension | 128 |
| Q and K projections | Each `2048 -> 2048` |
| V projection | `2048 -> 4096` |
| Q/K grouping | Each projected Q/K head repeats twice to match 32 V heads |
| Q / K / V depthwise convolution weights | `[2048, 1, 4]` / `[2048, 1, 4]` / `[4096, 1, 4]`, no bias, SiLU |
| Decay projections `f_a_proj`, `f_b_proj` | `2048 -> 128 -> 4096` |
| `A_log` / `dt_bias` | 32 / 4096 parameters |
| Beta projection `b_proj` | `2048 -> 32` |
| Output gate `g_proj` | Full-rank `2048 -> 4096` |
| Gate lower bound | -5.0 |
| Output gated RMSNorm | 128-element gain, sigmoid gate |
| Output projection | `4096 -> 2048` |
| Parameters per KDA module | 34,443,424 |

KDA uses `use_full_rank_gate=True`; the decay branch still has the
128-dimensional intermediate projection above. `A_log` initializes to zero;
`dt_bias` uses inverse-softplus of a log-uniform sample in `[0.001, 0.1]`.

## Experts and router

| Setting | Value |
| --- | --- |
| Routed experts per layer | 128 |
| Activated routed experts per position | 8 |
| Shared experts per layer | 1, always evaluated |
| Expert intermediate width | 512, for both routed and shared experts |
| Expert activation | SwiGLU, without activation clipping |
| Individual expert projections | Gate and up each `2048 -> 512`; down `512 -> 2048`, all without bias |
| Parameters per expert | 3,145,728 |
| Routed expert parameters per layer | 402,653,184 |
| Shared expert parameters per layer | 3,145,728 |
| Router projection | `2048 -> 128`, no bias, 262,144 parameters |
| Shared expert gate | `2048 -> 1`, sigmoid, no bias, 2048 parameters |
| Routing | FP32 sigmoid, bias-corrected Top-8 selection, unbiased weights renormalized, routed scale 2.826119, no grouping |
| Expert backend / expert parallelism | SonicMoE `general` routing / EP=1 |

The fused routed-expert tensors have shapes `[131072, 2048]` for gate/up
and `[262144, 512]` for down. The 512 intermediate width is per expert,
not the sum across all experts or the fused gate/up width.

Every layer pools a 1000-bin required-bias histogram per expert over valid positions
across the global optimizer step. The centered 8/128 quantile supplies the next
step's selection bias. Each layer uses its own token or concept resolution.
After normalization the eight routed weights are multiplied by 2.826119.
The shared expert uses its own sigmoid gate. The scale follows the initialization
model in [Moonlight, Appendix C, Figure 6](https://arxiv.org/pdf/2502.16982#page=16).
For independent expert outputs of equal variance, mixing with weights `p`
multiplies output RMS by `sqrt(sum(p**2))`. The appendix averages the reciprocal
of that quantity over simulated tokens. The calculation uses zero initial routing
bias and independent standard-normal logits. Reproduce the D32 estimate with:

```python
import numpy as np

rng = np.random.default_rng(1234)
batch_means = []
for _ in range(1000):
    logits = rng.standard_normal((1000, 128))
    selected = np.partition(logits, -8, axis=1)[:, -8:]
    p = 1 / (1 + np.exp(-selected))
    p /= p.sum(axis=1, keepdims=True)
    batch_means.append((1 / np.sqrt((p**2).sum(axis=1))).mean())
print(np.mean(batch_means))  # 2.8261188592191755
```

The router has no auxiliary balancing or z-loss. LM logits z-loss uses
coefficient `1e-5`, penalizing the squared vocabulary log-partition over valid
token positions, with the same token reduction as CE.

## GR and normalization

| GR setting | Value |
| --- | --- |
| Branches / width per branch | 4 / 2048 |
| Flattened route input | 8192 |
| Controller bottleneck | 256 = hidden width / 8 |
| Read down / up projections | `8192 -> 256 -> 8192`, no bias |
| Read gates | Per-channel sigmoid gates, four-stream sum divided by 4 |
| Write projection | `8192 -> 4`, no bias; write scale is `2 * sigmoid(logit / 4)` |
| Branch RMSNorm gain | `[4, 2048]`, zero-centered `1 + gamma` |
| GR linear initialization | Normal, standard deviation 0.02 |
| GR block placement | 2 per encoder/decoder layer, 1 concept boundary read/write, 1 final read |
| Number of blocks | 33 read/write blocks + 1 read-only block |
| Parameters per read/write block | 4,235,264 |
| Parameters in final read-only block | 4,202,496 |
| All GR parameters | 143,966,208 |

All RMSNorm epsilons are `1e-6`. GR branch norms, concept-layer pre-norms,
full-attention Q/K norms and KDA output norm have trainable zero-centered gains
(`1 + gamma`). Encoder/decoder sublayers consume GR reads directly: their
original `input_layernorm` and `post_attention_layernorm` are identities. The
final GR read feeds the LM head directly, with the original final norm also
replaced by an identity. Concept pre-norms remain, including after E-to-C
chunk pooling. The HLM target and prediction norms each
normalize the 2048 hidden dimensions with `elementwise_affine=False`: neither
registers a weight or bias. There is no extra trainable C-to-D fusion norm
or scalar alpha in this topology. The old four-stream concept/fusion path is
not supported. This normalization change removes 33 gains of width 2048;
earlier double-normalization checkpoints are not exact resumes.

The route uses SiLU between the down/up projections, with the down result
divided by 4 before SiLU. GR route compilation and fused read are enabled;
eager fallback is disabled. Local GR route/write checkpointing and scale
caching are enabled. Full-layer activation recomputation is disabled.

## VQ and HLM

| Setting | Value |
| --- | --- |
| Chunk pooling | Document-local mean, chunk size 4 |
| Target source | Mean of raw four encoder streams, then chunk mean |
| Target normalization / detach | Parameter-free RMSNorm / enabled |
| Prediction heads | 32 independent `2048 -> 128` linear heads, with bias |
| All prediction-head parameters | 8,392,704 |
| Codebooks | 32 independent `[128, 64]` matrices |
| All codebook parameters | 262,144 |
| Total codebook entries / decoded vector width | 4096 / 2048 |
| Decode mode | `raw_logits`: each head's logits multiply its codebook, without softmax or hard selection |
| Teacher quantization | Nearest codebook entry independently in each 64-dimensional partition |
| VQ commitment coefficient | 0.25 |
| VQ / HLM loss weights | 1.0 / 1.0 |
| HLM objective | FP32 MSE between normalized decoded prediction at concept j and target at j+1 within the same document |
| Write back | Repeat decoded predictions and chunk-mean GR scales 4 times and right-shift both 3 token positions within each document; `GR.write` adds their product to raw main streams |

The single-stream final concept residual output feeds the heads and shared
codebooks. The decoded vector is the HLM prediction before write-back.
Its normalized form is used only for HLM; the write-back consumes the decoded
vector itself. VQ input equals the detached normalized HLM target. Since this
input is detached, the commitment term contributes to the scalar VQ loss
without an encoder gradient. Codebooks learn through the VQ fitting term
and the differentiable HLM/CE prediction paths.

The optimized objective is token CE + LM logits z-loss + VQ + HLM. `ncp_lm_head_loss` contains CE
plus LM logits z-loss. Use `reduced_ce_loss` and `reduced_logits_z_loss` to
inspect those two components separately. VQ/HLM reductions account for
chunk size and use the LM loss's calibrated valid-token denominator.

## Parameter counts

The following groups are disjoint and include trainable normalization gains
and biases where present.

| Component | Parameters |
| --- | ---: |
| Encoder, 8 layers including GR | 3,577,456,576 |
| Concept, 16 layers | 7,019,450,240 |
| Decoder, 8 layers including GR | 3,577,456,576 |
| Token embedding | 508,559,360 |
| LM head | 508,559,360 |
| Concept-boundary GR | 4,235,264 |
| Final GR read | 4,202,496 |
| Prediction heads | 8,392,704 |
| VQ codebooks | 262,144 |
| Final model norm (identity) | 0 |
| **Total** | **15,208,574,720** |

All routed experts account for 12,884,901,888 parameters. Replacing each
layer's 128 routed experts by its 8 selected experts and counting all other
parameters, including the full embedding and LM-head matrices, gives
**3,128,979,200 nominal active parameters**. This convention does not account
for the concept tower running on one quarter of the sequence length and is
not a FLOP estimate or a count of embedding rows accessed per token.

## Training defaults

| Setting | Value |
| --- | --- |
| Resources | 16 nodes x 8 GPUs, `llmshare_temp`, priority 9 |
| Global batch / microbatch / accumulation groups | 2048 / 2 / 8 per rank |
| Input tokens per optimizer update | 16,777,216 = 2048 x 8192 |
| Schedule | 16,465 updates, full A276 preparation |
| FSDP / TP / EP / SP | Full-pool FSDP across 128 ranks / 1 / 1 / 1 |
| FSDP forward / reduction dtype | BF16 / BF16; router computation FP32 |
| Forward reshard / gradient accumulation synchronization | `reshard_after_forward=False`; no-sync on nonfinal accumulation groups |
| Full-layer recomputation / CPU offload | Disabled / disabled |
| Tower packing / merged expert microbatches | Enabled / enabled at default MBS=2, preserving document boundaries |
| Grouped LM head / fused concept heads | Disabled / disabled |
| LM CE implementation | Flash Attention CE kernel, token reduction, chunk size 16,384 |
| Optimizer | Muon plus AdamW parameter groups |
| Peak LR | `5e-4` for Muon, AdamW, embeddings and LM head |
| LR schedule | 1600 warmup updates; cosine to `1e-4` at schedule horizon |
| Muon | EMA momentum 0.95, Nesterov, `fp16_polar_express_5`, epsilon `1e-7`, RMS adjustment, extra scale 0.2, FP32 update scaling |
| AdamW | Betas `(0.9, 0.95)`, epsilon `1e-8` |
| Weight decay | 0.1; embedding/LM-head and ordinary 1D parameters 0; ordinary zero-centered norm gamma 0.1; GR norm gamma 0 |
| Global gradient clipping | 1.0 |
| Checkpoint | Every 1000 updates, keep 3, plus final checkpoint |
| Evaluation | Every 1000 updates and at completion; 450,076,344 held-out valid targets |
| Seed | 1234 |
| Metrics | JSONL, W&B offline (`NCP-MoE`), per-layer and worst-layer global MaxVio each update, parameter, gradient and MoE stability probes on first, last and every 100th update |

Expert routers, shared-expert gates, Q/K/V convolution weights, codebooks
and GR parameters use AdamW. GR route matrices use weight decay 0.1 and
GR norm gamma uses zero decay. General eligible matrices, including concept
prediction-head weights, use Muon. The recipe keeps the model's native
parameter-group policy and explicit overrides in `examples/v1/optim.py` and
[`config.py`](config.py).
