# 61BA4B Muon 配方：D48 NCP-GR / VQ / QB + LongCat √D

配置记录日期：2026-11-27（UTC+8）。参数量单位 B 按十进制 10^9 计算。

本文以用户确认的**这次 61B Muon 配方**为主：LongCat 开启、Muon 系数 0.18、J20-08 数据、100B 槽位预算。配置入口是当前工作区的 `examples/v1/ncp_d48_gr_ngram/rjob_muon.sh`，正文说明它加载的模型、初始化、损失、优化器、数据、并行和监控设置。

**Muon 启动脚本固定位置：**

```text
/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/projects/xtuner-ncp-gr-vq-qb/examples/v1/ncp_d48_gr_ngram/rjob_muon.sh
```

[打开 Muon 启动脚本](/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/projects/xtuner-ncp-gr-vq-qb/examples/v1/ncp_d48_gr_ngram/rjob_muon.sh) · [打开模型与训练配置](/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/projects/xtuner-ncp-gr-vq-qb/examples/v1/ncp_d48_gr_ngram/config.py)

**完整主文档：** `/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/docs/61ba4b-d48-longcat-architecture-training-20261127.md`。
**仓库中的完整副本：** `examples/v1/ncp_d48_gr_ngram/MUON_RECIPE.md`，由主文档逐字复制，内容保持一致。
模型架构、初始化、Muon/AdamW 参数分类、每类 weight decay、训练和数据配置、分支及启动入口均直接记录在本文；完整参数与 WD 清单见第 8.3–8.7 节。
本文与仓库副本逐字一致。配方对应包含本文件的提交；后续开发和启动环境覆盖应单独记录。

## 1. 本次 Muon 配方与启动入口

### 1.1 本文对应的实验

| 项目 | 本次核对结果 |
|---|---|
| 模型名称 | D48 NCP-GR / VQ / QB + 原版 LongCat √D，简称 61BA4B |
| 精确总参数量 | **61,639,917,184，即 61.639917184B** |
| 不含 LongCat 的主干参数量 | 41,635,593,856 |
| LongCat 新增参数量 | 20,004,323,328：大表 19,999,997,952 + 投影 4,325,376 |
| 模型层数 / 隐藏维度 | 48 / 2048 |
| 训练预算 | 100,000,000,000 个输入槽位，向完整 global batch 上取整 |
| 实际计划步数 / 槽位数 | 5,961 / 100,008,984,576 |
| GBS / 序列长度 | 2048 / 8192 |
| 当前 Muon 启动脚本默认几何 | 32 节点 × 8 卡 = 256 卡；`INTRA_LAYER_MICRO_BATCH=2`；每卡每步共 8 条序列、4 个组 |
| 本文目标优化器 | **Muon + 特定参数仍用 AdamW**；由 `rjob_muon.sh` 强制选择 |
| Muon extra scale | **0.18** |
| 峰值 LR / 最小 LR | 主干 5e-4 / 5e-5；LongCat 大表 2.5e-3 / 2.5e-4 |
| warmup | 明确设置 600 步，约占总步数 10.0654% |
| 随机种子 | 1234 |

代码工作区：`/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/projects/xtuner-ncp-gr-vq-qb`。

仓库：`DeepLink-org/xtuner-ncp`；开发和推送分支：**`feat/ncp-gr-vq`**。
本次精简提交基于 `cbd6585e11f463c6d8b9380e295b882a9525068f`（PR #237），包含优化器内科及配方分组支持、D48 启动脚本、模型训练配置和相关回归测试。
模型、初始化、LR/WD 和更新统计以本提交源码为准。正式运行同时记录 `git rev-parse HEAD`、启动环境覆盖值和 resolved config。

数据准备、分词、wrapper、OBFD 和索引生成实现由**仓库外现有数据工程**提供；此提交只通过 `DATALOADER_CONFIG` 引用其训练读取配置。外部依赖的路径、接口及预训练监督规则详见第 10 节。
所有参数的 AdamW/Muon 分类及 weight decay 均直接列在第 8.3–8.7 节。

### 1.2 启动脚本、配置文件与加载链

所有当前入口都位于同一个目录：

```text
/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/projects/xtuner-ncp-gr-vq-qb/examples/v1/ncp_d48_gr_ngram/
```

| 文件 | 职责 |
|---|---|
| `rjob_muon.sh` | **本次 Muon 专用入口**；显式设置 `OPTIMIZER=muon`、`LONGCAT_NGRAM=1` |
| `rjob.sh` | 公共 RJob 提交脚本，读取资源、输出目录与环境参数 |
| `env.sh` | 默认训练预算、GBS、MBS、Muon 系数、tokenizer 和数据路径 |
| `entrypoint.sh` | 节点环境、Holder rendezvous、torchrun 启动 |
| `config.py` | D48 模型与训练配方；根据 `OPTIMIZER=muon` 选取 `MuonConfig`，加载仓库外数据配置 |

```text
rjob_muon.sh
  → export OPTIMIZER=muon LONGCAT_NGRAM=1
  → rjob.sh → source env.sh → RJob worker 环境
  → entrypoint.sh → torchrun
  → examples.v1.ncp_d32_gr.gr_worker --config=<本目录>/config.py
  → TrainerConfig(optim_cfg=MuonConfig(..., extra_scale_factor=0.18))
```

`gr_worker` 的模块路径带 `ncp_d32_gr`，这里复用的是 CPU affinity/编译线程设置与 CLI worker；实际模型由传入的 **D48 n-gram `config.py`** 决定，不会因此变成 D32。

不要仅运行裸 `rjob.sh` 来表达“我要 Muon”：其 `env.sh` 在未指定 `OPTIMIZER` 时默认 adamw。使用专用 `rjob_muon.sh` 可明确固定本次选择。

以下是 dry-run 示例；本次代码整理没有提交训练任务：

```bash
JOB_NAME=wr-d48-ngram-muon-100b \
WORK_DIR=/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/experiments/wr-d48-ngram-muon-100b \
DRY_RUN=true \
NUM_NODES=32 PROC_PER_NODE=8 \
INTRA_LAYER_MICRO_BATCH=2 GLOBAL_BATCH_SIZE=2048 \
TRAIN_TOKENS=100000000000 WARMUP_STEPS=600 MUON_EXTRA_SCALE=0.18 \
bash /mnt/shared-storage-gpfs2/plm-gpfs/weirubin/projects/xtuner-ncp-gr-vq-qb/examples/v1/ncp_d48_gr_ngram/rjob_muon.sh
```

示例显式列出当前默认值；每次正式训练应使用独立任务名和对应输出目录。若资源覆盖为 128 卡，则 `NUM_NODES=16`；若沿用近期 MBS8 的执行几何，则另设 `INTRA_LAYER_MICRO_BATCH=8`。这些覆盖不改变 61B 架构、GBS2048 或 100B 的 5,961 步 horizon。

当前 `rjob.sh` 默认 `DRY_RUN=true`。正式提交前检查外部数据配置与 manifest 可读；训练初始化时由外部 reader 校验 manifest、完整回执、tokenizer 和消费游标。数据工程接口见第 10 节。

## 2. 模型总体架构

### 2.1 与本次指定尺寸逐项对应

| 项目 | 实际值 | 对齐情况 |
|---|---:|---|
| layer num | 48 | 对齐 |
| hidden size | 2048 | 对齐 |
| KDA : GQA | 36 : 12 = 3 : 1 | 对齐，每 4 层为 KDA、KDA、KDA、GQA |
| GQA head dim | 256 | 对齐 |
| GQA query heads | 16 | 对齐 |
| GQA KV heads | 2 | 对齐 |
| KDA convolution kernel | 4 | 对齐 |
| KDA key head dim / value head dim | 128 / 128 | 对齐 |
| KDA key heads / value heads | 16 / 32 | 对齐 |
| routed experts / Top-K | 256 / 8 | 对齐 |
| shared experts | 1 | 对齐 |
| shared expert gate | 关闭 | 对齐 |
| router | sigmoid + normalized Top-8 + quantile balancing | 对齐 |
| routed / shared expert intermediate size | 512 / 512 | 对齐 |
| GR branches / controller | 4 / 256 | 对齐；controller 由 `2048 // 8` 得到 |

这是上述尺寸之上的 **NCP 三塔 + GR + VQ/QB + LongCat** 架构；不能仅凭尺寸相近将其等同于普通串行 48 层 Transformer。

### 2.2 整体数据流

以下 `T` 表示按文档边界整理并对齐后的 token 位置数；每份文档分别按 4-token chunk 压缩。图中的 `T/4` 表示概念流长度，不表示训练预算除以 4。

```mermaid
flowchart TD
    A[Token IDs] --> B[Token Embedding: 2048]
    A --> C[2/3/4-gram hash: 12 张表，每行 176]
    C --> D[12 个 176→2048 投影]
    B --> E[原版融合：除以 13，再乘 sqrt 2048]
    D --> E
    E --> F[扩展为 4 条 GR residual streams]
    F --> G[Encoder: 12 层，token 分辨率]
    G --> H[GR read + 每 4 token mean pooling]
    H --> I[Predictor: 24 层，单流，概念分辨率]
    G -. detached teacher .-> J[VQ codebooks 与 HLM target]
    I --> K[32 个预测头 + raw-logit codebook decode]
    J -. VQ/HLM loss .-> K
    K --> L[按文档 shift / repeat + GR write]
    G --> L
    L --> M[Decoder: 12 层，4 条 GR streams]
    M --> N[final GR read: 2048]
    N --> O[Untied LM Head: 248320]
```

### 2.3 三塔层号及注意力分布

层号采用代码中的 0-based 编号。

| 塔 | 层号 | 层数 | KDA / GQA | 序列分辨率 | residual 形态 |
|---|---|---:|---:|---|---|
| Encoder | 0–11 | 12 | 9 / 3 | token | 4 条 GR streams |
| Predictor | 12–35 | 24 | 18 / 6 | 每 4 token 一个 concept | 单流 residual |
| Decoder | 36–47 | 12 | 9 / 3 | token | 4 条 GR streams |

GQA 位于 `3, 7, 11, ..., 47`。所有 48 层均包含 MoE，没有前几层替换成 dense MLP：`first_k_dense_replace=0`。

Predictor 内部单流是当前 NCP-GR 实现本身的结构：`build_layers()` 对 predictor 层设置 `gr=None`，只给 encoder/decoder 层附加 GR。它不意味着整模型关闭 GR，也不意味着 hidden size 被改小。

Encoder/decoder 的普通 `input_layernorm`、`post_attention_layernorm` 被 `Identity` 替代，因为 GR read 已完成各分支归一化；predictor 保留普通 pre-norm。末尾使用 `final_gr`，根级 `norm` 为 `Identity`。

## 3. Attention、MoE、NCP 与 GR 的具体尺寸

### 3.1 GQA：12 层

| 配置 | 值 |
|---|---|
| 输入 hidden | 2048 |
| Query heads × head dim | 16 × 256 = 4096 |
| KV heads × head dim | 2 × 256 = 512 |
| 每个 KV head 对应 query heads | 8 |
| Q/K norm | 开启，zero-centered，epsilon=1e-6 |
| attention output gate | 开启 |
| QKV / output bias | 均关闭 |
| attention dropout | 0 |
| 实现 | `flash_attention` |
| sliding window / sink | 关闭 |

实际权重形状（按 `[out, in]`）：

| 参数 | 形状 | 说明 |
|---|---|---|
| `q_proj.weight` | `[8192, 2048]` | 包括 4096 维 query 与对应 4096 维 gate，因此不是 `[4096,2048]` |
| `k_proj.weight` | `[512, 2048]` | 2 × 256 |
| `v_proj.weight` | `[512, 2048]` | 2 × 256 |
| `o_proj.weight` | `[2048, 4096]` | 回到 hidden=2048 |
| `q_norm.weight` / `k_norm.weight` | 各 `[256]` | head 内归一化 |

RoPE 配置：`rope_theta=1e7`，`rope_type=qwen3_vl`，`partial_rotary_factor=0.25`，`mrope_section=[11,11,10]`。`max_position_embeddings=262144` 是模型配置上限，**这次实际训练长度仍是 8192**，不能据此声称已完成 256K 长上下文训练。

### 3.2 KDA：36 层

| 参数 / 配置 | 实际值或权重形状 |
|---|---|
| key heads / value heads | 16 / 32 |
| key / value head dim | 128 / 128 |
| Q / K projection | 各 `[2048,2048]` |
| V projection | `[4096,2048]` |
| Q / K depthwise convolution | 各 `[2048,1,4]` |
| V depthwise convolution | `[4096,1,4]` |
| convolution activation | SiLU |
| decay/gate 低秩路径 `f_a_proj` / `f_b_proj` | `[128,2048]` / `[4096,128]` |
| `b_proj.weight` | `[32,2048]` |
| full-rank output gate `g_proj.weight` | `[4096,2048]` |
| `o_proj.weight` | `[2048,4096]` |
| `A_log` / `dt_bias` | `[32]` / `[4096]` |
| `o_norm.weight` | `[128]`，zero-centered RMSNorm，epsilon=1e-6 |
| `use_full_rank_gate` | True |
| `gate_lower_bound` | -5.0 |
| `conv_compile_boundary` | False |

Q/K 的 16 组 head 在计算中扩展到 32 组，与 value heads 对应。这里的 full-rank gate 指输出门 `g_proj`；不意味着 `f_a_proj → f_b_proj` 也改成单个 full-rank 矩阵。

### 3.3 MoE 与 QB

每层 256 个 routed experts，token 选择其中 8 个；另有 1 个始终参与的 shared expert。三塔里的“token”分别对应它们自己的 token/concept 位置。

单个 expert 为 SwiGLU：两条 `2048 → 512` 投影与一条 `512 → 2048` 投影，无 bias，参数量为：

```text
3 × 2048 × 512 = 3,145,728
48 层全部 routed experts = 48 × 256 × 3,145,728 = 38,654,705,664
48 层 shared experts = 48 × 1 × 3,145,728 = 150,994,944
```

| 配置 | 值 / 含义 |
|---|---|
| router 权重 | 每层 `[256,2048]`，无可训练线性 bias |
| router 计算精度 | FP32 |
| 打分 | sigmoid |
| Top-K 概率归一化 | 开启 |
| router scaling factor | 2.827289 |
| 分组限制 | `n_group=1, topk_group=1` |
| 负载均衡 | `NoAuxRouterConfig`，`bias_update_method=quantile` |
| quantile bins | 1000 |
| aux balancing loss | 关闭，`balancing_loss_cfg=None` |
| router Z-loss | 关闭，`z_loss_cfg=None` |
| `router_bias_update_speed` | 0.0；这是旧 sign-update 参数，不代表 QB 关闭 |
| expert backend | SonicMoE |
| routing / rounding | `general` / `nearest`，rounding quantum=128 |
| shared expert gate | 关闭 |

QB 在本步固定 correction bias，累计有效位置的直方图，步末跨数据并行组归并，恢复下一步使用的分位数 bias。PR #237 将 objective-valid mask 传给 router，排除不参与相应训练目标的 token（包括 padding），而非仅按几何上的非 padding 位置统计。该 correction bias 是由 QB 更新的状态，不等于 router 线性层的可训练 bias。

### 3.4 NCP、VQ 与概念预测

| 项目 | 配置 |
|---|---|
| 三塔深度 | 12 / 24 / 12 |
| concept chunk size | 4 |
| chunk merge | meanpooling |
| shift feature | True，按文档边界进行 shift / repeat |
| main-stream VQ | True |
| codebook 数量 | 32 |
| 每个 codebook entries | 128 |
| 每个 code 向量维度 | 2048 / 32 = 64 |
| 全部 codebook 参数 | 32 × 128 × 64 = 262,144 |
| prediction heads | 32 个 `2048 → 128` 线性头，带 bias |
| prediction heads 参数 | 32 × (2048 × 128 + 128) = 8,392,704 |
| codebook decode | `raw_logits` |
| commitment cost | 0.25 |
| VQ / HLM loss weight | 1.0 / 1.0 |
| detach HLM target | True |
| MTP | 关闭，`mtp_config=None` |

VQ teacher 来自 encoder 的 4 条 stream 取均值，再按 4-token chunk 合并；PR #237 的 teacher meanpooling 仅对 chunk 内 objective-valid token 求均值。当前 GR 版本的 VQ 输入被 detach。codebook 的最近邻选择使用各 64 维子向量的 L2 距离。

Predictor 的 32 个输出头各产生 128 个 logits；`raw_logits` 模式直接用 logits 加权 codebook 向量，再拼成 2048 维概念向量。这里没有隐含的 softmax，也不是 hard-top1 解码。

HLM 是预测下一个 concept 的归一化向量 MSE，**不是额外的词表交叉熵**。末尾没有 successor 的 concept、跨文档位置及无效位置由对应 mask 排除。

### 3.5 GR

| 项目 | 配置 / 形状 |
|---|---|
| residual branches | 4，每条宽 2048 |
| controller | `hidden_size // 8 = 256` |
| branch norm gamma | `[4,2048]`，有效 gain 为 `1 + gamma` |
| `down.weight` | `[256,8192]` |
| `up.weight` | `[8192,256]` |
| `write_gate.weight` | `[4,8192]`；最终 read-only GR 没有这一项 |
| epsilon / init std | 1e-6 / 0.02 |
| compile route / fused read | True / True |
| eager fallback | False |
| route / write checkpoint | True / True |
| cache flat / cache scales | False / True |

GR read 对每条 branch 做 RMS 归一化，将 4 条 stream 拼成 8192 维，经 controller 产生逐 branch、逐 hidden 维 gate，再加权读取为 2048 维。write 使用 `2 × sigmoid(...)` 生成每条 branch 的写入系数，将子层输出写回 4 条 residual stream。

共有 48 个层内 GR block（encoder/decoder 各 12 层，每层 attention 和 MoE 各一个），以及 1 个 `prediction_gr`、1 个 read-only `final_gr`。GR 总参数量为 211,730,432。

## 4. LongCat n-gram：原版 √D 路径

### 4.1 容量与表形状

本次使用预算模式 `table_parameter_budget=20_000_000_000`，不使用 `vocab_size_ratio=78`。两种容量模式不能同时启用。

| 项目 | 值 |
|---|---|
| n-gram orders | 2、3、4 |
| 每阶子表数 | 4 |
| 总子表数 | 12 |
| 每行维度 | 176 |
| 每 token 查到的行元素总数 | 12 × 176 = 2112 |
| 每个子表后投影 | `176 → 2048`，无 bias |
| 总逻辑行数 | 113,636,352 |
| 大表参数量 | 19,999,997,952 |
| 12 个投影参数量 | 4,325,376 |
| LongCat 总增量 | 20,004,323,328 |

逻辑子表行数如下；这些是实现计算出的偏移行数，不能默认称为“12 个质数大小的表”。

| 阶数 | 子表 1 | 子表 2 | 子表 3 | 子表 4 |
|---|---:|---:|---:|---:|
| 2-gram | 9,469,685 | 9,469,687 | 9,469,689 | 9,469,691 |
| 3-gram | 9,469,693 | 9,469,695 | 9,469,697 | 9,469,699 |
| 4-gram | 9,469,701 | 9,469,703 | 9,469,705 | 9,469,707 |

计算规则为 `base=(budget // width - count²) // count`，第 i 张表行数 `base + 2i + 1`，其中 i 从 0 开始。实际表参数略小于 20B，是整数行数向下取整的结果。

### 4.2 Hash 与输入融合

以模型词表大小 `V=248320` 为多项式 hash 的固定基数。某阶 n、某表 M 的地址逻辑为：

```text
h(t) = [token(t) + V·token(t-1) + ... + V^(n-1)·token(t-n+1)] mod M
```

实现逐步取模以控制整数范围，并加上子表 offset，映射到合并存储的大表。显式文档起点和 EOS 后的位置重置历史，避免把 OBFD 拼在一起的不同文档混成跨文档 n-gram。

融合公式与原版平均相加顺序一致：

```text
x = sqrt(2048) × [token_embedding + Σ(i=1..12) projection_i(table_i[h_i])] / 13
```

因此 `sqrt_hidden` 的放大倍数是 `sqrt(2048) ≈ 45.2548`，分母是 `1+12=13`。这一路没有新增 LayerNorm；`norm_epsilon=1e-5` 虽在通用配置内，但 sqrt-hidden 模式下 `output_norm` 是 Identity。

LongCat 在输入端、GR stream 扩展前融合一次，不是在 48 层各放一套表，也不把模型 hidden size 改成 2112。

### 4.3 存储与训练

大表采用 owner-row 分片，表权重为 FP32；请求由持有相应行的 owner 处理。逻辑参数量统计按全局表计算，不能把每卡局部分片再次相乘成另一份模型。

两种实验中大表均使用 AdamW：LR multiplier=5，WD=0，独立梯度裁剪。12 个小投影在全 AdamW 实验中用 AdamW，在本次 Muon 实验中归入 Muon 矩阵组，LR 为主干 LR，WD=0.1。

`warm_start_from_vanilla=False`，本次按随机初始化训练，不是先训练无 n-gram 模型再插表。当前这份优化器对照配方要求 `LONGCAT_NGRAM=1`；把开关改为 0 会报错，避免对照组意外变成不同架构。

## 5. 参数量复算与 A4B 的含义

以下按 1,222 个可训练张量逐项汇总，并由当前 meta 模型复算核对；算法与 WD 的完整汇总见第 8.3–8.7 节。

| 模块 | 参数量 |
|---|---:|
| 全部 routed experts | 38,654,705,664 |
| 全部 shared experts | 150,994,944 |
| Attention：KDA/GQA 全部投影、卷积、gate、norm 等 | 1,567,125,120 |
| MoE routers | 25,165,824 |
| GR 控制器与 branch norms | 211,730,432 |
| Predictor 普通层 norm | 98,304 |
| Token embedding | 508,559,360 |
| LM head | 508,559,360 |
| 32 个 concept prediction heads | 8,392,704 |
| VQ codebooks | 262,144 |
| **不含 LongCat 小计** | **41,635,593,856** |
| LongCat 大表 | 19,999,997,952 |
| LongCat 投影 | 4,325,376 |
| **总计** | **61,639,917,184** |

“A4B”是约数。若按常见静态口径，把 routed expert 参数按 `8/256` 折算、保留其他主干参数，则：

```text
不含 LongCat 的折算激活参数
= 41,635,593,856 - 38,654,705,664 + 38,654,705,664 × 8/256
= 4,188,847,744

加上 LongCat 投影后 = 4,193,173,120
```

大表每 token 仅查 12 行、共 2112 个行元素，不是每 token 密集计算整张 20B 表。上述 A4B 口径也保留完整 embedding/head 参数，且没有按 predictor 的 1/4 序列分辨率折算，因此它是参数口径说明，**不是严格的每原始 token FLOPs、访存量或实际显存估算**。

## 6. 初始化与数值精度

### 6.1 初始化策略

| 对象 | 初始化 |
|---|---|
| Token embedding `[248320,2048]` | Normal(mean=0, std=0.02) |
| Untied LM head `[248320,2048]` | Normal(mean=0, std=0.02)，与 embedding 不共享参数 |
| 普通 attention / expert / router 线性权重 | 通用初始化 Normal(0, 0.02) |
| KDA Q/K/V short convolution 权重 | 通用权重初始化 Normal(0, 0.02) |
| 普通存在的 bias | 0；多数主干投影没有 bias |
| zero-centered RMSNorm gamma | 0，有效 gain=1+gamma=1 |
| GR branch gamma | 0，有效 gain=1；独立的 GR 参数策略 |
| GR down / up / write gate | Normal(0, 0.02) |
| Concept prediction heads | 权重 Normal(0,0.02)，bias=0 |
| VQ codebooks | Normal(0,0.02)，默认不是 truncated normal |
| LongCat 大表与投影 | std=0.02；大表 seed=1234 |
| KDA `A_log` | 0 |
| KDA `dt_bias` | 对 LogUniform[0.001,0.1] 采样的 dt 做 inverse-softplus |
| HLM target/pred norm | epsilon=1e-6，`elementwise_affine=False`，无可训练 gain |

所核对的初始化路径没有对普通输出投影另加 `1/sqrt(2L)` 的深度缩放。不能把其他仓库配方的初始化规则直接带入这里。

zero-centered gamma 做 WD 时衰减的是存储参数 gamma，使有效 gain 趋向 1，而不是把有效 gain 整体往 0 衰减。本版本对普通 norm 与 GR branch norm 均显式设置 WD=0.1。规范化参数名的 override 同时适用于普通和 checkpoint 包装后的模型。

### 6.2 运行精度

| 项目 | 配置 / 实现 |
|---|---|
| FSDP 前向参数 dtype | BF16 |
| FSDP reduce dtype | BF16 |
| 梯度范数计算 | FP32 |
| Router logits 计算 | FP32 |
| LongCat owner table | FP32 |
| KDA A_log / dt_bias 创建精度 | FP32 |
| Muon EMA momentum | FP32 |
| Muon 正交化 | FP32 norm → FP16 五步迭代 → FP32 输出 |
| Muon 形状系数 / 0.18 / LR 缩放 | 依次在 FP32 执行 |
| FP8 | 未启用 |
| `fp32_lm_head` | False |

FSDP 的 BF16 配置描述前向物化和梯度归约策略，不能据此假设所有长期持有参数、优化器状态和特殊 buffer 都是 BF16。

## 7. 损失函数与监督范围

总损失由下列部分组成：

```text
L = L_token_CE + 1e-5 × L_logits_Z + 1.0 × L_VQ + 1.0 × L_HLM
```

其中 LM head 返回的损失已经包含 logits Z-loss；统计时不能把它重复加一次。VQ 内部为 codebook MSE + `0.25 × commitment MSE`，带各自 stop-gradient；本 GR 版本的 VQ 输入 teacher 已 detach。HLM 对预测向量做 RMS norm 后与下一 concept target 求 MSE，target detach。

| 配置 | 值 |
|---|---|
| CE mode / chunk size | chunk / 4096 |
| CE kernel | flash_attn |
| loss reduction | token |
| ignore index | -100 |
| chunk inplace backward | MBS>1 时开启，本次 MBS8 为 True |
| logits Z-loss alpha | 1e-5 |
| router Z-loss / aux balancing loss | 均关闭 |

CE 以有效监督 token 做全局归一化，NCP 辅助损失使用与 LM 对应的全局 token 权重和有效 concept mask。**GBS×8192 是输入槽位预算，不等于参与 CE 的 target 数**；对话 prompt、slots 的非目标部分、padding 等可以输入模型但 label=-100。

## 8. 本次 Muon 优化器详细配置

### 8.1 Muon 配方的基础设置与 AdamW 子组

| 配置 | 值 |
|---|---|
| 普通参数峰值 LR | 5e-4 |
| 普通矩阵 WD | 0.1 |
| embedding / LM head WD | 0 / 0 |
| 默认 1D / bias WD | 0；norm gamma 显式 override 为 0.1 |
| AdamW betas | (0.9, 0.95) |
| AdamW eps | 1e-8 |
| max grad norm | 1.0 |
| foreach | True |
| fused grad clip | False |
| skip grad norm threshold | None，没有另设有限大梯度跳步阈值 |
| optimizer CPU swap/offload | 未启用 |

主干梯度与 LongCat 大表梯度按 `separate` 策略分别裁剪，阈值均使用 max_grad_norm=1.0。大表不应与主干混成一个总 norm 后共同缩放。

### 8.2 Muon 组

| 配置 | 值 |
|---|---|
| momentum type | EMA |
| momentum beta | 0.95 |
| Nesterov | True |
| orthogonalization | `fp16_polar_express_5` |
| NS epsilon | 1e-7 |
| adjust LR | `rms_norm` |
| extra scale factor | **0.18** |
| FP32 update scaling | True |
| FSDP Muon all-to-all | True |
| clip mode | all；不只裁 Muon 矩阵 |
| AdamW fallback / embedding / head LR | 都是 5e-4 |
| legacy momentum policy | error，不能默默换用旧 momentum 状态 |

以当前裁剪后的梯度 g 为例，核心计算关系为：

```text
m_t = 0.95 m_(t-1) + 0.05 g_t
d_t = 0.05 g_t + 0.95 m_t                       # Nesterov EMA
O_t = PolarExpress5(d_t)                       # 近似正交化
q_t = 0.18 × sqrt(max(fan_out, fan_in)) × O_t
W_(t+1) = (1 - lr_t × weight_decay) W_t - lr_t × q_t
```

0.18 是更新方向的额外缩放系数，不是把配置中的主干 LR 改为 `5e-4×0.18`，也不等于实际每个张量的更新 RMS 必然精确等于 AdamW。应通过 q/u/r/w 实测比较是否对齐。

融合专家参数在 Muon 中按完整逻辑 expert 矩阵分别做 norm/正交化，而不是把 256 个专家视为一张大矩阵。分片通信的用途是恢复所需逻辑矩阵更新。

### 8.3 哪些参数用 Muon，哪些用 AdamW

以下从本次 D48 meta 模型的真实参数及 `MuonConfig.build` 分组得到，并应用 `configure_ngram_optimizer` 后汇总；没有分配 61B 参数存储或启动训练。
覆盖 **1,222 个可训练张量 / 61,639,917,184 个参数**。回归测试还核对普通/带 checkpoint 两种模型的分组，以及全 AdamW 配方与 Muon 配方逐参数 LR、WD 完全相同。

| 参数类别 | 本次 Muon 配方使用的算法 | Weight decay | 峰值 LR |
|---|---|---:|---:|
| GQA Q/K/V/O 投影（Q 投影含 output gate） | Muon | 0.1 | 5e-4 |
| KDA Q/K/V/O 投影、g/b/f_a/f_b 投影 | Muon | 0.1 | 5e-4 |
| routed expert 的 fused_w1w3 / fused_w2 | Muon，按逻辑 expert 矩阵处理 | 0.1 | 5e-4 |
| shared expert 的 gate/up/down 投影 | Muon | 0.1 | 5e-4 |
| 32 个 concept prediction-head 权重 | Muon | 0.1 | 5e-4 |
| LongCat 12 个 176→2048 投影 | Muon | 0.1 | 5e-4 |
| token embedding、LM head | AdamW | 0 | 5e-4 |
| LongCat 合并大表 | AdamW | 0 | **2.5e-3** |
| 每层 MoE router 的 gate.weight | AdamW | 0.1 | 5e-4 |
| KDA Q/K/V short-convolution 权重 | AdamW | 0.1 | 5e-4 |
| VQ codebooks | AdamW | 0.1 | 5e-4 |
| Predictor input/post-attention norm gamma | AdamW | 0.1 | 5e-4 |
| GQA Q/K norm、KDA output norm gamma | AdamW | 0.1 | 5e-4 |
| 所有 GR down/up/write-gate 矩阵 | AdamW | 0.1 | 5e-4 |
| 所有 GR branch norm gamma | AdamW | **0.1** | 5e-4 |
| KDA A_log、dt_bias；prediction-head bias | AdamW | 0 | 5e-4 |

`shared_experts.gate_proj` 是共享专家 SwiGLU 的投影，使用 Muon；`layers.*.gate` 是 MoE router，使用 AdamW。本模型没有 shared-expert gate。
GR 参数包括 encoder/decoder 的 attn_gr / mlp_gr，以及 prediction_gr / final_gr；final_gr 只有 read，没有 write_gate。
Encoder/decoder 普通 input/post-attention norm 已被 GR read 替代，根级 norm 为 Identity；HLM norm 无可训练 affine 参数，因此这些位置没有遗漏的可训练 gamma。
QB correction bias、histogram 等属于路由状态，不是由优化器更新的可训练参数，不列入本表。

Muon 参数的 0.18 是正交化后更新方向的额外缩放；表内 LR 是实际参数组学习率，不把 0.18 乘进 LR 或 WD。
AdamW 子组使用 betas=(0.9,0.95)、eps=1e-8；全 AdamW 对照中，以上所有参数都使用 AdamW，LR/WD 保持一致。

### 8.4 按算法 / WD / LR 汇总

| 实际算法 | Weight decay | 峰值 LR | 张量数 | 参数量 |
|---|---:|---:|---:|---:|
| adamw | 0 | 0.0005 | 106 | 1,017,271,424 |
| adamw | 0 | 0.0025 | 1 | 19,999,997,952 |
| adamw | 0.1 | 0.0005 | 495 | 238,447,104 |
| muon | 0.1 | 0.0005 | 620 | 40,384,200,704 |
| **合计** | | | **1,222** | **61,639,917,184** |

### 8.5 单独按 weight decay 汇总

| Weight decay | 张量数 | 参数量 | 适用范围 |
|---|---:|---:|---|
| 0 | 107 | 21,017,269,376 | embedding、LM head、LongCat 表、KDA A_log/dt_bias、prediction-head bias |
| 0.1 | 1,115 | 40,622,647,808 | 其余本模型可训练参数，包括所有存在的 norm gamma、router、GR 矩阵、卷积和 codebooks |

衰减以解耦形式作用于存储参数：`W ← (1 - group_lr × weight_decay) W - group_lr × update_direction`。
zero-centered norm 的有效 gain 是 `1 + gamma`；WD 作用于 gamma，使有效 gain 趋向 1，不是将 `1 + gamma` 整体衰减到 0。

本分支 PR #237 的配方显式将 GR norm WD 设为 0.1，覆盖 GR 模块本身的 WD=0 默认值。本次改动还规范化 checkpoint/compile wrapper 插入的参数名，避免 router/norm regex 失效。
`param_overrides` 对单个名字按插入顺序取第一个匹配；显式 WD 覆盖模块策略和类别默认值。不能只看到 one_d_weight_decay=0，就推断所有一维 norm 的 WD 都为 0。

### 8.6 完整参数名称、形状及 WD 清单

`*` 仅代表层、子表或 codebook 的编号，同一行合并相同 shape 和分组设置的参数；以下两张表完整覆盖上面 1,222 个张量。
全局形状是分片前逻辑形状；ngram table 是 12 子表的合并存储。LR 为峰值，warmup/cosine 中按实际参数组同步变化，LongCat 表始终为主干的 5 倍。

#### 8.6.1 Muon 参数

| 参数名称 | 全局形状 | 张量数 | 参数量 | WD | 峰值 LR |
|---|---|---:|---:|---:|---:|
| `layers.*.experts.fused_w1w3.weight` | `[262144, 2048]` | 48 | 25,769,803,776 | 0.1 | 0.0005 |
| `layers.*.experts.fused_w2.weight` | `[524288, 512]` | 48 | 12,884,901,888 | 0.1 | 0.0005 |
| `layers.*.self_attn.b_proj.weight` | `[32, 2048]` | 36 | 2,359,296 | 0.1 | 0.0005 |
| `layers.*.self_attn.f_a_proj.weight` | `[128, 2048]` | 36 | 9,437,184 | 0.1 | 0.0005 |
| `layers.*.self_attn.f_b_proj.weight` | `[4096, 128]` | 36 | 18,874,368 | 0.1 | 0.0005 |
| `layers.*.self_attn.g_proj.weight` | `[4096, 2048]` | 36 | 301,989,888 | 0.1 | 0.0005 |
| `layers.*.self_attn.k_proj.weight` | `[512, 2048]` | 12 | 12,582,912 | 0.1 | 0.0005 |
| `layers.*.self_attn.k_proj.weight` | `[2048, 2048]` | 36 | 150,994,944 | 0.1 | 0.0005 |
| `layers.*.self_attn.o_proj.weight` | `[2048, 4096]` | 48 | 402,653,184 | 0.1 | 0.0005 |
| `layers.*.self_attn.q_proj.weight` | `[2048, 2048]` | 36 | 150,994,944 | 0.1 | 0.0005 |
| `layers.*.self_attn.q_proj.weight` | `[8192, 2048]` | 12 | 201,326,592 | 0.1 | 0.0005 |
| `layers.*.self_attn.v_proj.weight` | `[512, 2048]` | 12 | 12,582,912 | 0.1 | 0.0005 |
| `layers.*.self_attn.v_proj.weight` | `[4096, 2048]` | 36 | 301,989,888 | 0.1 | 0.0005 |
| `layers.*.shared_experts.down_proj.weight` | `[2048, 512]` | 48 | 50,331,648 | 0.1 | 0.0005 |
| `layers.*.shared_experts.gate_proj.weight` | `[512, 2048]` | 48 | 50,331,648 | 0.1 | 0.0005 |
| `layers.*.shared_experts.up_proj.weight` | `[512, 2048]` | 48 | 50,331,648 | 0.1 | 0.0005 |
| `longcat_ngram.projections.*.weight` | `[2048, 176]` | 12 | 4,325,376 | 0.1 | 0.0005 |
| `prediction_heads.*.weight` | `[128, 2048]` | 32 | 8,388,608 | 0.1 | 0.0005 |

#### 8.6.2 AdamW 参数

| 参数名称 | 全局形状 | 张量数 | 参数量 | WD | 峰值 LR |
|---|---|---:|---:|---:|---:|
| `concept_quantizer.codebook.*` | `[128, 64]` | 32 | 262,144 | 0.1 | 0.0005 |
| `embed_tokens.weight` | `[248320, 2048]` | 1 | 508,559,360 | 0 | 0.0005 |
| `final_gr.down.weight` | `[256, 8192]` | 1 | 2,097,152 | 0.1 | 0.0005 |
| `final_gr.norm` | `[4, 2048]` | 1 | 8,192 | 0.1 | 0.0005 |
| `final_gr.up.weight` | `[8192, 256]` | 1 | 2,097,152 | 0.1 | 0.0005 |
| `layers.*.attn_gr.down.weight` | `[256, 8192]` | 24 | 50,331,648 | 0.1 | 0.0005 |
| `layers.*.attn_gr.norm` | `[4, 2048]` | 24 | 196,608 | 0.1 | 0.0005 |
| `layers.*.attn_gr.up.weight` | `[8192, 256]` | 24 | 50,331,648 | 0.1 | 0.0005 |
| `layers.*.attn_gr.write_gate.weight` | `[4, 8192]` | 24 | 786,432 | 0.1 | 0.0005 |
| `layers.*.gate.weight` | `[256, 2048]` | 48 | 25,165,824 | 0.1 | 0.0005 |
| `layers.*.input_layernorm.weight` | `[2048]` | 24 | 49,152 | 0.1 | 0.0005 |
| `layers.*.mlp_gr.down.weight` | `[256, 8192]` | 24 | 50,331,648 | 0.1 | 0.0005 |
| `layers.*.mlp_gr.norm` | `[4, 2048]` | 24 | 196,608 | 0.1 | 0.0005 |
| `layers.*.mlp_gr.up.weight` | `[8192, 256]` | 24 | 50,331,648 | 0.1 | 0.0005 |
| `layers.*.mlp_gr.write_gate.weight` | `[4, 8192]` | 24 | 786,432 | 0.1 | 0.0005 |
| `layers.*.post_attention_layernorm.weight` | `[2048]` | 24 | 49,152 | 0.1 | 0.0005 |
| `layers.*.self_attn.A_log` | `[32]` | 36 | 1,152 | 0 | 0.0005 |
| `layers.*.self_attn.dt_bias` | `[4096]` | 36 | 147,456 | 0 | 0.0005 |
| `layers.*.self_attn.k_conv1d.weight` | `[2048, 1, 4]` | 36 | 294,912 | 0.1 | 0.0005 |
| `layers.*.self_attn.k_norm.weight` | `[256]` | 12 | 3,072 | 0.1 | 0.0005 |
| `layers.*.self_attn.o_norm.weight` | `[128]` | 36 | 4,608 | 0.1 | 0.0005 |
| `layers.*.self_attn.q_conv1d.weight` | `[2048, 1, 4]` | 36 | 294,912 | 0.1 | 0.0005 |
| `layers.*.self_attn.q_norm.weight` | `[256]` | 12 | 3,072 | 0.1 | 0.0005 |
| `layers.*.self_attn.v_conv1d.weight` | `[4096, 1, 4]` | 36 | 589,824 | 0.1 | 0.0005 |
| `lm_head.weight` | `[248320, 2048]` | 1 | 508,559,360 | 0 | 0.0005 |
| `longcat_ngram.table.weight` | `[113636352, 176]` | 1 | 19,999,997,952 | 0 | 0.0025 |
| `prediction_gr.down.weight` | `[256, 8192]` | 1 | 2,097,152 | 0.1 | 0.0005 |
| `prediction_gr.norm` | `[4, 2048]` | 1 | 8,192 | 0.1 | 0.0005 |
| `prediction_gr.up.weight` | `[8192, 256]` | 1 | 2,097,152 | 0.1 | 0.0005 |
| `prediction_gr.write_gate.weight` | `[4, 8192]` | 1 | 32,768 | 0.1 | 0.0005 |
| `prediction_heads.*.bias` | `[128]` | 32 | 4,096 | 0 | 0.0005 |

### 8.7 训练时复核

每次运行写入 `WORK_DIR/<exp目录>/optimizer-metrics/parameters.json`，逐参数保存规范名字、shape、实际算法、WD、LR multiplier 和 Muon extra scale。
`updates.jsonl` 保存实际更新的 q/u/r/w 与各参数组学习率；第 1 步 LR=0 时 q 仍有意义，u/r 为 0。
本配方的回归检查涵盖 checkpoint 分组、共享参数冲突、LM-head 策略、DCP 恢复及内科不改变参数/状态。新的 GPU 运行应保存自己的参数清单，不能用旧实验分组代替验收。

运行时以本次 `optimizer-metrics/parameters.json` 核对上述分组，不使用其他配方的参数清单替代。

## 9. LR、GBS、warmup 与 100B 步数

### 9.1 预算复算

```text
每 optimizer step 输入槽位 = GBS × sequence_length
                           = 2048 × 8192
                           = 16,777,216

总 step = ceil(100,000,000,000 / 16,777,216) = 5,961
实际计划槽位 = 5,961 × 16,777,216 = 100,008,984,576
warmup 槽位 = 600 × 16,777,216 = 10,066,329,600
```

只要 GBS 和 sequence length 不变，128 卡与 256 卡的总 optimizer step 都为 5,961。变的是每卡数据量与累积次数。

| 几何 | 每卡每 optimizer step 序列数 | intra-layer microbatch | 每卡 microbatch 组数 |
|---|---:|---:|---:|
| **本次 Muon 脚本默认：256 卡** | **8** | **2** | **4** |
| 若在 Muon 启动时指定 MBS8：256 卡 | 8 | 8 | 1 |
| 若后续配置为 128 卡、MBS8 | 16 | 8 | 2 |
| 若后续配置为 128 卡、MBS2 | 16 | 2 | 8 |

此处 `INTRA_LAYER_MICRO_BATCH` 控制 NCP tower 内部成组处理；运行记录中的 dataloader local batch 可以仍是 GBS/world。不要把二者都不加区分地叫作 MBS。

### 9.2 Schedule

采用显式 horizon 的 warmup + cosine：`initial_step=0`、`warmup_steps=600`、`decay_steps=5961`、`lr_min=5e-5`。resolved config 中还可能显示默认 `warmup_ratio=0.03`，但明确的 `warmup_steps=600` 优先，实际不是 3% warmup。

设 s 为本次更新前已完成的 optimizer updates 数，普通参数 LR 为：

```text
0 <= s <= 600:
    lr(s) = 5e-4 × s/600

600 < s <= 5961:
    lr(s) = 5e-5 + (5e-4 - 5e-5) × [1 + cos(pi × (s-600)/(5961-600))]/2
```

LongCat 大表的 LR 和 floor 都乘 5。该 scheduler 在 optimizer update 后前进，因此人类日志的第 1 次更新使用 s=0、LR=0；s=600 时到峰值，最后一次实际更新对应 s=5960，接近 floor，完成后 scheduler 到 s=5961。首步 u/r 为 0 不代表没有计算梯度。

若只用 `TOTAL_STEP` 缩短调试运行，schedule horizon 仍由 `TRAIN_TOKENS`、GBS、sequence length 计算；不要误以为 3-step smoke 会将整条 cosine 压缩到 3 步。

## 10. 数据、tokenizer、wrapper、mask 与 OBFD

### 10.1 原始池和配方

| 项目 | 路径 / 值 |
|---|---|
| 原始训练数据池 | `/mnt/shared-storage-user/linzhouhan/public_data/bucketing_500b_nql_20261126_v2` |
| 配方 | 同目录 `J20-08.json` |
| source 粒度 | 240 个 category × quality source，收集全部长度桶 |
| 原始非空 JSONL 文件 | 30,385；另有 113 个空文件被跳过 |
| 实际训练 tokenizer | `.../megatron_qwen35_8192/tokenizer/Qwen3.5-0.8B-Base`，完整路径见附录 |
| 模型 vocab size | 248320 |
| 实际数据 EOS / pad ID | 248044 / 248044 |
| BOS | 不自动添加 |

J20-08 声明的一级配比：Code 41.990465%，Math 7.434476%，STEM(non-Math) 20.406199%，Others 30.168860%。完整的 240-source 权重以配方 `train` 字段为准，不在这里重写一份可能漂移的清单。

配方文件自身记录 `training_tokens=100000071680`、旧 EOS=151643 和旧 tokenizer 哈希。这些是上游配方的历史计数/元信息；本实验读取原始文本，用上述 Qwen3.5 tokenizer 重新编码，并按 100B 输入槽位设置 horizon。不能混用两个 tokenizer 的 token 总数。

配方 `status=proposed_from_joint_fit_not_validated` 是上游对数据配比的标注，不意味着已经通过本次 61BA4B 的效果验证。

### 10.2 仓库外数据依赖与启动接口

此提交不包含数据转换、索引生成、在线或离线 reader 的实现。训练配置加载已经存在的数据工程配置文件：

```text
DATALOADER_CONFIG=/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/data/ncp-d48-j20-offline-500b/code-formal/examples/v1/ncp_d48_gr_ngram/offline/config.py
OFFLINE_DATA_MANIFEST=/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/data/ncp-d48-j20-offline-500b/manifest.json
```

两个路径都可以在启动前用同名环境变量覆盖；必须是各训练节点可读的共享路径。
`DATALOADER_CONFIG` 导出继承 `BaseDataloaderConfig` 的 `OfflineOBFDConfig` 类，接受 `manifest_path` 和 `context_length`。脚本只导入这个外部配置及其相对依赖，不将外部工程加入全局 `PYTHONPATH`，不替换本仓库的模型或优化器源码。

外部 reader 输出 XTuner `SequenceContext` 与一次移位的 labels；模型训练阶段不重新分词、render 或 OBFD packing。外部包缺失会明确报错，不自动切换其他 dataloader。
下面的哈希用于记录本次核对的外部读取实现；完整数据产物身份由 manifest、COMPLETE 和 tokenizer 哈希校验。

| 外部文件 | SHA256 |
|---|---|
| `config.py` | `dd5d8460f107623a84eacfd2e893a39b7449a4fdfe2e726ae4ce87d38f0e564e` |
| `reader.py` | `9e0b94467ba6eb90a506c8bcf3ff1e4cf1fbf69db7e5282ffaa3ae469061661e` |

### 10.3 InternTrain 正式预训练的监督与 mask

正式 wrapper 来源固定到 `hero-run-20t-outputs/ylliu-hero20t-r28k-shorttmp-20261006-041626/source`，是 `ylliu/qwen35_9b_zloss_resume60k` 实际使用的正式预训练源码。细节与文件哈希在产物 **`runtime-formal/lock.json`**。不使用统一的 V4 messages renderer。

`runtime-formal/formal-wrapper-policy.json` 固定 21,149 个正式来源规则。优先按 `source_path` / `transforms.source_leaf` 匹配原始来源，其次使用 `format_wrapper.original_entry` 等格式元信息，最后按记录结构回退；沿用来源的 `min_length` 和 `process_func`。

| 记录 / 规则 | 正式预训练 wrapper | 训练目标 |
|---|---|---|
| 普通文本 | `StreamingPretrainTokenizationWrapper` | 正文 next-token prediction |
| 全部为 pretrain role 的 messages | `MultiModalTextOnlyWrapper` | 各条独立文本的预训练监督 |
| user/assistant 对话 | `StreamingMultimodalTextDialogsTokenizationWrapper` | 原生角色 mask；上下文不是全部算 loss |
| S1 / SFT 来源 | `StreamingS1MultiRoundTokenizationWrapper` / `StreamingSFTTokenizationWrapper` | 按正式来源恢复字段并沿用监督规则 |
| prompt + slots | `StreamingBaseFormatTokenizationWrapper` | 只监督 slots；完整 labels 先做一次 next-token shift，再切分 |
| 未指定旧来源规则的新 Code 文本 | `StreamingNvidiaFIMTokenizationWrapper` | NVIDIA FIM，保留原生 causal loss 策略 |

NVIDIA FIM：`fim_rate=0.1`、`fim_spm_rate=0`、`sample_mode=per_document`、`boundary_mode=character`、`loss_policy=causal`、`random_seed=1024`。特殊 token ID 从当前 Qwen3.5 tokenizer 解析；FIM 不应用于对话记录，已知原始来源规则优先于 Code 分类。随机状态在单文件内连续推进，各文件独立重置为 1024，便于并行重跑；不承诺与旧在线任务的随机顺序相同。

普通文本按原生流式方式产出片段；对话/slots 先完整生成监督，再按 8192 连续切分，保留后续片段和短尾。补齐位置 label=-100，`drop_last=False`，全 mask pack 单独统计而不作为有效训练 pack。

### 10.4 OBFD 与训练预算

数据工程使用原生 OBFD，将文档片段按 4-token 对齐后装入 8192 槽位 pack；`drop_last=False` 保留短尾并补齐，padding label=-100。保留独立文档边界，避免 attention、KDA 状态与 LongCat 历史跨文档串联。
8192 是训练 pack 长度；对话和 slots 在完整生成监督后切分，不能把长文的后续监督直接截掉。

500B 固定数据索引共 29,803 个 GBS2048 batch、500,011,368,448 槽位；本次训练使用前 5,961 个 batch、100,008,984,576 槽位。
J20 权重按等长 pack 生效；来源内部先固定随机遍历，再重复引用已有 pack。有效监督 targets、padding、重复采样分别统计，不能将槽位预算理解成唯一正文 token 数。
断点消费游标绑定 manifest、DP world/rank、GBS；改变卡数时不能直接假设旧数据游标兼容。

训练前需由数据工程完成产物并提供匹配的 `manifest.json` / `COMPLETE.json`。数据生成和验收命令不属于本次源码提交。未配置独立验证集，不从训练数据中自动切出 eval。

## 11. 并行、显存与运行设置

| 项目 | 实际 / 默认设置 |
|---|---|
| 本次 Muon 启动脚本默认 world size | 256，可通过节点数覆盖 |
| TP / EP / SP | 1 / 1 / 1 |
| Expert TP | 1 |
| FSDP | 开启，纯 DP 数据几何，参数与 optimizer state 分片 |
| HSDP sharding size | None |
| reshard after forward | True |
| embed reshard after forward | True |
| gradient accumulation no-sync | False |
| recompute ratio | 44/48 ≈ 0.916667 |
| checkpoint preserve RNG | True |
| CPU offload | False |
| 整模型 torch compile | False |
| GR 局部 compile | True；与整模型 compile=False 不冲突 |
| NCP batch/pack towers | MBS>1 时 True |
| pack LM head | MBS>1 时 True |
| SonicMoE merge microbatches | MBS>1 时 True |
| Evaluation config | None，未配置独立验证集周期评测 |
| time / memory profiler | 未开启 |

标准 rjob 启动脚本当前默认 32 节点 × 8 GPU、每节点 96 CPU / 512 GiB，priority=5；镜像默认 `registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20261127_ncp_gr_sonicmoe012`。这些是脚本默认值，不是对 holder 内所有历史启动方式的资源审计。

主干 EP=1 不代表 LongCat 没有通信：owner-row lookup 和 Muon 的 FSDP all-to-all 是另外的通信路径。

## 12. 内科指标与比较方式

### 12.1 优化器 q / u / r / w

`optimizer_metrics.interval=1`，默认每个正常更新步记录逐可训练参数张量指标；当前两个参数清单均有 1,222 个张量和 214 个跨层/结构分组。

| 指标 | 定义 | 是否含 LR / WD |
|---|---|---|
| q | 实际更新方向的 RMS；Muon 在正交化、shape scale、0.18 后采集；AdamW 按实际 moments / bias correction 得到 | 不含 LR，不含 WD |
| u | `lr × q方向` 的 RMS | 含实际 LR，不含 WD |
| r | 实测 `W_after - W_before` 的 RMS | 包含 WD 和真实参数更新/舍入影响 |
| w | 更新前参数 RMS | 参数本身 |

指标是从本优化器路径取得；Muon q 不是将 Adam 的二阶矩公式套到 Muon 上。不能把其他历史实验的 `muon_matrix` 分类名当作实际算法执行证据，应查看本次 `parameters.json` 的 `algorithm` 字段。

主要输出：`<WORK_DIR>/<timestamp>/optimizer-metrics/updates.jsonl`、同目录 `parameters.json`。张量 RMS 使用分片平方和/元素数归并；分组均值采用记录中声明的 reduction。因额外观测开销存在，性能报告应注明内科是否开启。

比较建议：在相同数据/步数下分别看 attention、expert、router、GR、embedding、ngram projection/table 的 q/u/r/w，特别关注 u/w 与 r/w。两组相同峰值 LR 并不保证相同相对更新幅度。

### 12.2 原生 A/B 与 MoE 指标

`collection_mode=training`、groups A/B、`internal_metrics_interval=100`，首步、周期采样与最终步按训练逻辑采集。包含逐参数裁剪前梯度、权重统计、RMSNorm 有效 gain 等；全局 grad norm 随训练步记录。

MoE stability monitor 开启，记录每层 maxvio 与 worst-layer，帮助观察 QB 负载均衡。应同时看 LM CE、logits Z、VQ、HLM，不能只凭合计 loss 判断哪部分变化。

### 12.3 LongCat 专项指标

当前 Muon 配方的 `ngram_metrics_interval=100`，每 100 个 optimizer step 采样一次，取每 rank 第一个 local microbatch 的至多 256 个有效位置；避免将重计算 forward 再计一次。行访问/碰撞窗口保留最近 10 次采样，coverage 按采样累积。此前落盘运行曾设为每 10 步；这里以本次复核的当前配置为准。

| 指标 | 含义 |
|---|---|
| `ngram_2/3/4_rms_ratio` | 对应阶的 4 个投影贡献之和，相对基础 token embedding 的 RMS |
| `first_attention_input_rms_ratio` | 第一层 attention 投影输出相对融合输入的 RMS 比例 |
| sampled coverage percent | 在累计采样中被访问的行占表容量比例 |
| collision percent | 去重真实 n-gram 后，各子表的单表碰撞比例 |
| joint collision percent | 同阶 4 个子表联合地址的碰撞比例 |
| window row visits p50/p90/p99/max | 采样窗口中被访问行的次数分布，包含重复 n-gram 的重复访问 |
| singleton rows percent | 窗口被访问行中只访问 1 次的行占比 |
| top1pct access percent | 各子表窗口内最热的 1% 已访问行占总访问次数的比例 |

行访问分位数的统计总体是窗口内**被访问过的行**，不是把整表未访问行填 0 后计算。上述数据是采样统计，不是每个训练 token 的全量访问计数；没有新增“新行访问比例”指标。coverage 状态可随 checkpoint 保存到 `longcat_ngram_metrics.npz`。

## 13. Checkpoint、恢复与验证范围

| 项目 | 配置 |
|---|---|
| checkpoint interval | 1000 optimizer steps |
| 显式最终 checkpoint | step 5961 |
| maxkeep | 1 |
| HF export interval | None |
| async checkpoint / HF export | False / False |
| strict load | True |
| 正式 launcher auto resume | True；配置本身默认 False，由启动环境覆盖 |
| 显式 checkpoint path | 默认 None，可通过 RESUME_CHECKPOINT 指定 |
| 恢复内容 | optimizer state/args、RNG、dataset、scheduler 均启用 |
| 缺失 optimizer state | error |
| Tracker | JSONL；WandB 默认 offline，project=NCP-MoE |

AdamW 和 Muon 使用各自 work directory 与状态；不能把“结构一致”理解成可直接复用对方 optimizer moments。新版离线 reader 还绑定 manifest 和 DP/GBS 几何，更改卡数时不能假设旧 data cursor 自动兼容。

## 14. 配置入口与复现证据

### 14.1 可覆盖环境变量

| 环境变量 | 当前默认值 / 用途 |
|---|---|
| `OPTIMIZER` | **Muon 专用入口固定 muon**；裸公共入口未指定时才默认 adamw |
| `LONGCAT_NGRAM` | 1；本配方要求开启 |
| `TRAIN_TOKENS` | 100000000000，决定 schedule horizon |
| `GLOBAL_BATCH_SIZE` | 2048 |
| `INTRA_LAYER_MICRO_BATCH` | 本次入口默认 2；需要 MBS8 时显式覆盖为 8 |
| `WARMUP_STEPS` | 600 |
| `MUON_EXTRA_SCALE` | 0.18 |
| `TOTAL_STEP` | 正式默认预算 horizon；可用于缩短运行，不自动改变 schedule horizon |
| `UPDATE_METRICS_INTERVAL` | 1 |
| `NCP_GR_COMPILE_ROUTE` | 1 |
| `DATALOADER_CONFIG` | 仓库外数据读取配置的 Python 文件路径 |
| `OFFLINE_DATA_MANIFEST` | 已准备数据的 manifest 路径 |
| `CHECKPOINT_INTERVAL` | 1000 |
| `WORK_DIR` / `TOKENIZER_PATH` | 由启动环境提供 |
| `RESUME_CHECKPOINT` / `AUTO_RESUME` | 显式恢复与自动恢复控制 |

LR=5e-4、WD 策略、8192 长度、专家数量、NCP 深度、LongCat 176 维/20B 容量在 Python 配置中指定，并非上述每一项都有 shell 开关。若后续调整，要同步保存新的 resolved config。

### 14.2 复现入口

- 模型与训练配置：`examples/v1/ncp_d48_gr_ngram/config.py`。
- Muon 专用入口：`examples/v1/ncp_d48_gr_ngram/rjob_muon.sh`；AdamW 对照入口：同目录 `rjob_adamw.sh`。
- 启动环境：同目录 `env.sh`；实际工作节点入口：`entrypoint.sh`。
- 原生优化器内科：`xtuner/v1/optim/update_metrics.py`；Muon 实际更新采集点：`xtuner/v1/optim/muon.py`。
- 外部数据配置与读取实现：第 10.2 节的固定路径及 SHA256。

实际 tokenizer 完整目录：

```text
/mnt/shared-storage-gpfs2/plm-gpfs/public_data_model/data/dolma3_mix-150B-1025/megatron_qwen35_8192/tokenizer/Qwen3.5-0.8B-Base
```

### 14.3 本配置的回归验证与复现

本次精简版相关回归共 **83 项通过**（优化器与配方检查分批运行）；另验证了真实外部配置加载和启动参数传递，未提交训练任务。覆盖 D48 meta 参数量；AdamW/Muon 逐参数 LR/WD 分组；普通与 checkpoint 包装后的 router、norm、GR 策略；真实更新统计、零 LR、skip、两 rank 分片归约；外部数据配置加载及缺失依赖报错。

在仓库根目录，激活训练环境后执行（该配方测试使用外部配置桩，不依赖数据转换工程）：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m pytest -q -p no:cacheprovider \
  tests/optim/test_update_metrics.py \
  tests/examples/test_ncp_d48_gr_ngram_recipe.py \
  tests/optim/test_muon_router_norm_policy.py \
  tests/optim/test_muon_lm_head_decay.py
```

CPU 测试不替代完整 61B GPU 持续训练与全量数据验收。正式运行保存 `resolved_config.json` 和 `optimizer-metrics/parameters.json`，核对实际分组与本清单一致，并记录启动环境覆盖值、源码提交、tokenizer 和离线 manifest SHA256。
历史 checkpoint 包装曾使普通 norm WD=0.1、router AdamW override 失效；本次修复后应重新核对实际运行记录，不能用旧参数清单代表本配方。
