# D32 NCP-GR + VQ + QB + LongCat：256 卡配方

本目录整理 2026-11-27 正式任务采用的配置与启动脚本，沿用
[`ncp_d32_gr`](../ncp_d32_gr/README.md) 的 E8/P16/D8 模型、VQ/HLM 目标和
sigmoid Quantile Balance 路由。模型与 GR 运行代码共用，256 卡训练参数由本目录维护。
完整架构与参数分类见 [模型规格](../ncp_d32_gr/model_spec.md)，LongCat 语义见
[模块文档](../../../docs/design/model/longcat_ngram.md)。

| 文件 | 职责 |
| --- | --- |
| [`config.py`](config.py) | 组合基础配方，设置本次 LongCat 表预算、HSDP、loss 与 checkpoint 参数 |
| [`env.sh`](env.sh) | 数据、Python 环境、训练和网络默认值 |
| [`rjob.sh`](rjob.sh) | Holder 资源请求与原生 dry-run |
| [`entrypoint.sh`](entrypoint.sh) | 用户身份、节点日志、临时编译缓存与 torchrun |

## 模型与训练参数

| 项目 | 配置 |
| --- | --- |
| NCP / GR | 8 encoder + 16 concept + 8 decoder；四条主流；concept chunk 4 |
| MoE / QB | 128 routed Top-8 + 1 gated shared；FP32 sigmoid；1000-bin quantile bias |
| LongCat | 原版 sqrt(D) 融合；2/3/4-gram，各 4 张子表，宽度 176 |
| 表预算 / 实际参数 | 15,056,021,248 / 15,056,019,264；投影另计 4,325,376 |
| 总参数 | 30,268,919,360 |
| 资源 | 32 节点 × 8 GPU；每节点 96 CPU / 524288 MiB；priority 5 |
| Batch | GBS 2048，序列 8192，ILMB 2，每 rank 4 组梯度累积 |
| FSDP | HSDP32；主干不 reshard；独立 embedding reshard；no-sync；recompute 0 |
| LM loss | packed LM head，CE chunk 8192，in-place backward；logits z-loss 1e-5 |
| 优化器 | 继承 Muon 配方：LR 5e-4，warmup 1600，cosine 至 1e-4；Muon scale 0.2 |
| LongCat 表优化器 | FP32 owner table，AdamW，5× LR，WD 0，与主干分别裁剪 |
| 训练 / 评估 | 16465 步；每 1000 步评估完整 450,076,344 tokens |
| Checkpoint | 同步 native DCP，每 1000 步及最后一步保存，最多保留 2 份 |
| 记录 | JSONL + offline W&B，项目 `NCP-MoE`；内部指标每 100 步，n-gram 每 10 步 |

本次表预算小于基础 `ncp_d32_gr/longcat_config.py` 的全主干预算，不能互换。
历史正式任务的代码为 `cbd6585e`，输出位于
`/mnt/shared-storage-user/linzhouhan/jyhuang/runs/xtuner-ncp/jyhuang-ncp-d32-gr-vq-qb-longcat-dp256-20261127-033538/train`。
该任务已停止；其代码快照、日志与 checkpoint 保存在原位置。本目录使用当前分支代码，
复现历史结果时应同时核对代码版本、数据与 tokenizer 身份。

## 启动

在仓库根目录执行。设置独立的 `JOB_NAME` 和 GPFS1 上的绝对 `WORK_DIR`；
默认 `DRY_RUN=true`，只输出作业规格：

```bash
JOB_NAME=jyhuang-ncp-d32-gr-qb-longcat-dp256-20261127-example \
WORK_DIR=/mnt/shared-storage-user/linzhouhan/jyhuang/runs/xtuner-ncp/d32-gr-qb-longcat-20261127-example/train \
bash examples/v1/ncp_d32_gr_qb_longcat/rjob.sh
```

将示例运行标识改为本次任务的独立标识；正式提交时显式增加 `DRY_RUN=false`。
资源默认使用 `ailab-llmarchitecture` 的 `llmarchitecture_gpu_pool`，
通过 Holder 提供的 `DIRECT_POOL_*`、`MASTER_ADDR` 和 `MASTER_PORT` 启动。
输出布局为 `$WORK_DIR/node-logs/node-<node-rank>-<run-id>.log`，
trainer 在 `$WORK_DIR/<timestamp>/` 下保存 rank 日志、评估、W&B 与 checkpoint。

`env.sh` 中的数据路径指向已审计的 A276 准备产物；启动脚本不生成数据。
`TRAIN_ENV` 指向现有训练环境，镜像与该环境沿用本次正式任务。
网卡默认 `brainpf0`，IB 使用 8 张物理 HCA；在其他网络部署上需显式调整。
提交环境中的常规 recipe 参数通过白名单传递，其他 worker 选项使用 `-e`，例如：

```bash
JOB_NAME=jyhuang-ncp-d32-gr-qb-longcat-screen-20261127-example \
WORK_DIR=/mnt/shared-storage-user/linzhouhan/jyhuang/runs/xtuner-ncp/d32-gr-qb-longcat-screen-20261127-example/train \
bash examples/v1/ncp_d32_gr_qb_longcat/rjob.sh -e TOTAL_STEP=12 -e EVAL_INTERVAL=0
```

这仍是完整 256 卡配置，只缩短训练；最后一步仍保存 checkpoint。
`AUTO_RESUME=1` 默认从指定 `WORK_DIR` 中最新的 native checkpoint 恢复模型、优化器、
数据加载器、scheduler 和各 rank RNG。新任务使用全新输出目录；续跑使用原目录。
W&B 凭据由独立同步环境提供，不写入配置或提交命令。
