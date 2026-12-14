# InternTrain 接入与对照证据

PR #214 直接基于 master，交付 H 原生数据读取接入、索引、监督标签、消费游标与分布式保存恢复、相关测试，以及执行 CI 所需的任务查询与清理修复（原 #215）。审阅和合入本 PR 即可取得这些改动，不依赖 #215 或 #216。E5 模型、YaRN、Muon 和 LR 扩展不属于通用在线读取器，留在 #216 独立审阅。

## 当前实现

入口为 `xtuner.v1.datasets.interntrain.HNativeDataloaderConfig`。默认 profile 为 `provider_pr2_v4_replay_v1`：普通文本使用提供方原生分块 tokenizer、文档 EOS、cut packing；replay 使用保留的 V4 渲染与监督区间。loader 的 padding ID 0 与模型 tokenizer 的 padding ID 独立，padding 标签为 -100。

[最小配置](../native_config.py) · [语义与来源边界](../../../../docs/design/interntrain_provider_semantics_20261121.md) · [H 原生源码锁](../../../../tools/interntrain/h_cuda/native_source_lock.json)

## 从本 PR 准备在线读取

本入口面向提供方的 Qwen3.5 fast tokenizer（`<|endoftext|>` ID 为 248044）。先按仓库说明安装 XTuner 的训练环境，并准备本地 tokenizer 与原始 JSONL。无需 #216 的 E5 模型扩展，也无需实验控制目录或固定的 1024 个源。

1. 获取并校验固定版本的提供方源码（联网准备节点执行；计算节点离线）。先安装 GitHub CLI，并使用有源仓库读取权限的账号运行 `gh auth login`：

   ```bash
   python tools/interntrain/prepare_native.py --output /your/path/native
   ```

   源码固定于提供方私有仓库的 [the-baselines 提交 `3925a748`](https://github.com/yunchong-song/the-baselines/tree/3925a7485194de55a93c1170f91efddcac412231)。默认下载使用已登录的 GitHub CLI；访问 #214 并不自动赋予该源仓库的权限。离线环境可添加 `--checkout /your/path/the-baselines` 使用已有源码。工具按完整文件哈希核对，生成 loader 所需的 `SOURCE.json`，不以本地自写实现替代提供方 tokenizer wrapper 或 packer。

2. 创建 `mixture.json`，数据文件路径相对于该配置。例如每行包含 `{"text": "原始文档内容……"}`：

   ```json
   {
     "sources": [
       {"name": "web", "weight": 1.0, "files": ["data.jsonl"], "text_field": "text", "replay": false}
     ]
   }
   ```

   上例只示意字段格式。原生 wrapper 会过滤不足 50 token 的片段，cut packer 使用 `drop_last=True`；实际数据必须含足够有效文本形成完整 pack，不能只用示例中的几个字作为训练数据。

3. 在 CPU 计算任务中准备索引和数据计划：

   ```bash
   python tools/interntrain/prepare_plan.py \
     --recipe mixture.json --tokenizer /your/path/qwen35 \
     --native-root /your/path/native --context-length 8192 \
     --output /your/path/prepared
   ```

   输出目录必须尚不存在。`PREPARE_COMPLETE.json` 只表示原文准备完成，明确记录 `actual_data_admission_passed=false`；它不能作为正式训练准入凭证。正式训练前还必须外部运行原生 tokenize/filter/cut-pack admission，报告逐源有效 token/window、过滤/尾包丢弃、空源和权重变化，并绑定实际输入及 DP/worker 配置。详见[强制外部准入门槛](../../../../docs/design/interntrain_provider_semantics_20261121.md#mandatory-external-actual-data-admission)。工具生成规范化的原始 JSONL、字节索引、行数索引及 `plan.json`；不修改输入文件，不离线导出 token。训练时仍由原生 wrapper 在线分词、加文档 EOS 并 packing。规范化原文副本和索引需要额外存储，容量随输入而变。

4. 在现有、可运行的 XTuner `TrainerConfig` 中替换 dataloader：

   ```python
   from xtuner.v1.datasets.interntrain import HNativeDataloaderConfig

   trainer.dataloader_cfg = HNativeDataloaderConfig(
       source_root="/your/path/native",
       config_path="/your/path/prepared/plan.json",
       context_length=8192,
       sequence_parallel_size=trainer.sp_size,
       workers=0,
   )
   ```

   模型 tokenizer 必须与准备计划时相同，context 与计划相同，global batch 必须整除 DP 数。继续使用该模型原有的训练启动方式；不要把数据配置片段直接作为完整模型训练配置启动。保存/恢复使用 Trainer 的标准 checkpoint 路径；配方、tokenizer 或拓扑变化会拒绝不兼容的旧游标。

Replay 是保留的 V4 扩展，不是 PR #2 普通预训练示例的功能声明。`replay=true` 需要原始 canonical 记录、tokenizer 身份和监督区间；不能只提供任意聊天文本就声称保留了原 loss mask。

D 侧 `q35_data` 原文件暂不可得；现有原生 wrapper、原 renderer 和模型 fast tokenizer 分别做行为核验，不宣称缺失文件的源码身份已验证。

本 PR 开放审阅；Ready 状态不代表生产验收全部完成。当前各项完成状态、对应代码版本和待办见[验收清单](../../../../docs/design/interntrain_provider_semantics_20261121.md#acceptance-status-2026-11-23)。[组件证据](results/provider_components.json) 是历史提交结果，不能替代当前提交测试。256K A/B/C 与 RULER 是独立的实验验收，不要求先合入 #216 才能使用本读取器。

## Legacy 实验边界

`legacy_h8k_no_eos_v1` 仅供显式选择的冻结 8K 历史实验，不是通用生产配置；默认 provider 不变。使用时除明确选择 semantics、padding=248044、no-added-EOS 外，还必须在 CPU 准备节点上以相同源码和实际 tokenizer 计算 `longctx_raw.legacy_identity(plan, tokenizer)`，将其 `legacy_identity_sha256(...)` 填入 `HNativeDataloaderConfig.legacy_experiment_sha256`。身份覆盖完整 plan、tokenizer.json、内存中实际 BPE backend 和当前本地读取代码；计划、词表、backend 或代码变化后须重新准备并重新确认实验 pin，不能直接复用旧缓存或游标。

独立离线原文预处理使用 `longctx_raw.write_legacy_cache(output, records, plan=plan, tokenizer=tokenizer)`；`records` 是 `(row, replay)` 的迭代器。它只对原文独立 BPE，不从在线 pack 复制结果；输出必须是新目录。`legacy-h8k-token-cache-v2` manifest 和每条记录 key 均绑定上述身份，并校验各 `.npy` 文件哈希。无 manifest 的历史 numeric cache 不再接受，应从原文重新生成；不在原缓存上补写身份。raw trace 也携带该身份。

打包离线对照仅接受带精确 position sidecar 的 `paired-native-indexed-v2`，构造时拒绝未经验证的 v1。保留多 worker 恢复、独立 raw BPE、多 pack（`iters_per_step=4`）及 v2 逐位置回放覆盖。历史实验复现仍以原归档提交为准，下述历史结果不随本次修复重写。

## 历史对照（无额外 EOS 变体）

以下图和配置来自 `legacy_h8k_no_eos_v1`，不是当前 provider 路径的验收结果。完整实验代码固定在 [01d6bac](https://github.com/DeepLink-org/xtuner-ncp/tree/01d6bac20949b1a0b2bf15c21718b07ff695ac6c/tools/interntrain)，其 E5 模型扩展也不属于本 PR 的数据接入范围。

[实验配置](config_snapshot.json) · [master A/A 配置](master_aa500_config.json) · [前100步 CSV](results/first100-loss.csv) · [输入/RNG 摘要](results/first100.json)

![前100步对照](results/first100.png)

[500步统计](results/final-comparison.json)：A/B 平均绝对差 0.002424，平均相对绝对差 0.109%；383步 A/A 分别为 0.002439、0.110%。单次重复不能证明统计等价。

![master离线A/A](results/master-aa500.png)

[master CSV](results/master-aa500-loss.csv)。该对照使用 master 原生模型配置，与 E5 移植组配置不同。

[历史吞吐口径](results/throughput.json)：离线/在线分别为 7343/7248 token/s/GPU，在线低约1.29%，取数等待约0.69%。这是旧变体的单次跨节点观测，不可作为新 provider 性能结论。

训练数据、checkpoint、集群控制器和重试日志不随 PR 提交；历史材料保留在固定提交中，精简不修改正在运行的冻结实验快照。
