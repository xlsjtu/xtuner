# D48 NCP-GR + LongCat：Muon / AdamW 配方

分支 `feat/ncp-gr-vq`，基于 `cbd6585e`（PR #237）。本目录提供训练启动脚本、模型训练配置与详细说明；优化器内科位于 `xtuner/v1/optim/update_metrics.py`。

完整架构、初始化、优化器参数分类、每类 WD、LR、数据监督和启动位置均在 **[MUON_RECIPE.md](MUON_RECIPE.md)**。
这份文档与 `/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/docs/61ba4b-d48-longcat-architecture-training-20261127.md` 保持逐字一致。

默认 48 层 / hidden 2048、256 routed Top-8 + 1 shared、NCP 12/24/12、GR 4、QB，以及 20B 原版 LongCat 表，总参数量 61,639,917,184。
训练默认 100B 槽位、GBS2048、序列8192、256卡、MBS2、LR5e-4、600步 warmup；Muon 系数0.18。两种优化器共用模型和逐参数 LR/WD，优化器内科逐步采集 q/u/r/w。

## 数据依赖

默认 `rjob_muon.sh` 继续使用仓库外的 `OfflineOBFDConfig`，`OFFLINE_DATA_MANIFEST` 指向已准备的 J20-08 产物；具体默认路径、哈希和预训练 mask 规则见详细文档第10节。

可选的 `rjob_online.sh` 增加正式在线数据所需的最小实现：InternTrain 正式预训练 wrapper、JSONL 索引、OBFD、reader-local S2（`document_squared`）以及 tensor-scatter。运行前仍需用 `prepare_data.py` 准备 manifest 和共享 byte index，且 tokenizer 必须与 manifest provenance 一致。`production_config.py` 只覆盖性能相关配置，保留正式 checkpoint 和 auto-resume；`D48_ONLINE_LOGICAL_DP` / `D48_ONLINE_LANES` 可覆盖默认 logical DP/lane 几何。PR222 的 offline pre-encode、agentic 和其他数据语义不属于这个可选路径。

在线 OBFD 将非末尾窗口的最后一个未满 bin 带入下一窗口，真实 source EOF 时才输出该尾箱的 padding。生产实现由仓库内 `obfd_packer.py` 与 `formal_obfd.py` 共同固定并写入 cursor identity，不再隐式使用锁定 runtime 中的旧 OBFD 实现。新游标最多携带一个 context 的 token/label；旧 checkpoint 必须使用原训练 commit 恢复，不能直接套用新游标。显式 CUT→OBFD migration 入口保持独立。

## 启动

在仓库根目录执行；默认 dry-run，不会提交训练任务：

```bash
JOB_NAME=wr-d48-ngram-muon-100b \
WORK_DIR=/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/experiments/wr-d48-ngram-muon-100b \
DRY_RUN=true \
bash examples/v1/ncp_d48_gr_ngram/rjob_muon.sh
```

AdamW 对照使用 `rjob_adamw.sh` 和独立 JOB_NAME/WORK_DIR；限定 smoke 使用 `rjob_smoke.sh`。
正式提交显式设 `DRY_RUN=false`；可通过 `NUM_NODES` / `PROC_PER_NODE` 调整资源，`INTRA_LAYER_MICRO_BATCH` 调整每组微批量。
纯128卡时设 `NUM_NODES=16 PROC_PER_NODE=8`，GBS与100B总步数不变。两组均要求 `LONGCAT_NGRAM=1`。

在线生产路径使用独立的 `rjob_online.sh`，默认 `OPTIMIZER=muon`、`INTRA_LAYER_MICRO_BATCH=8`、GA1、FA3、GR max-autotune 和 tensor-scatter：

```bash
JOB_NAME=wr-d48-online-100b \
WORK_DIR=/mnt/shared-storage-gpfs2/plm-gpfs/weirubin/experiments/wr-d48-online-100b \
DRY_RUN=true \
bash examples/v1/ncp_d48_gr_ngram/rjob_online.sh
```

默认 256 卡、GBS2048，每卡 8 条 8k、ILMB8，对应 GA1；GA1 是当前性能验证配置，不是数据路径限制。GA 按 `GLOBAL_BATCH_SIZE / (WORLD_SIZE * INTRA_LAYER_MICRO_BATCH)` 推导，减小 ILMB 后可在保持 GBS 和数据顺序不变时使用 GA2/GA4 等累积配置，显存和性能需按实际组合重新测量。16 卡性能验证可使用 `NUM_NODES=2 GLOBAL_BATCH_SIZE=128`（1M global slot tokens）或 `NUM_NODES=2 GLOBAL_BATCH_SIZE=64 INTRA_LAYER_MICRO_BATCH=4`（0.5M），这些覆盖不改变正式 100B token budget。`RECOMPUTE_RATIO` 和 `LOSS_CHUNK_SIZE` 可按显存与实测结果覆盖：0.5M 验证最优组合为 40/48 层 recompute + chunk 8192；1M 验证组合为 44/48 层 recompute + chunk 4096。

`SEQUENCE_LENGTH` 可覆盖默认 8192，且必须为 4 的倍数；在线 reader、OBFD buffer、tensor-scatter 和 token 预算会同步使用该值。非 8K 目前仅保证配置和序列化接口可扩展，显存、recompute、loss chunk 和性能需要另行验证。
