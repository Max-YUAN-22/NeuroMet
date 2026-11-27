# MetaCOMPASS Nextgen 进度

## 2026-11-26 · Phase 0

`research/metacompass-nextgen` 在独立检出中创建。远端 `main` 当时为 `f68b68a`。PR #26（`5ebb8d6`）和 PR #27（`80fd2c6`）均开放。PR #27 的 Git bundle 经校验后恢复到 `7116b45`，包含核回归原始测试。整合基线为 `2238e2a`。课程评分器 6 项与核补充性 5 项基线测试均通过。

| 本地资产 | 路径 |
| --- | --- |
| v1.2 发布 | `/Users/jerrist/.codex/worktrees/metacompass-v7-prototype/project/artifacts/expanded-corpus-v12/MetaCOMPASS_Expanded_Corpus_v1.2` |
| v1.2 scope | `/Users/jerrist/.codex/worktrees/metacompass-v7-prototype/project/artifacts/metabolic-formal/scope` |
| 肾癌 RNA-only 输入与归档 | `/Users/jerrist/.codex/worktrees/metacompass-v7-prototype/project/artifacts/metabolic-performance-first/paper-native-final` 下的 `renal-rna-final` |
| 肾癌 assay | `/Users/jerrist/Documents/4012/project/data/v3/source/unitedmet` |
| UnitedMet 映射 | `/private/tmp/metacompass-published-sources/unitedmet/data/MasterMapping_ccRCC.csv` |
| GAZE 发布 | `/private/tmp/metacompass-published-sources/gaze/reproducibility` |
| Human-GEM | `/Users/jerrist/Documents/4012/project/data/v3/processed/network_registry.json` |

本地元数据检查覆盖肾癌 8 个 scope/rotation 和 v1.2 的 9 个面板 × 3 个外折。肾癌 `strict_donor` 的 CPTAC、CPTAC_val、RC18、RC20 分别有 50、56、17、12 位 query 供体。用于核对路径的本地目录中没有找到 BulkFormer-Latest 权重文件。

SICC 主备登录节点均在 SSH 握手阶段关闭连接。待核对的远端资产包括 `$HOME/metacompass-v8/performance-first/{data,scope}`、`$HOME/metacompass-v8/gem/processed/network_registry.json`、肾癌 RNA/assays/author_map、GAZE release 和 `$HOME/metacompass-v8/weights/model.pt`。权重注册版本为 `latest-20261106-epoch20-update148300`，预期 SHA-256 为 `19f2e82807edfd5638cd57e97712895d95409b328c9f0bb1ab58dd0e7fe9a50e`。历史脚本使用过 `a100_batch` 和 `h800_batch`。实时分区、H100 分区名和远端文件读取状态仍待确认。

## Phase 1 · 本地实现与验证

模型、盲态预测和评分源码提交为 `ed35bd74212204989ab815b2f03bacba91d715b6`。Python 3.12 和 PyTorch 2.10.0 下执行整库测试，共 **264 项通过、10 项 Metal/MPS 跳过、0 项失败**。新增合成测试 16 项。

- AdaptiveMetaRidge 在固定核和固定供体权重下解析删除整位供体。每个验证内折独立拟合预处理和核，再使用该折的验证供体选择收缩强度。归纳式和 query RNA 分位数对齐分别导出。外部 BulkFormer 代谢 token 特征可通过分角色的 NPZ 输入。
- FluxRankNet 在同一队列中聚合有观测的供体标本，再计算 Pearson、可选的成对秩损失与 Huber 锚定项。它支持 CORAL、无符号和 Ridge 残差对照。宽 RNA 轴采用因子化输入投影。未指定亚细胞区室的靶点对同一母化合物各区室的有符号系数求和，纯转运得到零。以肾癌正式基因轴和靶点轴构图并用随机输入验证时，共有 294,885 个可训练参数。
- 预测端依据冻结的 v1.2 split 读取该外折拟合标签。肾癌训练仅解析三个参考队列的获准行。Paper specimen 保留历史标本 roster，缺失供体 ID 的样本使用标本标识分组。Strict donor 使用可解析的供体并作配对供体重采样。
- 预测只写新目录，导出 `predictions.npz` 和带 SHA-256 的 `fit.json`。独立评分器先核对全部坐标和哈希，再用 `course_benchmark.metrics` 汇总配对结果。历史归档树与各自 PR 或 bundle 的版本比对一致。受保护的供体清单和外部锁定标签保持封存。

真实训练、外折评分及 SLURM 作业 ID 待后续运行。本次代码只对合成标签执行训练和评分。CAMP、Washington→Sydney 可通过独立拟合和 RNA-only query 包调用模型，原生数据接线与真实评估仍待验证。

## SICC 提交模板

从 SICC 上已部署的独立源码检出启动。源码目录需有 `base.sha` 与 `files.sha256`。可在 Linux 检出内用以下命令生成它们，提交时把日志写到新目录。

```bash
git rev-parse HEAD > base.sha
git ls-files -z | xargs -0 sha256sum > files.sha256
```

默认根为 `$HOME/metacompass-v8`。按实际路径设置 `MC_SICC_RENAL_ROOT`、`MC_SICC_RENAL_RNA`、`MC_SICC_RENAL_ASSAYS`、`MC_SICC_AUTHOR_MAP`、`MC_SICC_RENAL_PRIOR`、`MC_SICC_V12_RELEASE`、`MC_SICC_V12_SCOPE`、`MC_SICC_V12_MAP` 或 `MC_SICC_GEM_REGISTRY`。肾癌需设置 `MC_SICC_AUTHOR_REPO`，指向 UnitedMet 固定版本 `a9a5a5c3d8980eab90843d47d3e7d32948e319fc`。可用 `MC_NEXTGEN_PYTHON` 指定已装依赖的解释器。

模板中肾癌数组覆盖 `strict_donor`、`paper_specimen` 各四个 query，v1.2 数组覆盖三折各九个面板。H100 和 CPU 分区名由 SICC 实测后通过 `--partition` 指定。每次新实验使用新 `RUN_ID`。模板生成于整库 CPU 回归通过后，已通过 Bash 语法检查、70 个合成数组路由以及 5 个拒绝场景。

```bash
sbatch scripts/nextgen_fluxrank_renal.sbatch "$RUN_ID"
sbatch scripts/nextgen_fluxrank_v12.sbatch "$RUN_ID"
sbatch --partition="$CPU_PARTITION" scripts/nextgen_adaptive_metaridge.sbatch "$RUN_ID" renal inductive
sbatch --partition="$CPU_PARTITION" scripts/nextgen_adaptive_metaridge.sbatch "$RUN_ID" renal quantile
sbatch --partition="$CPU_PARTITION" --array=0-26%3 scripts/nextgen_adaptive_metaridge.sbatch "$RUN_ID" v12 inductive
```

预测写入 `$HOME/metacompass-v8/nextgen/runs/$RUN_ID`。每个 scope 和 rotation 或每个 v1.2 面板和外折有自己的锁文件。肾癌和 GAZE 的独立评分入口为 `python -m scripts.summarize_nextgen renal`，v1.2 为 `python -m scripts.summarize_nextgen v12`。使用 `--help` 查看必需路径。可以重复传入 `--forecast` 配对 FluxRankNet 与其中一条 AdaptiveMetaRidge 轨道。两种 alignment 用各自的新评分输出目录。

外部角色专用 NPZ 的坐标为 `x`、`sample`、`donor`、`study`、`genes`、`targets`。仅拟合包含 `y`。两个角色包都可以附带外部已冻结的 `tokens`。Sydney 的预测文件必须先封存，再由独立过程开封授权结局标签。

## 2026-11-26 · FluxRankNet 与 AdaptiveMetaRidge 复修

模型修订提交 `072380f`。Residual 的训练底座按供体块解析删除，query 底座使用该轮全部参考供体。供体内重复标本按该参考核的固定权重一起删除。输入投影使用 64 或 128 宽的完整 Linear，两档正则与 rank/log 形成四个交叉配置。优化器使用首 10% 线性 warmup 与 cosine 衰减，按参考内折在 60、100、150、200 步选择检查点，最终重训保留同一调度。Human-GEM 通量直接使用标准化输入，通量权重、gate、LayerNorm 和 bias 豁免权重衰减。核惩罚为 0.05、0.25、1、4、16，辅助核权重为 0.1、0.25、0.5、1、2。

本地真实实验根为 `artifacts/nextgen/phase1-20261126-v2`。两个 AdaptiveMetaRidge 对齐方案分别训练。FluxRankNet 使用 3019、3027、3041 三个种子，拟合六个模型臂。训练、预测封存和评分采用不同进程。所有 24 份预测都通过坐标和 SHA-256 检查后，独立评分进程才读取该实验获准的 query assay 标签。GAZE 读取限于 RC18/RC20 化学一致的交叉靶点。最终报告中 strict donor 先聚合标本，paper specimen 保留标本级点估计。两者均以供体为已解析标本的 bootstrap 块，未解析的 paper specimen 标本各自为独立块。

## Track 3 · BulkFormer-MetToken

已实现 Human-GEM 代谢基因 token 提取、观察掩码、代谢基因均值与可选通路均值、全基因均值核对照、目标条件交叉注意力及顶层 LoRA。模型复用 `v8_upstream.load` 与 `latest_context`，校验权重字节 SHA-256。在每个内折和每个最终种子上重新加载原冻结权重，再挂载新适配器。LoRA 默认 `rank=8`、`last=2`、`targets=attention`，启用梯度检查点，CUDA 支持时采用 bf16。排队资源按可用 CUDA GPU 和模型显存配置。SICC 主备节点仍在 SSH 握手前关闭连接，未部署或提交 GPU 作业。

`nextgen_bulkformer_h100.sbatch` 支持 renal、v12 和独立角色 NPZ。renal 需以 `MC_SICC_BULKFORMER_GENE_MAP` 提供包含 `ensid,gene_name` 两列的固定映射。v1.2 及 transfer 分别使用对应的输入角色。可通过 `MC_SICC_BULKFORMER_WEIGHTS`、`MC_SICC_BULKFORMER_SRC` 指定权重和上游源码，可通过 `MC_SICC_METTOKEN_PATHWAYS` 提供通路名到 Ensembl 轴的固定 JSON 映射。用 `--partition` 按实际库存选择分区，例如

```bash
sbatch --partition="$GPU_PARTITION" scripts/nextgen_bulkformer_h100.sbatch "$RUN_ID" renal kernel
sbatch --partition="$GPU_PARTITION" scripts/nextgen_bulkformer_h100.sbatch "$RUN_ID" renal frozen
sbatch --partition="$GPU_PARTITION" scripts/nextgen_bulkformer_h100.sbatch "$RUN_ID" renal lora
sbatch --partition="$GPU_PARTITION" --array=0-26%1 scripts/nextgen_bulkformer_h100.sbatch "$RUN_ID" v12 frozen
```

本地合成测试覆盖词表重叠、重复 symbol 映射拒绝、可见性掩码、冻结编码、LoRA 梯度、冻结基座梯度隔离、内折冷启动和 query 标签隔离。该验证未使用真实 BulkFormer 权重或 CUDA。

## Phase 1 · 本地真实数据评分

本地 CPU 完成 24 份真实外部预测封存。以下为各研究等权平均 Spearman ρ。每个口径使用同一观测交集。Δρ 为与归档 Ridge 的配对差，区间来自 2,000 次供体块 bootstrap。靶点数为各研究纳入靶点数之和，同一化合物可能计入不同研究。GAZE 的 verified 与 all 在同一化学交叉靶点上相同。肾癌 verified 为 RC18/RC20 的化学已核实靶点。

完整输出位于 `artifacts/nextgen/phase1-20261126-v2/scored-v1/`。其中 `studies.tsv` 为逐队列结果，`pairs.tsv` 包含全部逐队列和宏平均差值区间及指定方法直接对比，`targets.tsv.gz` 为逐队列、逐方法、逐靶点结果。

评分源码为 `7213f83`。24 份预测的 SHA-256 与盲态回执均复核通过。完整导出包括 140 行宏平均、324 行逐队列、704 行配对比较和 66,917 行逐靶点结果。

肾癌 strict donor 中，AdaptiveMetaRidge inductive 的 Δρ 为 +0.00326，95% CI 为 [−0.00364, +0.01048]。同一方法在 paper specimen 和 GAZE cohort paper specimen 中分别提高 +0.00699 和 +0.01040，两个区间下限均大于零。FluxRankNet 在两个肾癌口径均落后于 Ridge。GAZE cohort + targets 的 strict donor 共同靶点上，RankNet 和 FluxRankNet 点估计提高，区间均横跨零。GAZE cohort + targets 沿用 GAZE 的预留靶点清单。Nextgen 模型仍以 UnitedMet 旋转的参考队列拟合获准靶点。

### 肾癌 strict donor · all

| 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge | 0.26750 | +0.00000 | [+0.00000, +0.00000] | 1644 | 34264 |
| MetaRidge | 0.25971 | -0.00779 | [-0.01705, +0.00262] | 1644 | 34264 |
| UnitedMet | 0.21479 | -0.05271 | [-0.06712, -0.03589] | 1644 | 34264 |
| AdaptiveMetaRidge inductive | 0.27076 | +0.00326 | [-0.00364, +0.01048] | 1644 | 34264 |
| AdaptiveMetaRidge quantile | 0.26452 | -0.00299 | [-0.01192, +0.00598] | 1644 | 34264 |
| RankNet | 0.22793 | -0.03957 | [-0.05514, -0.01986] | 1644 | 34264 |
| FluxRankNet | 0.19952 | -0.06798 | [-0.08213, -0.04821] | 1644 | 34264 |
| Unsigned-FluxRankNet | 0.19695 | -0.07055 | [-0.08515, -0.05008] | 1644 | 34264 |
| Ridge + Residual-FluxRankNet | 0.25662 | -0.01088 | [-0.02218, +0.00176] | 1644 | 34264 |
| FluxRankNet Huber | 0.15557 | -0.11193 | [-0.13204, -0.08396] | 1644 | 34264 |
| FluxRankNet no CORAL | 0.19855 | -0.06895 | [-0.08284, -0.04887] | 1644 | 34264 |

### 肾癌 strict donor · verified

| 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge | 0.23883 | +0.00000 | [+0.00000, +0.00000] | 544 | 7732 |
| MetaRidge | 0.20879 | -0.03004 | [-0.05684, -0.00133] | 544 | 7732 |
| UnitedMet | 0.18262 | -0.05620 | [-0.08848, -0.01305] | 544 | 7732 |
| AdaptiveMetaRidge inductive | 0.22810 | -0.01073 | [-0.02802, +0.00742] | 544 | 7732 |
| AdaptiveMetaRidge quantile | 0.23131 | -0.00751 | [-0.02533, +0.01240] | 544 | 7732 |
| RankNet | 0.19305 | -0.04578 | [-0.07902, -0.01055] | 544 | 7732 |
| FluxRankNet | 0.17520 | -0.06362 | [-0.09481, -0.02448] | 544 | 7732 |
| Unsigned-FluxRankNet | 0.17567 | -0.06315 | [-0.09701, -0.02090] | 544 | 7732 |
| Ridge + Residual-FluxRankNet | 0.22261 | -0.01622 | [-0.04540, +0.01455] | 544 | 7732 |
| FluxRankNet Huber | 0.12824 | -0.11059 | [-0.15149, -0.05584] | 544 | 7732 |
| FluxRankNet no CORAL | 0.17835 | -0.06048 | [-0.09070, -0.02353] | 544 | 7732 |

### 肾癌 paper specimen · all

| 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge | 0.31172 | +0.00000 | [+0.00000, +0.00000] | 1678 | 150214 |
| MetaRidge | 0.31907 | +0.00734 | [-0.00042, +0.01602] | 1678 | 150214 |
| UnitedMet | 0.27647 | -0.03526 | [-0.04496, -0.02370] | 1678 | 150214 |
| AdaptiveMetaRidge inductive | 0.31872 | +0.00699 | [+0.00267, +0.01118] | 1678 | 150214 |
| AdaptiveMetaRidge quantile | 0.31600 | +0.00428 | [-0.00194, +0.01045] | 1678 | 150214 |
| RankNet | 0.29350 | -0.01823 | [-0.03019, -0.00525] | 1678 | 150214 |
| FluxRankNet | 0.26298 | -0.04874 | [-0.06105, -0.03432] | 1678 | 150214 |
| Unsigned-FluxRankNet | 0.26089 | -0.05084 | [-0.06321, -0.03547] | 1678 | 150214 |
| Ridge + Residual-FluxRankNet | 0.31187 | +0.00015 | [-0.00740, +0.00782] | 1678 | 150214 |
| FluxRankNet Huber | 0.21574 | -0.09598 | [-0.11083, -0.07797] | 1678 | 150214 |
| FluxRankNet no CORAL | 0.26399 | -0.04773 | [-0.06031, -0.03424] | 1678 | 150214 |

### 肾癌 paper specimen · verified

| 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge | 0.31860 | +0.00000 | [+0.00000, +0.00000] | 557 | 54062 |
| MetaRidge | 0.34439 | +0.02578 | [+0.01295, +0.04384] | 557 | 54062 |
| UnitedMet | 0.27194 | -0.04667 | [-0.06319, -0.02813] | 557 | 54062 |
| AdaptiveMetaRidge inductive | 0.32844 | +0.00984 | [+0.00557, +0.01368] | 557 | 54062 |
| AdaptiveMetaRidge quantile | 0.32250 | +0.00390 | [-0.00698, +0.01352] | 557 | 54062 |
| RankNet | 0.27807 | -0.04053 | [-0.06219, -0.01812] | 557 | 54062 |
| FluxRankNet | 0.25201 | -0.06659 | [-0.08700, -0.04327] | 557 | 54062 |
| Unsigned-FluxRankNet | 0.25745 | -0.06115 | [-0.08273, -0.03567] | 557 | 54062 |
| Ridge + Residual-FluxRankNet | 0.32608 | +0.00748 | [-0.00475, +0.01963] | 557 | 54062 |
| FluxRankNet Huber | 0.21468 | -0.10392 | [-0.13207, -0.07168] | 557 | 54062 |
| FluxRankNet no CORAL | 0.25446 | -0.06414 | [-0.08491, -0.04130] | 557 | 54062 |

### GAZE cohort · strict donor · all

| 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge | 0.23832 | +0.00000 | [+0.00000, +0.00000] | 346 | 4920 |
| MetaRidge | 0.19578 | -0.04254 | [-0.07566, -0.00871] | 346 | 4920 |
| UnitedMet | 0.18201 | -0.05630 | [-0.09835, -0.00628] | 346 | 4920 |
| GAZE frozen | 0.03743 | -0.20088 | [-0.25031, -0.12768] | 346 | 4920 |
| AdaptiveMetaRidge inductive | 0.22500 | -0.01332 | [-0.03325, +0.00804] | 346 | 4920 |
| AdaptiveMetaRidge quantile | 0.23209 | -0.00623 | [-0.02340, +0.01427] | 346 | 4920 |
| RankNet | 0.20501 | -0.03331 | [-0.06383, +0.00076] | 346 | 4920 |
| FluxRankNet | 0.18923 | -0.04908 | [-0.08406, -0.00961] | 346 | 4920 |
| Unsigned-FluxRankNet | 0.18153 | -0.05678 | [-0.09236, -0.01403] | 346 | 4920 |
| Ridge + Residual-FluxRankNet | 0.21250 | -0.02581 | [-0.05909, +0.00901] | 346 | 4920 |
| FluxRankNet Huber | 0.12798 | -0.11033 | [-0.15073, -0.05698] | 346 | 4920 |
| FluxRankNet no CORAL | 0.19262 | -0.04570 | [-0.07871, -0.01009] | 346 | 4920 |

### GAZE cohort · paper specimen · all

| 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge | 0.30859 | +0.00000 | [+0.00000, +0.00000] | 357 | 34679 |
| MetaRidge | 0.33539 | +0.02680 | [+0.01022, +0.05057] | 357 | 34679 |
| UnitedMet | 0.26006 | -0.04853 | [-0.06755, -0.02434] | 357 | 34679 |
| GAZE frozen | 0.01738 | -0.29120 | [-0.33071, -0.24503] | 357 | 34679 |
| AdaptiveMetaRidge inductive | 0.31899 | +0.01040 | [+0.00447, +0.01571] | 357 | 34679 |
| AdaptiveMetaRidge quantile | 0.31308 | +0.00450 | [-0.00730, +0.01543] | 357 | 34679 |
| RankNet | 0.27027 | -0.03831 | [-0.06357, -0.01116] | 357 | 34679 |
| FluxRankNet | 0.24632 | -0.06227 | [-0.08845, -0.03435] | 357 | 34679 |
| Unsigned-FluxRankNet | 0.24268 | -0.06591 | [-0.09299, -0.03366] | 357 | 34679 |
| Ridge + Residual-FluxRankNet | 0.31377 | +0.00518 | [-0.00986, +0.01900] | 357 | 34679 |
| FluxRankNet Huber | 0.19921 | -0.10938 | [-0.14532, -0.07199] | 357 | 34679 |
| FluxRankNet no CORAL | 0.24786 | -0.06073 | [-0.08648, -0.03240] | 357 | 34679 |

### GAZE cohort + targets · strict donor · all

| 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge | 0.14141 | +0.00000 | [+0.00000, +0.00000] | 28 | 406 |
| MetaRidge | 0.09578 | -0.04563 | [-0.12102, +0.03938] | 28 | 406 |
| UnitedMet | 0.08694 | -0.05447 | [-0.16901, +0.06228] | 28 | 406 |
| GAZE frozen | 0.02024 | -0.12117 | [-0.25000, +0.01281] | 28 | 406 |
| AdaptiveMetaRidge inductive | 0.09844 | -0.04297 | [-0.09205, +0.01247] | 28 | 406 |
| AdaptiveMetaRidge quantile | 0.15063 | +0.00922 | [-0.06388, +0.06649] | 28 | 406 |
| RankNet | 0.16675 | +0.02534 | [-0.09817, +0.15142] | 28 | 406 |
| FluxRankNet | 0.16016 | +0.01875 | [-0.11665, +0.15028] | 28 | 406 |
| Unsigned-FluxRankNet | 0.12951 | -0.01190 | [-0.13934, +0.12700] | 28 | 406 |
| Ridge + Residual-FluxRankNet | 0.09868 | -0.04273 | [-0.12947, +0.03896] | 28 | 406 |
| FluxRankNet Huber | 0.09974 | -0.04167 | [-0.17389, +0.09970] | 28 | 406 |
| FluxRankNet no CORAL | 0.14649 | +0.00509 | [-0.13999, +0.14291] | 28 | 406 |

### GAZE cohort + targets · paper specimen · all

| 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridge | 0.19014 | +0.00000 | [+0.00000, +0.00000] | 30 | 3087 |
| MetaRidge | 0.19047 | +0.00033 | [-0.03005, +0.03319] | 30 | 3087 |
| UnitedMet | 0.17139 | -0.01875 | [-0.06854, +0.01946] | 30 | 3087 |
| GAZE frozen | -0.00152 | -0.19166 | [-0.26740, -0.10686] | 30 | 3087 |
| AdaptiveMetaRidge inductive | 0.19405 | +0.00391 | [-0.01248, +0.02181] | 30 | 3087 |
| AdaptiveMetaRidge quantile | 0.17964 | -0.01050 | [-0.03428, +0.01959] | 30 | 3087 |
| RankNet | 0.10822 | -0.08192 | [-0.13256, -0.01292] | 30 | 3087 |
| FluxRankNet | 0.11021 | -0.07993 | [-0.13839, -0.00856] | 30 | 3087 |
| Unsigned-FluxRankNet | 0.10620 | -0.08394 | [-0.14280, -0.00960] | 30 | 3087 |
| Ridge + Residual-FluxRankNet | 0.18746 | -0.00268 | [-0.03364, +0.03054] | 30 | 3087 |
| FluxRankNet Huber | 0.10843 | -0.08171 | [-0.15718, +0.00640] | 30 | 3087 |
| FluxRankNet no CORAL | 0.12278 | -0.06736 | [-0.12237, -0.00491] | 30 | 3087 |

### 内折选择审计

| 口径 | 队列 | FluxRankNet 视图与 hidden | 选定步数 | Residual 增益 | Adaptive γ 归纳式 / 对齐 |
| --- | --- | --- | ---: | ---: | --- |
| strict_donor | CPTAC | rank · 64 | 100 | 0 | 0 / 0.75 |
| strict_donor | CPTAC_val | log · 128 | 200 | 0 | 0 / 0.75 |
| strict_donor | RC18 | rank · 64 | 200 | 0 | 0 / 0.75 |
| strict_donor | RC20 | rank · 128 | 150 | 0 | 0 / 0.5 |
| paper_specimen | CPTAC | rank · 64 | 150 | 0 | 0.75 / 0.75 |
| paper_specimen | CPTAC_val | rank · 128 | 100 | 0 | 0 / 0.75 |
| paper_specimen | RC18 | rank · 128 | 200 | 0 | 0 / 0.75 |
| paper_specimen | RC20 | rank · 64 | 200 | 0 | 0.25 / 0.5 |

复修与 Track 3 后整库回归 276 项通过，10 项因本地无 Metal/MPS 跳过。Track 3 的 Slurm 模板另通过 36 个合成任务路由。

## 2026-11-26 · Phase 1.5 与 Phase 2

模型冻结提交 `3be8d6d`，真实实验根为 `artifacts/nextgen/phase15-phase2-20261126-v1`。

- RankNet 表征用种子 3019、3027、3041 各自训练。每个编码器优先使用至少 20 位拟合供体有观测的靶点。小拟合折使用至少 80% 拟合供体有观测的高支持靶点，最少四位。固定的 RankNet 编码器为 64 隐层、16 维隐空间、训练 60 步。每个种子的中心与标准差由当折拟合 RNA 得到，拼接后形成 48 维表示。
- RankNet-RidgeReadout 在同一深度表示上进行闭式正则化读出，支持以至少八位拟合供体观测的靶点进行最终预测。DeepKernel-MetaRidge 将各折的深度表示通过 `tokens` 接入 AdaptiveMetaRidge 针对靶点的核混合。每个核选项用独立编码的内折验证 RNA 打分，γ 通过拟合折内再划分的嵌套验证选择。两个读出均复用参考内折表示。肾癌用留研究验证，v1.2 用供体分组验证。
- SignedFlux 对化学计量矩阵逐靶点作 L2 行归一化，逐靶点非负 gate 初始化为 0.05，gate 的 AdamW weight decay 为 0.01。额外 `AdaptiveMetaRidge flux` 在每个拟合折独立重新计算固定边权的归一化通量特征。Residual 的参考集内折选择 RNA 视图和 Ridge α，训练底座继续按供体块解析留一。
- 肾癌冻结 24 份新预测，包含三个主新模型及通量核消融。GAZE 复用固定化学交叉靶点并同步核对样本。v1.2 冻结三外折各九面板的预测，完整比较使用归档 Ridge、MetaRidge-BulkFormer 和 ProgramHub Direct。v1.2 的 RankNet 种子平均保留原 assay 量纲。独立评分只在该实验所需预测全部通过封存核验后读取授权评估标签。

### Phase 1.5 · 肾癌与 GAZE 真实评分

已独立复核 24 份预测的哈希和盲态回执。实际拟合源码为 `3be8d6d`。评分输出位于 `artifacts/nextgen/phase15-phase2-20261126-v1/renal/scored-v1`，共 92 行宏平均、212 行研究级评分、304 行配对比较和 43137 行按靶点评分。Δρ 为对归档 Ridge 的配对差，95% CI 使用 2,000 次供体块 bootstrap。每一比较口径内各方法共享观测交集。各研究等权平均 Spearman ρ。

#### 肾癌 strict donor · all

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.26750 | +0.00000 | [+0.00000, +0.00000] | 1644 | 34264 |
| metabolite | MetaRidge | 0.25971 | -0.00779 | [-0.01705, +0.00262] | 1644 | 34264 |
| metabolite | UnitedMet | 0.21479 | -0.05271 | [-0.06712, -0.03589] | 1644 | 34264 |
| metabolite | RankNet-RidgeReadout | 0.25482 | -0.01268 | [-0.02806, +0.00259] | 1644 | 34264 |
| metabolite | DeepKernel-MetaRidge | 0.27664 | +0.00914 | [+0.00041, +0.01757] | 1644 | 34264 |
| metabolite | FluxRankNet | 0.23237 | -0.03513 | [-0.05101, -0.01583] | 1644 | 34264 |
| metabolite | AdaptiveMetaRidge flux | 0.26126 | -0.00624 | [-0.01482, +0.00201] | 1644 | 34264 |

#### 肾癌 strict donor · verified

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.23883 | +0.00000 | [+0.00000, +0.00000] | 544 | 7732 |
| metabolite | MetaRidge | 0.20879 | -0.03004 | [-0.05684, -0.00133] | 544 | 7732 |
| metabolite | UnitedMet | 0.18262 | -0.05620 | [-0.08848, -0.01305] | 544 | 7732 |
| metabolite | RankNet-RidgeReadout | 0.22738 | -0.01144 | [-0.04339, +0.02452] | 544 | 7732 |
| metabolite | DeepKernel-MetaRidge | 0.23346 | -0.00536 | [-0.03105, +0.02086] | 544 | 7732 |
| metabolite | FluxRankNet | 0.19478 | -0.04404 | [-0.07565, -0.00880] | 544 | 7732 |
| metabolite | AdaptiveMetaRidge flux | 0.21535 | -0.02348 | [-0.04461, -0.00183] | 544 | 7732 |

#### 肾癌 paper specimen · all

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.31172 | +0.00000 | [+0.00000, +0.00000] | 1678 | 150214 |
| metabolite | MetaRidge | 0.31907 | +0.00734 | [-0.00042, +0.01602] | 1678 | 150214 |
| metabolite | UnitedMet | 0.27647 | -0.03526 | [-0.04496, -0.02370] | 1678 | 150214 |
| metabolite | RankNet-RidgeReadout | 0.30034 | -0.01139 | [-0.02434, +0.00252] | 1678 | 150214 |
| metabolite | DeepKernel-MetaRidge | 0.31959 | +0.00787 | [-0.00109, +0.01685] | 1678 | 150214 |
| metabolite | FluxRankNet | 0.28474 | -0.02699 | [-0.03821, -0.01457] | 1678 | 150214 |
| metabolite | AdaptiveMetaRidge flux | 0.31626 | +0.00453 | [+0.00067, +0.00850] | 1678 | 150214 |

#### 肾癌 paper specimen · verified

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.31860 | +0.00000 | [+0.00000, +0.00000] | 557 | 54062 |
| metabolite | MetaRidge | 0.34439 | +0.02578 | [+0.01295, +0.04384] | 557 | 54062 |
| metabolite | UnitedMet | 0.27194 | -0.04667 | [-0.06319, -0.02813] | 557 | 54062 |
| metabolite | RankNet-RidgeReadout | 0.32106 | +0.00245 | [-0.01712, +0.02479] | 557 | 54062 |
| metabolite | DeepKernel-MetaRidge | 0.33402 | +0.01541 | [+0.00284, +0.02879] | 557 | 54062 |
| metabolite | FluxRankNet | 0.27382 | -0.04478 | [-0.06511, -0.02278] | 557 | 54062 |
| metabolite | AdaptiveMetaRidge flux | 0.32004 | +0.00144 | [-0.00323, +0.00656] | 557 | 54062 |

#### GAZE cohort · strict donor · all

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.23832 | +0.00000 | [+0.00000, +0.00000] | 346 | 4920 |
| metabolite | MetaRidge | 0.19578 | -0.04254 | [-0.07566, -0.00871] | 346 | 4920 |
| metabolite | UnitedMet | 0.18201 | -0.05630 | [-0.09835, -0.00628] | 346 | 4920 |
| metabolite | GAZE frozen | 0.03743 | -0.20088 | [-0.25031, -0.12768] | 346 | 4920 |
| metabolite | RankNet-RidgeReadout | 0.23292 | -0.00539 | [-0.03637, +0.03368] | 346 | 4920 |
| metabolite | DeepKernel-MetaRidge | 0.22745 | -0.01086 | [-0.03907, +0.02081] | 346 | 4920 |
| metabolite | FluxRankNet | 0.20748 | -0.03083 | [-0.06258, +0.00113] | 346 | 4920 |
| metabolite | AdaptiveMetaRidge flux | 0.20730 | -0.03102 | [-0.05549, -0.00337] | 346 | 4920 |

#### GAZE cohort · paper specimen · all

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.30859 | +0.00000 | [+0.00000, +0.00000] | 357 | 34679 |
| metabolite | MetaRidge | 0.33539 | +0.02680 | [+0.01022, +0.05057] | 357 | 34679 |
| metabolite | UnitedMet | 0.26006 | -0.04853 | [-0.06755, -0.02434] | 357 | 34679 |
| metabolite | GAZE frozen | 0.01738 | -0.29120 | [-0.33071, -0.24503] | 357 | 34679 |
| metabolite | RankNet-RidgeReadout | 0.31250 | +0.00391 | [-0.01858, +0.03145] | 357 | 34679 |
| metabolite | DeepKernel-MetaRidge | 0.32313 | +0.01454 | [+0.00018, +0.03034] | 357 | 34679 |
| metabolite | FluxRankNet | 0.26631 | -0.04228 | [-0.06718, -0.01667] | 357 | 34679 |
| metabolite | AdaptiveMetaRidge flux | 0.31064 | +0.00206 | [-0.00424, +0.00899] | 357 | 34679 |

#### GAZE cohort + targets · strict donor · all

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.14141 | +0.00000 | [+0.00000, +0.00000] | 28 | 406 |
| metabolite | MetaRidge | 0.09578 | -0.04563 | [-0.12102, +0.03938] | 28 | 406 |
| metabolite | UnitedMet | 0.08694 | -0.05447 | [-0.16901, +0.06228] | 28 | 406 |
| metabolite | GAZE frozen | 0.02024 | -0.12117 | [-0.25000, +0.01281] | 28 | 406 |
| metabolite | RankNet-RidgeReadout | 0.12708 | -0.01433 | [-0.11368, +0.08459] | 28 | 406 |
| metabolite | DeepKernel-MetaRidge | 0.11626 | -0.02515 | [-0.09686, +0.04381] | 28 | 406 |
| metabolite | FluxRankNet | 0.14176 | +0.00035 | [-0.12516, +0.12404] | 28 | 406 |
| metabolite | AdaptiveMetaRidge flux | 0.08494 | -0.05647 | [-0.12527, +0.01769] | 28 | 406 |

#### GAZE cohort + targets · paper specimen · all

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.19014 | +0.00000 | [+0.00000, +0.00000] | 30 | 3087 |
| metabolite | MetaRidge | 0.19047 | +0.00033 | [-0.03005, +0.03319] | 30 | 3087 |
| metabolite | UnitedMet | 0.17139 | -0.01875 | [-0.06854, +0.01946] | 30 | 3087 |
| metabolite | GAZE frozen | -0.00152 | -0.19166 | [-0.26740, -0.10686] | 30 | 3087 |
| metabolite | RankNet-RidgeReadout | 0.15949 | -0.03065 | [-0.07942, +0.02237] | 30 | 3087 |
| metabolite | DeepKernel-MetaRidge | 0.19404 | +0.00390 | [-0.02444, +0.03391] | 30 | 3087 |
| metabolite | FluxRankNet | 0.12870 | -0.06144 | [-0.10790, -0.01020] | 30 | 3087 |
| metabolite | AdaptiveMetaRidge flux | 0.19541 | +0.00527 | [-0.01436, +0.02686] | 30 | 3087 |

#### 深度核配置审计

γ 分布 0 × 5, 0.25 × 1, 0.5 × 2。RidgeReadout 的 α 分布 0.05 × 2, 0.25 × 1, 1 × 4, 4 × 1。含深度核的靶点×模型配置为 8700/9176，此处计入回执内全部已登记靶点坐标。

### Phase 2 · v1.2 真实评分

已独立复核 81 份预测的哈希和盲态回执。实际拟合源码为 `3be8d6d`。评分输出位于 `artifacts/nextgen/phase15-phase2-20261126-v1/v12/scored-v1`，共 21 行宏平均、42 行研究级评分、135 行配对比较和 8393 行按靶点评分。Δρ 为对归档 Ridge 的配对差，95% CI 使用 2,000 次供体块 bootstrap。每一比较口径内各方法共享观测交集。各研究等权平均 Spearman ρ。

完整的 `pairs.tsv` 同时包含对 MetaRidge-BulkFormer 和 ProgramHub Direct 的直接配对差及其 95% CI。独立 RankNet 保留四配置的参考内折选择。两个融合读出共享固定配置的高支持编码器。

#### v1.2 三外折 · all

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| lipid | Ridge | 0.25341 | +0.00000 | [+0.00000, +0.00000] | 256 | 16244 |
| lipid | MetaRidge-BulkFormer | 0.24397 | -0.00944 | [-0.02056, +0.00088] | 256 | 16244 |
| lipid | ProgramHub Direct | 0.10018 | -0.15323 | [-0.19613, -0.10435] | 256 | 16244 |
| lipid | AdaptiveMetaRidge inductive | 0.25901 | +0.00561 | [-0.00605, +0.01697] | 256 | 16244 |
| lipid | RankNet | 0.27272 | +0.01932 | [-0.00515, +0.04248] | 256 | 16244 |
| lipid | RankNet-RidgeReadout | 0.27022 | +0.01681 | [-0.01355, +0.04637] | 256 | 16244 |
| lipid | DeepKernel-MetaRidge | 0.24381 | -0.00960 | [-0.03350, +0.01281] | 256 | 16244 |
| metabolite | Ridge | 0.02485 | +0.00000 | [+0.00000, +0.00000] | 868 | 60539 |
| metabolite | MetaRidge-BulkFormer | 0.03018 | +0.00534 | [-0.00546, +0.01562] | 868 | 60539 |
| metabolite | ProgramHub Direct | -0.04076 | -0.06561 | [-0.09850, -0.03042] | 868 | 60539 |
| metabolite | AdaptiveMetaRidge inductive | 0.03971 | +0.01486 | [-0.00280, +0.03251] | 868 | 60539 |
| metabolite | RankNet | 0.04955 | +0.02470 | [-0.00336, +0.04976] | 868 | 60539 |
| metabolite | RankNet-RidgeReadout | 0.03784 | +0.01300 | [-0.01781, +0.04537] | 868 | 60539 |
| metabolite | DeepKernel-MetaRidge | 0.01774 | -0.00710 | [-0.02702, +0.01434] | 868 | 60539 |

#### v1.2 三外折 · verified

| 任务 | 方法 | ρ | Δρ vs Ridge | 95% CI | 靶点数 | 观测数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| metabolite | Ridge | 0.18876 | +0.00000 | [+0.00000, +0.00000] | 75 | 4800 |
| metabolite | MetaRidge-BulkFormer | 0.18942 | +0.00066 | [-0.01718, +0.01733] | 75 | 4800 |
| metabolite | ProgramHub Direct | 0.01005 | -0.17871 | [-0.22833, -0.12625] | 75 | 4800 |
| metabolite | AdaptiveMetaRidge inductive | 0.18508 | -0.00368 | [-0.01603, +0.00828] | 75 | 4800 |
| metabolite | RankNet | 0.20535 | +0.01658 | [-0.00619, +0.03852] | 75 | 4800 |
| metabolite | RankNet-RidgeReadout | 0.20500 | +0.01624 | [-0.00888, +0.04002] | 75 | 4800 |
| metabolite | DeepKernel-MetaRidge | 0.18187 | -0.00689 | [-0.02463, +0.01073] | 75 | 4800 |

#### 深度核配置审计

γ 分布 0 × 14, 0.25 × 8, 0.5 × 2, 0.75 × 3。RidgeReadout 的 α 分布 0.05 × 6, 0.25 × 10, 1 × 6, 4 × 2, 16 × 3。含深度核的靶点×模型配置为 1869/3456，此处计入回执内全部已登记靶点坐标。

### 本轮结果判读

DeepKernel-MetaRidge 的肾癌 strict donor 平均 ρ 为 0.27664，Δρ vs Ridge 为 +0.00914，95% CI 为 [+0.00041, +0.01757]。在 GAZE cohort paper specimen 的共同靶点上，Δρ 为 +0.01454，95% CI 为 [+0.00018, +0.03034]。在 GAZE cohort strict donor 的共同靶点上，Ridge 的点估计为 0.23832，DeepKernel-MetaRidge 为 0.22745，RankNet-RidgeReadout 为 0.23292。

v1.2 的 RankNet 在代谢物和脂质都取得最高点估计，分别为 0.04955 和 0.27272，相对 Ridge 的区间均跨零。共享编码器下，DeepKernel-MetaRidge 对 RankNet-RidgeReadout 的直接配对差在代谢物为 −0.02010，95% CI 为 [−0.03851, −0.00100]，在脂质为 −0.02641，95% CI 为 [−0.04501, −0.00746]。RankNet-RidgeReadout 在两类任务均高于 ProgramHub Direct，差值依次为 +0.07861 和 +0.17004，95% CI 分别为 [+0.04084, +0.11570] 和 [+0.11111, +0.22012]。

最终整库回归为 281 项通过，10 项因缺少 Metal/MPS 跳过。全部 105 份本地预测通过封存核验，两个独立评分进程均成功退出。

### SICC 实体网卡直连与 Track 3 试跑

到校园 SSH 地址的默认路由进入 `utun1024`。下面的连接绑定实体 Wi-Fi `en0`，已完成 SSH 公钥认证并登录 `login02`。系统路由与代理设置未修改。

```bash
ssh -B en0 -o ProxyCommand=none -o ProxyJump=none gpu.sicc.um.edu
```

已确认 `a100_batch`、`h800_batch` 处于 up，BulkFormer 模型文件的 SHA-256 与固定值一致。SICC 上的肾癌 RNA-only 包位于 `$HOME/metacompass-v8/paper-native-final-75ce28e/inputs`。CPTAC 的基因符号映射覆盖模型词表的 77.9%。仅部署 Track 3 的源码与公开基因注释，源目录为 `$HOME/metacompass-v8/nextgen/source/track3-3be8d6d-20261126`。

CPTAC strict donor 单旋转已提交 A100。冻结模型为 `30533`，LoRA 为 `30534`，依赖 `afterok:30533`。作业日志位于 `$HOME/metacompass-v8/nextgen/logs/track3-renal-pilot-20261126`。Slurm 首次复核显示冻结模型等待优先级，LoRA 等待依赖。

## Phase 2.5 · DeepKernel-MetaRidge v2

实际拟合快照 `e8c14e1`。凸核组合使用 `(1−θ) K_raw + θ K_aux`，θ 网格为 `0, 0.2, 0.4, 0.6, 0.8, 1`。保留 α 网格 `0.05, 0.25, 1, 4, 16` 和 γ 网格 `0, 0.25, 0.5, 0.75`。辅助视图可用 Rank、RBF、代谢基因、RankNet 或等权组合。每个拟合和嵌套验证分割分别在参考供体上训练高支持靶点编码器，候选 latent 为 16 或 128，五种子 `3019, 3027, 3041, 3053, 3061` 的隐表征各用参考均值和方差标准化后拼接。独立 RankNet 的六候选网格也包含 latent 128。v1.2 保留独立 RankNet 历史实验的预测聚合尺度，并同时封存 DeepKernel v2 的外折内 z-score 及未标准化预测。肾癌保留原预测尺度。

新结果存入 `artifacts/nextgen/phase25-20261127-v1`。各轮拟合使用供体或参考研究分组内折，仅在全部预测及坐标 SHA-256 校验通过后运行独立评分。配对区间使用 2,000 次供体块 bootstrap。历史结果用于配对比较，归档未被改写。

### v1.2 三外折实测

> 历史表的 v2 主列使用折内 z-score，Ridge 使用原始尺度。锁定结论以本文末尾的「v1.2 同口径公平审计」为准。

评分目录 `artifacts/nextgen/phase25-20261127-v1/v12/scored-v1`。独立复核 54 份盲态预测及 SHA-256，完整输出含 27 行宏平均、54 行研究级评分、216 行配对差值及 10791 行靶点评分。

| 口径 | 靶点数 | 方法 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | ---: | --- | ---: | ---: | --- |
| 代谢物 | 868 | Ridge | 0.02485 | +0.00000 | [+0.00000, +0.00000] |
| 代谢物 | 868 | MetaRidge-BulkFormer | 0.03018 | +0.00534 | [-0.00546, +0.01562] |
| 代谢物 | 868 | ProgramHub Direct | -0.04076 | -0.06561 | [-0.09850, -0.03042] |
| 代谢物 | 868 | RankNet | 0.04955 | +0.02470 | [-0.00336, +0.04976] |
| 代谢物 | 868 | RankNet (5-seed) | 0.05526 | +0.03041 | [+0.00233, +0.05485] |
| 代谢物 | 868 | DeepKernel-MetaRidge | 0.01774 | -0.00710 | [-0.02702, +0.01434] |
| 代谢物 | 868 | DeepKernel-MetaRidge v2 | 0.09935 | +0.07450 | [+0.03848, +0.10656] |
| 代谢物 | 868 | DeepKernel-MetaRidge v2 raw | 0.03148 | +0.00664 | [-0.01171, +0.02360] |
| 脂质 | 256 | Ridge | 0.25341 | +0.00000 | [+0.00000, +0.00000] |
| 脂质 | 256 | MetaRidge-BulkFormer | 0.24397 | -0.00944 | [-0.02056, +0.00088] |
| 脂质 | 256 | ProgramHub Direct | 0.10018 | -0.15323 | [-0.19613, -0.10435] |
| 脂质 | 256 | RankNet | 0.27272 | +0.01932 | [-0.00515, +0.04248] |
| 脂质 | 256 | RankNet (5-seed) | 0.28933 | +0.03592 | [+0.00813, +0.06245] |
| 脂质 | 256 | DeepKernel-MetaRidge | 0.24381 | -0.00960 | [-0.03350, +0.01281] |
| 脂质 | 256 | DeepKernel-MetaRidge v2 | 0.29341 | +0.04000 | [+0.01272, +0.06404] |
| 脂质 | 256 | DeepKernel-MetaRidge v2 raw | 0.24014 | -0.01326 | [-0.03654, +0.01014] |
| 核实代谢物 | 75 | Ridge | 0.18876 | +0.00000 | [+0.00000, +0.00000] |
| 核实代谢物 | 75 | MetaRidge-BulkFormer | 0.18942 | +0.00066 | [-0.01718, +0.01733] |
| 核实代谢物 | 75 | ProgramHub Direct | 0.01005 | -0.17871 | [-0.22833, -0.12625] |
| 核实代谢物 | 75 | RankNet | 0.20535 | +0.01658 | [-0.00619, +0.03852] |
| 核实代谢物 | 75 | RankNet (5-seed) | 0.20619 | +0.01743 | [-0.00295, +0.03800] |
| 核实代谢物 | 75 | DeepKernel-MetaRidge | 0.18187 | -0.00689 | [-0.02463, +0.01073] |
| 核实代谢物 | 75 | DeepKernel-MetaRidge v2 | 0.22672 | +0.03796 | [+0.01633, +0.05997] |
| 核实代谢物 | 75 | DeepKernel-MetaRidge v2 raw | 0.19403 | +0.00527 | [-0.01690, +0.02773] |

| 口径 | RankNet 3→5 种子 CI 宽度 | DeepKernel v1→v2 CI 宽度 | v2 fold-z Δρ vs raw | 配对 95% CI |
| --- | ---: | ---: | ---: | --- |
| 代谢物 | 0.05312 → 0.05251 | 0.04136 → 0.06808 | +0.06786 | [+0.04252, +0.09100] |
| 脂质 | 0.04763 → 0.05431 | 0.04631 → 0.05132 | +0.05326 | [+0.03516, +0.07057] |
| 核实代谢物 | 0.04470 → 0.04095 | 0.03536 → 0.04364 | +0.03269 | [+0.02020, +0.04414] |

`pairs.tsv` 提供与历史 RankNet、v1、MetaRidge-BulkFormer 及 ProgramHub Direct 的直接配对比较。

DeepKernel v2 的三个标准化端点均取得正的成对区间下界，三个区间均比 v1 宽。原始尺度的三个区间均跨零。FUSCC 三个外折均选中 latent 128。FUSCC 标准化结果为 ρ 0.15245，对 Ridge 的 Δρ 为 +0.03279 [+0.01839, +0.04609]，原始尺度为 ρ 0.10721。

- DeepKernel 选中 latent 分布 [(16, 10), (128, 17)]
- DeepKernel 选中 γ 分布 [(0.0, 16), (0.25, 5), (0.5, 4), (0.75, 2)]
- DeepKernel 靶点核权重 θ 分布 [(0.0, 24), (0.2, 70), (0.4, 67), (0.6, 92), (0.8, 336), (1.0, 2867)]

### UnitedMet 肾癌与 GAZE 实测

评分目录 `artifacts/nextgen/phase25-20261127-v1/renal/scored-v1`。独立复核 8 份盲态预测及 SHA-256，完整输出含 80 行宏平均、184 行研究级评分、304 行配对差值及 37192 行靶点评分。

| 口径 | 靶点范围 | 靶点数 | Ridge ρ | v1 ρ | v2 ρ | v2 Δρ vs Ridge | 配对 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 肾癌 strict_donor | all | 1644 | 0.26750 | 0.27664 | 0.27772 | +0.01021 | [+0.00014, +0.01930] |
| 肾癌 strict_donor | verified | 544 | 0.23883 | 0.23346 | 0.24142 | +0.00259 | [-0.02006, +0.02329] |
| 肾癌 paper_specimen | all | 1678 | 0.31172 | 0.31959 | 0.33310 | +0.02138 | [+0.01204, +0.03112] |
| 肾癌 paper_specimen | verified | 557 | 0.31860 | 0.33402 | 0.33819 | +0.01958 | [+0.00405, +0.03634] |
| GAZE cohort · strict_donor | all | 346 | 0.23832 | 0.22745 | 0.24345 | +0.00514 | [-0.02121, +0.03152] |
| GAZE cohort · paper_specimen | all | 357 | 0.30859 | 0.32313 | 0.33002 | +0.02143 | [+0.00362, +0.04038] |
| GAZE cohort + targets · strict_donor | all | 28 | 0.14141 | 0.11626 | 0.16277 | +0.02136 | [-0.05804, +0.09443] |
| GAZE cohort + targets · paper_specimen | all | 30 | 0.19014 | 0.19404 | 0.19217 | +0.00204 | [-0.02696, +0.03351] |

| strict_donor 队列 | Ridge ρ | v1 ρ | v2 ρ | v2 Δρ vs Ridge | 配对 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| CPTAC | 0.29538 | 0.30489 | 0.31087 | +0.01549 | [-0.00025, +0.03167] |
| CPTAC_val | 0.34790 | 0.36571 | 0.36431 | +0.01641 | [+0.00263, +0.03027] |
| RC18 | 0.20048 | 0.20696 | 0.20470 | +0.00421 | [-0.02145, +0.02723] |
| RC20 | 0.22625 | 0.22900 | 0.23099 | +0.00475 | [-0.01746, +0.02376] |

| 口径 | v2 Δρ vs v1 | 配对 95% CI |
| --- | ---: | --- |
| 肾癌 strict_donor | +0.00108 | [-0.00634, +0.00820] |
| 肾癌 paper_specimen | +0.01351 | [+0.00841, +0.01845] |
| GAZE cohort · strict_donor | +0.01600 | [-0.01110, +0.04086] |
| GAZE cohort · paper_specimen | +0.00689 | [-0.00089, +0.01378] |
| GAZE cohort + targets · strict_donor | +0.04651 | [-0.02610, +0.10716] |
| GAZE cohort + targets · paper_specimen | -0.00186 | [-0.02468, +0.01675] |

- DeepKernel 选中 latent 分布 [(16, 2), (128, 6)]
- DeepKernel 选中 γ 分布 [(0.0, 6), (0.25, 2)]
- DeepKernel 靶点核权重 θ 分布 [(0.0, 8), (0.2, 62), (0.4, 57), (0.6, 1246), (0.8, 1306), (1.0, 6497)]

肾癌 strict_donor 四队列点估计均高于 Ridge，宏平均配对区间下界为 +0.00014。v2 相对 v1 的 strict_donor 差值区间跨零，paper_specimen 的配对提升为 +0.01351 [+0.00841, +0.01845]。GAZE cohort + targets 的两套口径点估计均超过 Ridge，配对区间均跨零。

### Washington → Sydney 外部盲测

新增 `metacompass.nextgen_cardiac_transfer forecast` 和独立 `score` 入口。拟合复用原注册的 28 名 Washington 左室供体、16 名 Sydney 供体、RNA 共用基因轴和 RefMet 靶点交集。原 BulkFormer 词表由固定 checkpoint 的 manifest 核验，仅用于对齐基因轴。年龄和性别只用于独立评分。两份 Sydney 预测及坐标的 SHA-256 必须同时通过验证，评分才可读定量文件；正离子主面板复用年龄×性别分组和整供体行交换，要求对 Ridge、RankNet 与 DeepKernel v2 各枚举 829,440 次。合成测试验证哈希不符时拒绝评分，以及完整置换次数、组大小和分解恒等式。

已恢复并核对 Sydney 的 RNA counts、GEO 样本元数据及 Workbench 的 factors、analysis、metabolites，五个文件的 SHA-256 与已注册版本一致；Washington 靶点注释及 BulkFormer 原词表也已核对。公开 NCBI 当前版 `Homo_sapiens.gene_info.gz` 的 SHA-256 为 `9441c3aaa43cb867d2192184f232141ffaca627e13fe67237a35ddf04620c1e7`，协议固定值为 `16956ce7817523383177da811d6b069ed1f624fd51d057cce4023a9909a51417`。本地及 SICC 已核查路径中也未找到 Washington `cardiac-stable-replay` 对应的 `completed.json`、`AN008898_M.npz`、`AN008899_M.npz`。真实运行在输入指纹门控处停止，因此没有 Sydney 新预测锁、实测分数或置换 p 值。Sydney 定量结局保持封存。

已从 Ensembl 官方源恢复完整的 release 104 GTF，gzip CRC 通过，SHA-256 为 `6dc7409630ac40446c62d401394f64b6710c03296bfdf7dc61376efd03b1e61f`。收到原 Washington 回执后可比对其固定指纹。

### SICC Track 3 · CPTAC strict_donor

2026-11-27 00:27（北京时间）经 `en0` 直连，以 `squeue`、`sacct` 和产物目录复核。

| 作业 | 模式 | 状态 | 已运行 |
| --- | --- | --- | --- |
| 30533 | frozen | PENDING · Priority | 00:00:00 |
| 30534 | LoRA | PENDING · Dependency | 00:00:00 |

日志目录仅有提交记录，两个作业均无预测回执。kernel 模式没有对应作业；三种模式均无此轮 CPTAC 实测分。当前已核对同口径 CPTAC 基线为 Ridge 0.29538、DeepKernel v1 0.30489、DeepKernel v2 0.31087。H800 放量待架构决策。

### 本地验证

全量回归 286 通过，10 项 Metal/MPS 测试因设备在该进程不可用而跳过。额外检查 62 个真实预测回执的哈希和五种子，所有回执均记录 `query_outcomes_read=0`。v1.2 的 27 份 DeepKernel v2 原始及标准化预测缺失掩码一致；所有有效靶点在各外折内的均值为 0、标准差为 1。独立 RankNet 的 latent 128 在 27 个面板外折中入选 13 次。

## Phase 2.5 收尾 · 同口径公平审计与心脏复现

### v1.2 同口径公平审计

独立脚本 `scripts/audit_nextgen_v12.py` 复用全部封存预测与原开发外折，训练次数为零。所有方法在同一口径内使用同一观测和靶点支持，95% CI 来自 2,000 次不分模型的成对供体块抽样。折内 z-score 针对每个外折、每个靶点和五种方法，在共同的有限预测位置上分别计算总体标准差，转换过程仅使用预测。逐折 Spearman 先在各研究内平均靶点，再对研究及三个外折等权平均。逐折合格靶点须有至少 8 名观测供体且真值有变异，表中逐折靶点数为合格外折×靶点计数。

#### 原始尺度 Pooled OOF

| 口径 | 方法 | 靶点数 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | --- | ---: | ---: | ---: | --- |
| 代谢物 | Ridge | 868 | 0.02485 | +0.000000 | [+0.00000, +0.00000] |
| 代谢物 | MetaRidge-BulkFormer | 868 | 0.03018 | +0.005336 | [-0.00546, +0.01562] |
| 代谢物 | ProgramHub Direct | 868 | -0.04076 | -0.065608 | [-0.09850, -0.03042] |
| 代谢物 | RankNet (5-seed) | 868 | 0.05526 | +0.030411 | [+0.00233, +0.05485] |
| 代谢物 | DeepKernel-MetaRidge v2 | 868 | 0.03148 | +0.006637 | [-0.01171, +0.02360] |
| 脂质 | Ridge | 256 | 0.25341 | +0.000000 | [+0.00000, +0.00000] |
| 脂质 | MetaRidge-BulkFormer | 256 | 0.24397 | -0.009440 | [-0.02056, +0.00088] |
| 脂质 | ProgramHub Direct | 256 | 0.10018 | -0.153232 | [-0.19613, -0.10435] |
| 脂质 | RankNet (5-seed) | 256 | 0.28933 | +0.035922 | [+0.00813, +0.06245] |
| 脂质 | DeepKernel-MetaRidge v2 | 256 | 0.24014 | -0.013263 | [-0.03654, +0.01014] |
| 核实代谢物 | Ridge | 75 | 0.18876 | +0.000000 | [+0.00000, +0.00000] |
| 核实代谢物 | MetaRidge-BulkFormer | 75 | 0.18942 | +0.000656 | [-0.01718, +0.01733] |
| 核实代谢物 | ProgramHub Direct | 75 | 0.01005 | -0.178708 | [-0.22833, -0.12625] |
| 核实代谢物 | RankNet (5-seed) | 75 | 0.20619 | +0.017433 | [-0.00295, +0.03800] |
| 核实代谢物 | DeepKernel-MetaRidge v2 | 75 | 0.19403 | +0.005272 | [-0.01690, +0.02773] |

#### 统一外折内 z-score 的 Pooled OOF

| 口径 | 方法 | 靶点数 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | --- | ---: | ---: | ---: | --- |
| 代谢物 | Ridge | 868 | 0.11017 | +0.000000 | [+0.00000, +0.00000] |
| 代谢物 | MetaRidge-BulkFormer | 868 | 0.09932 | -0.010855 | [-0.02361, +0.00043] |
| 代谢物 | ProgramHub Direct | 868 | 0.05617 | -0.054005 | [-0.08091, -0.02680] |
| 代谢物 | RankNet (5-seed) | 868 | 0.09105 | -0.019122 | [-0.04264, +0.00381] |
| 代谢物 | DeepKernel-MetaRidge v2 | 868 | 0.09935 | -0.010825 | [-0.03882, +0.01542] |
| 脂质 | Ridge | 256 | 0.30609 | +0.000000 | [+0.00000, +0.00000] |
| 脂质 | MetaRidge-BulkFormer | 256 | 0.29862 | -0.007470 | [-0.01827, +0.00230] |
| 脂质 | ProgramHub Direct | 256 | 0.18627 | -0.119825 | [-0.16148, -0.07482] |
| 脂质 | RankNet (5-seed) | 256 | 0.31384 | +0.007750 | [-0.01504, +0.03091] |
| 脂质 | DeepKernel-MetaRidge v2 | 256 | 0.29341 | -0.012685 | [-0.03354, +0.00896] |
| 核实代谢物 | Ridge | 75 | 0.22914 | +0.000000 | [+0.00000, +0.00000] |
| 核实代谢物 | MetaRidge-BulkFormer | 75 | 0.22759 | -0.001549 | [-0.01804, +0.01377] |
| 核实代谢物 | ProgramHub Direct | 75 | 0.07806 | -0.151072 | [-0.20660, -0.09330] |
| 核实代谢物 | RankNet (5-seed) | 75 | 0.23598 | +0.006845 | [-0.01078, +0.02642] |
| 核实代谢物 | DeepKernel-MetaRidge v2 | 75 | 0.22672 | -0.002413 | [-0.01925, +0.01463] |

#### 逐外折计算后等权平均 Spearman

| 口径 | 方法 | 靶点数 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | --- | ---: | ---: | ---: | --- |
| 代谢物 | Ridge | 2396 | 0.10943 | +0.000000 | [+0.00000, +0.00000] |
| 代谢物 | MetaRidge-BulkFormer | 2396 | 0.09726 | -0.012168 | [-0.02275, -0.00032] |
| 代谢物 | ProgramHub Direct | 2396 | 0.05327 | -0.056166 | [-0.08795, -0.02373] |
| 代谢物 | RankNet (5-seed) | 2396 | 0.09300 | -0.016434 | [-0.03904, +0.00674] |
| 代谢物 | DeepKernel-MetaRidge v2 | 2396 | 0.10196 | -0.007471 | [-0.03104, +0.01766] |
| 脂质 | Ridge | 768 | 0.30920 | +0.000000 | [+0.00000, +0.00000] |
| 脂质 | MetaRidge-BulkFormer | 768 | 0.30072 | -0.008472 | [-0.02027, +0.00407] |
| 脂质 | ProgramHub Direct | 768 | 0.18785 | -0.121349 | [-0.15683, -0.07599] |
| 脂质 | RankNet (5-seed) | 768 | 0.31458 | +0.005386 | [-0.01724, +0.02770] |
| 脂质 | DeepKernel-MetaRidge v2 | 768 | 0.29496 | -0.014236 | [-0.03397, +0.00870] |
| 核实代谢物 | Ridge | 225 | 0.23651 | +0.000000 | [+0.00000, +0.00000] |
| 核实代谢物 | MetaRidge-BulkFormer | 225 | 0.22784 | -0.008672 | [-0.02440, +0.00741] |
| 核实代谢物 | ProgramHub Direct | 225 | 0.08324 | -0.153272 | [-0.20836, -0.08702] |
| 核实代谢物 | RankNet (5-seed) | 225 | 0.23651 | -0.000002 | [-0.01929, +0.02160] |
| 核实代谢物 | DeepKernel-MetaRidge v2 | 225 | 0.22894 | -0.007571 | [-0.02624, +0.01159] |

统一 z-score 后 Ridge 的代谢物、脂质及核实代谢物 ρ 为 0.11017、0.30609、0.22914。v2 在三项统一 z-score 及三项折内平均比较中的 Δρ 点估计均低于零，六个配对区间均跨零。五种子 RankNet 在原始尺度的代谢物和脂质仍有正的配对区间下界，在两种折内口径的配对区间均跨零。

宏平均表及逐研究、逐外折数据在 `artifacts/nextgen/phase25-closure-20261127-v1/v12`，原 Phase 2.5 评分存档保留原样。

### Washington → Sydney · 公开重建与盲态评分

公开重建使用 Ensembl 104 exon-union 长度和唯一稳定基因 ID 规则。新版 Washington GEO 样本元数据与 NCBI gene_info 的实际 SHA-256 写入重建回执。通过原 Workbench 元数据与 targeted-QC 规则复核 28 名 Washington 左室拟合供体；Sydney 仍为 16 名供体，共用 RNA 分母 24,735 个基因，模型轴 19,046 个基因。

独立封存 Ridge 两份预测后查验官方 Sydney 定量文件的原注册哈希。Ridge 正离子 13 靶点、208 个观测，ρ = 0.1513574661；负离子 14 靶点、221 个观测，ρ = 0.0651699141。两项均精确复现归档的四位小数。门控通过后，RankNet 和 DeepKernel v2 仅使用已重建 Washington 拟合包与 Sydney RNA 生成预测，拟合进程没有 Sydney 定量路径。新的预测和坐标均经 SHA-256 核验后独立评分。

| 面板 | 方法 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | --- | ---: | ---: | --- |
| 正离子 · 13 靶点 | Ridge | 0.15136 | 0.00000 | [0.00000, 0.00000] |
| 正离子 · 13 靶点 | RankNet 五种子 | 0.12834 | −0.02302 | [−0.13111, +0.09176] |
| 正离子 · 13 靶点 | DeepKernel v2 | 0.13643 | −0.01493 | [−0.11689, +0.08887] |
| 负离子 · 14 靶点 | Ridge | 0.06517 | 0.00000 | [0.00000, 0.00000] |
| 负离子 · 14 靶点 | RankNet 五种子 | 0.16728 | +0.10211 | [+0.02755, +0.16501] |
| 负离子 · 14 靶点 | DeepKernel v2 | 0.11055 | +0.04538 | [−0.05220, +0.13016] |

正离子主面板四个年龄×性别组的大小为 6、4、4、2。以相同缺失观测模式为约束，在组内置换完整供体行。每个模型均枚举 829,440 次，报告双侧精确 P。负离子面板按原协议报告描述性分解。

| 面板 | 方法 | 组内贡献 | 组间贡献 | 条件 ρ | 精确 P |
| --- | --- | ---: | ---: | ---: | ---: |
| 正离子 | Ridge | 0.01210 | 0.13925 | 0.01266 | 0.891970 |
| 正离子 | RankNet 五种子 | 0.05177 | 0.07657 | 0.07023 | 0.493932 |
| 正离子 | DeepKernel v2 | 0.05586 | 0.08056 | 0.07079 | 0.517464 |
| 负离子 | Ridge | 0.00632 | 0.05885 | 0.01094 | — |
| 负离子 | RankNet 五种子 | 0.06768 | 0.09960 | 0.10533 | — |
| 负离子 | DeepKernel v2 | 0.06205 | 0.04850 | 0.07674 | — |

重建训练包、Ridge 复现门控、两轮预测锁和完整评分见 `artifacts/nextgen/phase25-closure-20261127-v1/cardiac`。最终预测锁 SHA-256 为 `6e4293c56244a65509848c7b7063de86e88ff8b441f7409e6111b26f9e6a219a`。

### SICC · H800 迁移条件复核

2026-11-27 01:42（北京时间）经 `en0` 直连。三个 H800 节点均为 mixed，按 Slurm 的 GPU TRES 分别占用 3/3、4/4、3/3；A100 两个可调度节点分别占用 8/8，第三台在 draining。H800 与 A100 分别有 10 和 11 条待调度记录。保留 A100 的 `30533`（Priority）和 `30534`（Dependency），本次未触发迁移或补交 kernel。

同口径评分重跑的六张 TSV 逐字节一致。全量回归 288 项通过，10 项因 Metal/MPS 不可用跳过。

## Phase 3 · CMUH 肝癌 RNA–脂质组本地实测

独立入口为 `metacompass.nextgen_cmuh_hcc`。对照表的 SHA-256 与 `CROSSWALK_SHA256` 一致，两份 GEO TPM 表以系列 SOFT 文件、GSM、文库列名和组织标签验证，完整文件指纹见设计回执。ST005107 AN008693 的绝对 pmol 文本头部 SHA-256 与 `HEADER_SHA256` 一致。文本数据区的一行少一个尾字段。同分析的官方 JSON 确认其余 167 个坐标一致且尾字段为空。该位置保留为缺失，2,324 个脂质坐标全部进入固定预测轴。数值零保留为原始观测，空白保留为 NaN，实测数值取自然对数 `log1p(pmol)`。 [作者对照表](https://zenodo.org/records/22057859) · [肿瘤 RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242315) · [邻近组织 RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE339353) · [Workbench pmol](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005107/mwtab/txt)

RNA 共有 60,617 个 Ensembl 基因。纳入 67 名供体、122 份配对 RNA 与脂质组样本，含肿瘤 59 份、邻近组织 63 份。55 名供体同时具有两种组织。同一名供体的全部样本进入同一外折。A 轨仅用肿瘤训练，B 轨仅用邻近组织训练，C 轨在两种组织上联合训练并独立按组织评分。C 轨从同一外折的两份预测计算配对差，报告训练尺度的 `log1p(T) − log1p(N)`，以及反变换到 pmol 后的 `log2(T/N)`。后者的分子、分母须均严格为正，且四个模型共享这一支持。

每轨每折有独立拟合标签包，训练进程只打开本折拟合标签和 RNA 坐标。Ridge 在拟合供体的内折上选择 `log/rank` 与 α。AdaptiveMetaRidge 为 inductive，RankNet 和 DeepKernel v2 使用固定五种子，四个模型先输出相同的 `log1p(pmol)` 尺度。评分进程校验全部 9 份预测的 SHA-256 及坐标后才读评估值。每个评分端点只保留在全部三折均有至少 8 名共同观测供体且真值有变异的脂质。三个评分口径共用每端点的靶点和观测交集，区间使用 2,000 次配对供体块 bootstrap。

共有 84,912 个数值观测，其中 0 个原始零，以及 198,616 个空白。全部 9 份预测及拟合包 SHA-256 已独立复核。产物目录为 `artifacts/nextgen/phase3-cmuh-hcc-20261127-v1`。

| 端点 | 合格供体 | 外折供体数 0/1/2 | 共同靶点 | 共同观测 | 外折共同观测数 0/1/2 |
| --- | ---: | --- | ---: | ---: | --- |
| A · 肿瘤 | 59 | 19 / 21 / 19 | 657 | 32050 | 9893 / 11774 / 10383 |
| B · 邻近组织 | 63 | 22 / 19 / 22 | 672 | 37124 | 12883 / 11251 / 12990 |
| C · 肿瘤 | 59 | 19 / 21 / 19 | 657 | 32050 | 9893 / 11774 / 10383 |
| C · 邻近组织 | 63 | 22 / 19 / 22 | 672 | 37124 | 12883 / 11251 / 12990 |
| C · 配对 log1p 差值 | 55 | 18 / 18 / 19 | 502 | 23844 | 7506 / 8003 / 8335 |
| C · 配对 log₂(T/N) | 55 | 18 / 18 / 19 | 497 | 23542 | 7416 / 7890 / 8236 |

### 主公平口径 · 逐外折等权平均 Spearman

| 端点 | 模型 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | --- | ---: | ---: | --- |
| A · 肿瘤 | Raw RNA Ridge | 0.22559 | +0.00000 | [+0.00000, +0.00000] |
| A · 肿瘤 | AdaptiveMetaRidge inductive | 0.22095 | -0.00464 | [-0.02795, +0.01740] |
| A · 肿瘤 | RankNet (5-seed) | 0.25842 | +0.03283 | [-0.01437, +0.07321] |
| A · 肿瘤 | DeepKernel-MetaRidge v2 | 0.22549 | -0.00010 | [-0.04816, +0.04324] |
| B · 邻近组织 | Raw RNA Ridge | 0.15260 | +0.00000 | [+0.00000, +0.00000] |
| B · 邻近组织 | AdaptiveMetaRidge inductive | 0.18030 | +0.02769 | [-0.00313, +0.05550] |
| B · 邻近组织 | RankNet (5-seed) | 0.17352 | +0.02092 | [-0.02314, +0.06061] |
| B · 邻近组织 | DeepKernel-MetaRidge v2 | 0.17832 | +0.02571 | [-0.00957, +0.05351] |
| C · 肿瘤 | Raw RNA Ridge | 0.25127 | +0.00000 | [+0.00000, +0.00000] |
| C · 肿瘤 | AdaptiveMetaRidge inductive | 0.25209 | +0.00082 | [-0.02657, +0.02900] |
| C · 肿瘤 | RankNet (5-seed) | 0.25118 | -0.00009 | [-0.04392, +0.04755] |
| C · 肿瘤 | DeepKernel-MetaRidge v2 | 0.27464 | +0.02337 | [-0.02974, +0.07491] |
| C · 邻近组织 | Raw RNA Ridge | 0.14348 | +0.00000 | [+0.00000, +0.00000] |
| C · 邻近组织 | AdaptiveMetaRidge inductive | 0.18223 | +0.03876 | [+0.01119, +0.06095] |
| C · 邻近组织 | RankNet (5-seed) | 0.14384 | +0.00036 | [-0.02532, +0.02612] |
| C · 邻近组织 | DeepKernel-MetaRidge v2 | 0.15250 | +0.00903 | [-0.02558, +0.04220] |
| C · 配对 log1p 差值 | Raw RNA Ridge | 0.21620 | +0.00000 | [+0.00000, +0.00000] |
| C · 配对 log1p 差值 | AdaptiveMetaRidge inductive | 0.21970 | +0.00350 | [-0.02539, +0.03205] |
| C · 配对 log1p 差值 | RankNet (5-seed) | 0.19284 | -0.02335 | [-0.06894, +0.02466] |
| C · 配对 log1p 差值 | DeepKernel-MetaRidge v2 | 0.22764 | +0.01144 | [-0.04257, +0.06448] |
| C · 配对 log₂(T/N) | Raw RNA Ridge | 0.20929 | +0.00000 | [+0.00000, +0.00000] |
| C · 配对 log₂(T/N) | AdaptiveMetaRidge inductive | 0.21592 | +0.00663 | [-0.02261, +0.03693] |
| C · 配对 log₂(T/N) | RankNet (5-seed) | 0.18999 | -0.01930 | [-0.06460, +0.03002] |
| C · 配对 log₂(T/N) | DeepKernel-MetaRidge v2 | 0.22684 | +0.01755 | [-0.03831, +0.07120] |

### 全模型统一折内 z-score 的 Pooled OOF

| 端点 | 模型 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | --- | ---: | ---: | --- |
| A · 肿瘤 | Raw RNA Ridge | 0.22697 | +0.00000 | [+0.00000, +0.00000] |
| A · 肿瘤 | AdaptiveMetaRidge inductive | 0.22258 | -0.00439 | [-0.02606, +0.01660] |
| A · 肿瘤 | RankNet (5-seed) | 0.26147 | +0.03450 | [-0.01265, +0.07924] |
| A · 肿瘤 | DeepKernel-MetaRidge v2 | 0.23283 | +0.00586 | [-0.04348, +0.05055] |
| B · 邻近组织 | Raw RNA Ridge | 0.14500 | +0.00000 | [+0.00000, +0.00000] |
| B · 邻近组织 | AdaptiveMetaRidge inductive | 0.17421 | +0.02922 | [-0.00037, +0.05814] |
| B · 邻近组织 | RankNet (5-seed) | 0.16587 | +0.02087 | [-0.02274, +0.06073] |
| B · 邻近组织 | DeepKernel-MetaRidge v2 | 0.17519 | +0.03019 | [-0.00589, +0.06425] |
| C · 肿瘤 | Raw RNA Ridge | 0.25405 | +0.00000 | [+0.00000, +0.00000] |
| C · 肿瘤 | AdaptiveMetaRidge inductive | 0.25572 | +0.00167 | [-0.02391, +0.03081] |
| C · 肿瘤 | RankNet (5-seed) | 0.25376 | -0.00030 | [-0.04601, +0.05004] |
| C · 肿瘤 | DeepKernel-MetaRidge v2 | 0.28075 | +0.02670 | [-0.03033, +0.08205] |
| C · 邻近组织 | Raw RNA Ridge | 0.13934 | +0.00000 | [+0.00000, +0.00000] |
| C · 邻近组织 | AdaptiveMetaRidge inductive | 0.17933 | +0.03999 | [+0.01339, +0.06242] |
| C · 邻近组织 | RankNet (5-seed) | 0.13778 | -0.00156 | [-0.02888, +0.02544] |
| C · 邻近组织 | DeepKernel-MetaRidge v2 | 0.15210 | +0.01276 | [-0.02076, +0.04443] |
| C · 配对 log1p 差值 | Raw RNA Ridge | 0.22207 | +0.00000 | [+0.00000, +0.00000] |
| C · 配对 log1p 差值 | AdaptiveMetaRidge inductive | 0.22781 | +0.00573 | [-0.02115, +0.03667] |
| C · 配对 log1p 差值 | RankNet (5-seed) | 0.19920 | -0.02288 | [-0.07110, +0.02541] |
| C · 配对 log1p 差值 | DeepKernel-MetaRidge v2 | 0.23691 | +0.01484 | [-0.04062, +0.07030] |
| C · 配对 log₂(T/N) | Raw RNA Ridge | 0.21768 | +0.00000 | [+0.00000, +0.00000] |
| C · 配对 log₂(T/N) | AdaptiveMetaRidge inductive | 0.22417 | +0.00649 | [-0.02139, +0.03762] |
| C · 配对 log₂(T/N) | RankNet (5-seed) | 0.19638 | -0.02130 | [-0.07118, +0.02938] |
| C · 配对 log₂(T/N) | DeepKernel-MetaRidge v2 | 0.23566 | +0.01798 | [-0.03834, +0.07539] |

### 原始尺度 Pooled OOF

| 端点 | 模型 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | --- | ---: | ---: | --- |
| A · 肿瘤 | Raw RNA Ridge | 0.18458 | +0.00000 | [+0.00000, +0.00000] |
| A · 肿瘤 | AdaptiveMetaRidge inductive | 0.19231 | +0.00773 | [-0.01481, +0.02799] |
| A · 肿瘤 | RankNet (5-seed) | 0.24276 | +0.05818 | [+0.00937, +0.10433] |
| A · 肿瘤 | DeepKernel-MetaRidge v2 | 0.19636 | +0.01178 | [-0.03616, +0.05547] |
| B · 邻近组织 | Raw RNA Ridge | 0.10713 | +0.00000 | [+0.00000, +0.00000] |
| B · 邻近组织 | AdaptiveMetaRidge inductive | 0.14692 | +0.03978 | [+0.00927, +0.07023] |
| B · 邻近组织 | RankNet (5-seed) | 0.13313 | +0.02600 | [-0.01663, +0.06758] |
| B · 邻近组织 | DeepKernel-MetaRidge v2 | 0.13623 | +0.02909 | [-0.00810, +0.06104] |
| C · 肿瘤 | Raw RNA Ridge | 0.22340 | +0.00000 | [+0.00000, +0.00000] |
| C · 肿瘤 | AdaptiveMetaRidge inductive | 0.23553 | +0.01213 | [-0.01727, +0.04258] |
| C · 肿瘤 | RankNet (5-seed) | 0.23789 | +0.01449 | [-0.03280, +0.06619] |
| C · 肿瘤 | DeepKernel-MetaRidge v2 | 0.25146 | +0.02806 | [-0.02908, +0.08595] |
| C · 邻近组织 | Raw RNA Ridge | 0.10330 | +0.00000 | [+0.00000, +0.00000] |
| C · 邻近组织 | AdaptiveMetaRidge inductive | 0.15673 | +0.05343 | [+0.02708, +0.07719] |
| C · 邻近组织 | RankNet (5-seed) | 0.11309 | +0.00978 | [-0.02012, +0.04058] |
| C · 邻近组织 | DeepKernel-MetaRidge v2 | 0.08969 | -0.01361 | [-0.05345, +0.02386] |
| C · 配对 log1p 差值 | Raw RNA Ridge | 0.21435 | +0.00000 | [+0.00000, +0.00000] |
| C · 配对 log1p 差值 | AdaptiveMetaRidge inductive | 0.22327 | +0.00892 | [-0.01922, +0.04076] |
| C · 配对 log1p 差值 | RankNet (5-seed) | 0.20777 | -0.00658 | [-0.05850, +0.04477] |
| C · 配对 log1p 差值 | DeepKernel-MetaRidge v2 | 0.22482 | +0.01046 | [-0.04500, +0.06617] |
| C · 配对 log₂(T/N) | Raw RNA Ridge | 0.20897 | +0.00000 | [+0.00000, +0.00000] |
| C · 配对 log₂(T/N) | AdaptiveMetaRidge inductive | 0.21866 | +0.00969 | [-0.01970, +0.04248] |
| C · 配对 log₂(T/N) | RankNet (5-seed) | 0.20440 | -0.00457 | [-0.05847, +0.04777] |
| C · 配对 log₂(T/N) | DeepKernel-MetaRidge v2 | 0.22324 | +0.01427 | [-0.04338, +0.07279] |

全量回归 292 项通过，10 项因当前进程无 Metal/MPS 跳过。

同一组织在 A/C 肿瘤和 B/C 邻近组织中的靶点与观测坐标完全一致。主公平口径下，C 轨邻近组织的 AdaptiveMetaRidge 是唯一配对区间下界高于零的比较，Δρ 为 +0.03876 [+0.01119, +0.06095]，统一折内 z-score 后为 +0.03999 [+0.01339, +0.06242]。A 轨 RankNet 和 B 轨 AdaptiveMetaRidge 在原始尺度 Pooled OOF 的配对区间下界高于零，统一折内 z-score 和逐折平均口径的区间均跨零。两种配对差异中，DeepKernel v2 的点估计均最高，三种评分口径下的配对区间均跨零。

正式拟合代码为 `94956bf`。九个 Ridge 拟合中，五次选择 rank/α=0.05、三次选择 log/α=0.05、一次选择 rank/α=0.25。DeepKernel v2 的 latent 128 入选八次。每折选参及原始预测均记录在对应回执。

### SICC Track 3 · CPTAC 读回评分

2026-11-27 12:00（北京时间）复核。A100 的 frozen `30533` 与 LoRA `30534` 均已完成，退出码为 0，Slurm 用时分别为 00:01:48 和 00:59:50。两份预测通过 SHA-256 和 CPTAC strict_donor 坐标核验后，在本地对 155 个共同靶点、7,750 个共同观测评分。配对区间使用 2,000 次供体块 bootstrap。

| 方法 | ρ | Δρ vs Ridge | 配对 95% CI |
| --- | ---: | ---: | --- |
| Ridge | 0.29538 | 0.00000 | [0.00000, 0.00000] |
| DeepKernel v1 | 0.30489 | +0.00951 | [−0.00713, +0.02654] |
| DeepKernel v2 | 0.31087 | +0.01549 | [−0.00025, +0.03167] |
| BulkFormer MetToken frozen | 0.14555 | −0.14983 | [−0.21201, −0.08683] |
| BulkFormer MetToken LoRA | 0.16902 | −0.12636 | [−0.17909, −0.07128] |

kernel 模式仍无对应 CPTAC 作业。该单轮评分的原始表与回执位于 `artifacts/nextgen/track3-cptac-sicc-20261127-v1/`。
