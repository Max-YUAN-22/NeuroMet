# MetaCOMPASS v7 独立架构调研与技术设计评审

2026-11-21 · 评审基线为 PR #21 `725084f`，本地 v6 研究快照为 `2587bf0`。

本文使用 **[源码]** 标注可核对的实现，**[历史实测]** 标注仓库已报告的结果，**[本地实测]** 标注本轮只读诊断，**[推导]** 标注数学结论，**[估算]** 标注未 profile 的资源开销，**[待验]** 标注设计假设和未补齐的证据。没有启动 v7 实现、训练、网络约简或 Slurm 作业。Gemini 报告作为交叉评审材料使用。

## 1. 架构决策

**首选验证冻结 BulkRNABert 的逐基因表示，加全分辨率 Human-GEM 双图和可迁移的任务头。** 备选是同一代谢核心加从零训练的少量潜在 token 互通式基因编码器。两者共用反应、物种、分析物和任务契约，让项目能回答迁移是否优于从零训练，以及真实生化路线是否优于同容量的通用路线。只要真实图没有在合适的任务和匹配对照上增加可重用信息，就暂停扩容和大规模 RNA 预训练。保留强 source-specific Ridge 作为丰度预测基线和交付回退。

**保留 12,748 个反应和 8,374 个区室物种。** 本地矩阵只有 54,325 个非零项。稀疏消息传递和窄通道足以让全分辨率成为合理的第一版工程假设。物理域维持原始矩阵、边界和反应 ID。神经域允许按角色分发、衰减通用辅因子的消息，或者增加由子系统派生的模块 token。对需要求解的狭窄任务，只有在明确的培养基、保护集合及回映射验证后才考虑约简。

**代谢表征的首要证据来自两类有真实标签的迁移。** 临床组织轨测已配对的相对丰度。功能轨先争取有身份交集的 DepMap 单基因依赖，并将 NCI-60 消耗/释放作为正交验证。CPTAC 可监督酶蛋白丰度。RNA 重建可做输入编码预热和对照。稳态可行性属于受条件限制的归纳偏置。建议从分析物/反应局部监督和按源收缩开始，后续由已知边界和真实观察决定是否加入求解层。

**上线两项核心先验前置检查。** 第一项比较真实图、匹配重连和无图的冻结表征，检查任务梯度、路由干预以及新研究的变化。第二项比较原始 RNA、随机同架构与成熟 checkpoint，使用相同训练数据和头。真实图与冻结 RNA 表征可以各自成立或各自失败。技术验收和科研优先级见第 9 节。

## 2. PR #1–21 源码与训练记录审计

PR 编号和 head 由 GitHub API 核对。除 #11 外使用 Git 本地对象、各分支变更和相应训练记录。#11 是从 #9 分出的 WIP 评审分支，在当前本地 refs 中缺失，已读取 GitHub PR 的变更和实际模型补丁。#13 也从 #12 分支，故当前 checkout 缺少其专用文档。下表给出复核位置。历史 PR 的相对比较仅在原任务、支持面板及切分内成立。

| PR / head | 核对的模型或数据路径 | 可用于 v7 的历史结论 |
|---|---|---|
| [#1](https://github.com/Jerrist00741/MetaCOMPASS/pull/1) `f7f08e7` | `models/compass_adapter.py`、`metacompass/compass_workflow.py`、[Phase 0](phase0.md) | 外部 COMPASS-PT/LOCO 是独立冻结上游。按 checkpoint 固定轴、癌种码和 SHA，留下原生概念接口及可复现对照。 |
| [#2](https://github.com/Jerrist00741/MetaCOMPASS/pull/2) `be81257` | `models/metabolic.py::PathwayAttention/MetabolicEncoder`、`metacompass/protein.py`、[Phase 1](phase1.md) | 基于成员掩码的加权池化后才做通路 self-attention。UCEC 留出检验相对蛋白/侧网络，适合建立可复现 RNA 和蛋白基线。 |
| [#3](https://github.com/Jerrist00741/MetaCOMPASS/pull/3) `e04b1fa` | [research plan](research-plan.md)，实际提交以设计为主 | 建立 Stage A–D。计划本身没有训练结果。 |
| [#4](https://github.com/Jerrist00741/MetaCOMPASS/pull/4) `320f434` | `models/research.py::HierarchicalMetabolicTower`、`metacompass/foundation.py`、[Stage A](stage-a-foundation.md) | 基因/EC 只在线性固定池化中交互，注意力作用在 44 个通路 token。目标是 masked RNA。详见下文。 |
| [#5](https://github.com/Jerrist00741/MetaCOMPASS/pull/5) `3b9cb69` | `models/proteomic_transfer.py::ProteinTeacher/ProteinStudent`、[Stage B](stage-b-transfer.md) | 双模态学习使用 32 维全局蛋白教师、学生通路适配器和按研究 readout。预测蛋白与形成可迁移表示是两个问题。 |
| [#6](https://github.com/Jerrist00741/MetaCOMPASS/pull/6) `ca20b52` | `models/clinical_research.py::ClinicalResidual`、`metacompass/clinical_research.py`、[Stage C](stage-c-clinical.md) | 冻结 COMPASS、双向 MHA、池化后偏移 logits。Gide AUROC 0.627→0.628，同时 AP 0.727→0.728。 |
| [#7](https://github.com/Jerrist00741/MetaCOMPASS/pull/7) `bf4bbe3` | `metacompass/perturbation.py`、[Stage D](stage-d-perturbation.md) | 输入 RNA 剂量改变后重跑模型，测的是虚拟输入敏感性。实际 KO、反应通量和救援没有出现在这条验证中。 |
| [#8](https://github.com/Jerrist00741/MetaCOMPASS/pull/8) `69209eb` | `models/device_layers.py`、分折训练和 [Mac 报告](mac_training_report.md) | 修复冻结输入 LayerNorm 的 Metal 梯度路径，匹配 CPU/MPS，扩展训练。设备或更长训练并未改变 Stage A 的通路粒度。 |
| [#9](https://github.com/Jerrist00741/MetaCOMPASS/pull/9) `c9ef68a` | `metacompass/cancer_generalization.py`、`metacompass/clinical_research.py`、[generalization](generalization_report.md) | 整癌种 PDAC/GBM 蛋白留出以及临床 LOCO。保留 cis-Ridge 和真/乱配对对照。旧 GBM 蛋白与后来的 CAMP GBM 代谢是不同端点，独立性还需跨资源核对。 |
| [#10](https://github.com/Jerrist00741/MetaCOMPASS/pull/10) `e3bd853` | `models/structured_interaction.py::StructuredProteinTeacher/InteractionEncoder/PathSpecificHead`、[信息流审计](architecture_audit.md) | 固定支撑的模块/通路蛋白 token、双向预训练及局部蒸馏。输入来源和任务改变会改写局部表示增益。ICI 非氧化还原或通量验证。 |
| [#11](https://github.com/Jerrist00741/MetaCOMPASS/pull/11) `db9e085` | 补丁 `models/structured_immunometabolic.py::PathwayProteinTeacher/PathwayRNAStudent/ImmunometabolicInteractionEncoder`、`metacompass/structured_training.py`、该 PR 的 `docs/architecture_audit.md` | WIP 的可见掩码池化、蛋白通路 Transformer、可选免疫条件预训练。识别 44 通路中 61 对高重叠，重叠本身不能确立表征冗余或因果。合成测试不能外推实测。 |
| [#12](https://github.com/Jerrist00741/MetaCOMPASS/pull/12) `673732d` | `models/reference_metabolic.py::LocalMembership/ReferenceEncoder`、`metacompass/reference_benchmark.py`、[参考模型](reference_architecture_review.md) | 原生 Pathformer/PathTIGR/T2Pdecoder 复核。MetaCOMPASS 用匹配的稀疏、随机、非结构模型来检验蛋白监督与连边。复用参考模块与复刻原训练有不同证据口径。 |
| [#13](https://github.com/Jerrist00741/MetaCOMPASS/pull/13) `5e70675` | 该 head 的 `metacompass/transfer_optimization.py`、`metacompass/clinical_optimization.py`、`docs/representation_transfer_report.md` | 同架构比较真蛋白、局部蒸馏、全局配对、PCGrad。冻结探针统一，ICI 用交叉拟合偏移量。单个头表现不能证明共享表示变好。 |
| [#14](https://github.com/Jerrist00741/MetaCOMPASS/pull/14) `83976a4` | `models/routed_metabolic.py::RoutedStudent`、`metacompass/architecture_search.py`、[架构优化](architecture_optimization_report.md) | 追踪蛋白、重建、对齐损失向适配器/共享投影的梯度。部分臂的容量、训练预算和读出共同变化，不能把性能差直接归因于宽度。 |
| [#15](https://github.com/Jerrist00741/MetaCOMPASS/pull/15) `0bddc66` | `models/pathway_routing.py::PathwayPool/RoutedPathwayEncoder`、[匹配容量](capacity_pathway_routing.md) | 宽静态、宽自适应均约 13.92M。自适应比固定路由改善部分 native protein program，直接蛋白读出仍偏弱。加宽和路径信息利用是两项变量。 |
| [#16](https://github.com/Jerrist00741/MetaCOMPASS/pull/16) `3a9108a` | `models/sprint_decoder.py::MultiscaleProteinHead`、`metacompass/sprint_training.py`、[性能迭代](performance_sprint_report.md) | cis 锚定和多尺度蛋白 residual 有可测收益，沿用独立留出与嵌套 ICI。统计锚点贡献与表示贡献需分别报告。 |
| [#17](https://github.com/Jerrist00741/MetaCOMPASS/pull/17) `3e11dfa` | `metacompass/metabolite_benchmark.py`、`metacompass/unitedmet_reference.py`、[v3 基准](metabolic_v3_benchmark.md) | 新建实测分析物及 Human-GEM 注册表。UnitedMet 四研究归纳式 Ridge 0.2188，旧冻结通路表示+Ridge 0.073。全掩盖目标代谢的直推 UnitedMet 0.164，协议独立。 |
| [#18](https://github.com/Jerrist00741/MetaCOMPASS/pull/18) `c93ecc7` | `models/foundation_v3.py::FoundationV3/MetaboliteHead`、`metacompass/v3_adaptation.py`、[v3 实测](metabolic_v3_training.md) | 稀疏 GPR/反应/物种图。训练图 1,194 反应/1,423 物种/4,697 ports。全图已过 CPU/MPS 正反向诊断。真实/重连/通用图的差异区间跨零。 |
| [#19](https://github.com/Jerrist00741/MetaCOMPASS/pull/19) `42eb626` | `models/metabolic_v4.py::RNAEncoder/AssayReadout`、`metacompass/v4_paired_transfer.py`、[v4 实测](metabolic_v4_research.md) | 48 维 denoiser、Ridge residual 与分析物局部角色读出。CCLE held Lung 的真配对直接读出 0.2119、在谱系内乱配对 0.0368。跨源 frozen adapter 的真/乱配对差更小且区间跨零。 |
| [#20](https://github.com/Jerrist00741/MetaCOMPASS/pull/20) `10322d0` | `models/metabolic_v5.py::BiochemicalEncoder/MetaboliteQueryHead`、`metacompass/v5_experiment.py`、[v5 实测](metabolic_v5_research.md) | 全 GEM、真实布尔树、两个 8 维 exchange block、全局头+局部头+Ridge 锚点。历史六研究真实图 0.0732、随机图 0.0731、v4 初始化 RNA-only 0.0754。 |
| [#21](https://github.com/Jerrist00741/MetaCOMPASS/pull/21) `725084f` | `metacompass/v6_pretrain.py::MetabolicEncoder/PathwayDenoiser`、`models/metabolic_v6.py::MetabolicPredictor/reaction_ports`、[v6 实测](metabolic_v6_research.md) | 监督任务改为直接、多源相对丰度预测。宽 RNA denoiser 加浅层主干、角色基因集合和跨模态辅助头。首次锁定 GBM 神经 0.0566、selected Ridge 0.0779、secondary blend 0.0832。 |

### 2.1 为什么早期只有 44 token

**[源码]** `local_tokens` 先由固定 2,560 基因轴、表达值、可见掩码和 24 维嵌入构成 `[B,2560,24]`。`path_gene @ genes` 与 `enzyme_path_gene @ genes + path_enzyme_weight @ enzyme` 都在进入注意力前形成 `[B,44,24]`。`enzyme_path_gene` 是两张固定归一化 incidence 的乘积，各样本使用同一矩阵。连同覆盖率，`to_pathway` 把 49 维映射到 384 维，再给 6 层、8 头的 Transformer。最后 `gene_path @ to_gene(pathways) + gene` 反投影并重建。学习改变基因向量和 44 路之间的上下文，无法恢复固定组合已丢掉的患者内基因差异。它没有独立的样本特异酶复合物、反应、物种状态。#10 记录静态酶路径投影行秩 43，池化后的 token 间非线性都无法补回投影零空间。宽度六层主项约 `6×12×384²≈10.6M`。增加参数主要增加通路间的表示容量。  
[实现](../models/research.py) · [历史张量审计](architecture_audit.md)

### 2.2 全局读出、局部路线与 RNA 重建

- **[源码/历史实测] v3。** `LogicLevel` 用有掩码标量 soft-min/max，`Exchange` 走符号端口。`finish` 把全图均值投影叠加于 `x @ gene_id` 和全局 MLP。RNA 重建又叠加全局 gene projection 与反应路由的局部项。`MetaboliteHead` 通过全局线性及局部点积预测。冻结空间开发诊断报告局部 SD 0.00043–0.00069、全局 SD 0.103–0.587，分别为该诊断所定义通道。主真实图 0.2111 vs Ridge 0.2188，真实−重连 −0.0004，95% 区间 [−0.0056, 0.0085]。固定低 dropout 冻结臂 0.2202、部分 0.2183、全量 0.2131。这里有部分匹配的微调证据，最好的事后点估计不等于优胜策略。 [模型](../models/foundation_v3.py) · [诊断](metabolic-v3-training-results/development_representation.json) · [训练](metabolic_v3_training.md)
- **[源码/历史实测] v4–v5。** v4 的局部支撑是受测分析物的端口读出，RNA-only AE 的重建指标主要训练共享 RNA 路。v5 在 8 维全图上确实执行 GPR 与传递，`global_effect` 零初始化而 target-local 权重的初始 SD 为 0.01，之后两路拟合小幅 Ridge residual。v6 回查发现三 seed 120 更新仅见 157/168/154 个 CCLE 拟合供体，最终模型与 Ridge 按目标相关中位数 >0.9994。24 epoch 真实和随机图开发均上升，v5 真实 0.02728、随机 0.02747。源 rank 输入 SD 0.29 与旧权重输入 SD 0.99 不同，旧初始化结论含预处理混杂。全图历史负结果适用于已试的通道和目标。梯度饥饿、任务噪声、局部低宽度及训练覆盖各有可能。 [v4 读出](../models/metabolic_v4.py) · [v5 图](../models/metabolic_v5.py) · [v5 训练](metabolic_v5_research.md) · [v6 回查](metabolic_v6_research.md)
- **[源码/历史实测] v6。** 输入 `[B,3793]`→`[B,2304]`→`[B,512]`，只有一个残差 MLP `512→2304→512` 和重建头 `512→2304→3793`。两张 3,793×2,304 权重占 22.22M denoiser 的约 79%。可复用 encoder 12.29M，选定监督模型合计 14.94M。另有 `[B,G]→[B,256]` 样本投影与 `256→512→256` 残差块。全局 256→2,328 预测旁叠加两角色局部项，两个 gate 对全目标共享。`reaction_ports` 将所有 GPR 叶子取并集，系数按基因数分摊后按角色归一化，方向用界限符号许可。没有逐反应状态、复合体节点或物种间传递。`cross_modal_loss` 是 45% mask 的代谢 assay 自编码与同源 batch InfoNCE。监督 `masked_loss` 是同微批分子中心化平方误差与 0.075 倍 Pearson 项，相关项最少四观测。其估计方差和缺失模式捷径需消融检验。 [监督](../models/metabolic_v6.py) · [loss/采样](../metacompass/v6_experiment.py) · [训练曲线](metabolic-v6-results/pretraining/README.md)
- **[历史实测] 重建与迁移。** v5 重建延至 24 epoch 仍降但拓扑排序没有兑现。v6 两个宽度 equal-domain RNA loss 0.02084→0.02006，512 冻结开发点 0.05314 vs 匹配随机 0.03399。iPOP 33 人的个体内差值任务则 0.0082 vs 0.0956，配对区间 [−0.1800, −0.0152]，仅一个初始化对照，且相对直用 RNA 的间隔跨零。组织梯度、信噪比、输入移位和小样本正则化都是可检验机制。重建误差无法代替代谢学习目标。 [v6 探针及 iPOP](metabolic-v6-results/pretraining/README.md)

### 2.3 冻结、全量微调与新增只读诊断

**[源码]** 外部 GBM 冻结 0.1085 来自 512 维 dense encoder，经逐源中心/尺度和按目标的独立 Ridge 平均。历史结果中 `frozen_pathway` 是标签名。匹配初始权重 0.0985 用同样的 native 特征和惩罚 8。主模型 0.0566 同时换了初始化后的更新、头、输入组成、损失和拟合机制。epoch 20→32 的四折开发 0.05789→0.04464 支持后期退化，尚不能隔离共享头或全量微调的单独因果。Curated 与 full source-Ridge 同用 rank、源内 ≥60% 观察及训练均值/SD、裁剪、按宽度归一化 Gram、可用源等权，分别选择 `alpha=1.0`、`0.05`，开发均值 0.05966、0.06359，GBM 0.1250、0.0779。全转录组轴 19,210 是对齐前上限。GBM 差异同时包含轴、有效维度、正则和数据集交互。非线性随机 MLP 的试验没有给出 Johnson–Lindenstrauss 意义的保距证明。  
[基线源码](../metacompass/v6_baselines.py) · [探针源码](../metacompass/v6_pretrain_probe.py) · [开发选择](metabolic-v6-results/baselines/selection.json) · [锁定结果](metabolic-v6-results/study_scores.csv)

| 本轮只读诊断 | 方法与结果 | 解释边界 |
|---|---|---|
| GTEx 组织方差 | 52 个组织名。用 14,784 拟合 RNA 行估计组织质心，在 1,920 个来自 107 个独立 donor 的验证 RNA 行上算 pooled out-of-sample $R^2=1-\text{SSE}_{\rm tissue}/\text{SSE}_{\rm train\ mean}$。宽 checkpoint **0.7830**，同 seed 随机初始化 **0.7459**。用 v6 保存的 x/seen，不依据样本重算统计。 | 组织在两者中都解释大量方差。预训练点估计高 3.7 个百分点。该结果没有识别酶残差信号被压缩多少、正常组织以外的效应或 iPOP 表现下降的原因。 |
| v6 局部信号 | seed 3019 便携权重，关闭 dropout，在七个最终拟合源只读推断。对 278 个有端口且支持的目标按源计算局部/全局 SD 比。各源中位数 **0.111–0.218**，中位方差比 **1.22%–4.77%**。配对标签未用于该计算。 | 预测项协方差可为正或负，此比值不是总解释方差。没有测早期训练梯度或外部泛化。Gemini 预期的 <1% 不符合这次限定口径。 |
| 映射与可达性 | 对冻结支持标记 543 项核查。292 有 Human-GEM 化学身份，其中 278 有 v6 输入端口、14 有映射但无端口，另 251 无图化学映射。 | 251 包括源特异峰和匹配未决项目。现有汇总不能把所有原因精确归到异构体、未知峰或数据库缺失。可达性与化学映射分别计分。 |

最低成本的下一步是同输入、同头、同处理的冻结/最后块/全量对照。可用训练源配对 Ridge 与 pooled Ridge 在固定轴、同一正则化网格做 $2\times2$，结合酶残差和覆盖控制。诊断不读取历史 GBM 标签用于选择。不将同队列 held-donor 分数解释为物理可预测上界。

## 3. 参考模型源码与 checkpoint

### 3.1 Bulk RNA 编码器

| 模型与层流 | 版本、目标与实际适配 | 对 v7 的含义 |
|---|---|---|
| **BulkRNABert** [源码/本地实测] | 按固定 Ensembl 列顺序读 19,062 个线性表达值。官方例程 `log10(1+x)`，`BinnedOmicTokenizer.encode` 除固定 5.5471769，做等距 64 bins。稳定位点的 200 维 gene ID 经线性投影后加 256 维值嵌入。4 层 dense MHA，8×32 头，FFN 512，逐位置 MLM logits。当前 Torch 包是 64 实值 bins、66 输出行和无 CLS 例程。作者论文以 bulk MLM 及癌症预后测试为中心。部署用 `embeddings_layers_to_save=(4,)` 读取 `embeddings_4`，默认返回不含该张量。 | 这是同组织单位较合适的迁移起点。固定列轴取自官方样例，`vocab.json` 仅存值 token。按任意基因列表子选会错配位置。传统 dense MHA 的算量与显存瓶颈远大于参数量暗示的开销。文章的临床任务、以及 MOJO 的 IA³ 结果不能证明代谢收益。 [原论文](https://proceedings.mlr.press/v259/gelard25a.html) · [固定 release](https://huggingface.co/InstaDeepAI/BulkRNABert/tree/4ee84d56647299e0b0143a6f1b91d9905209f6df) · [MOJO 的不同训练目标](https://www.biorxiv.org/content/10.1101/2025.06.25.661237v1) |
| **Immuno-COMPASS / COMPASS-PT** [源码/本地实测] | 区分作者仓库后续变体、ICI 下游权重和项目实际用的 `immuno-compass==2.5.3` TCGA-only PT。存档模型参数中 encoder=Performer、1 层、2 头、宽 32、learnable position，15,672 genes+2 个前缀。包中 `Compass.inputencoder` 输出 `[B,15674,32]`，gene set scorer 压成每基因一个分数，然后概念池化。两份已有公开 Gide RNA 样例 CPU 载入，无 missing/unexpected keys。返回 `extract(...,with_gene_level=True)` 依次是 `[2,15672]`、`[2,133]`、`[2,44]`，公有 gene 分数与内部 scorer 完全相同，gene 列等于 checkpoint gene 轴。`project` 的历史接口为 43×32。总 1,019,421 参数，inputencoder 1,016,640、projector 1,514、taskdecoder 1,267。训练用对比型泛癌表示，PFT、LFT、NFT 是作者定义的不同适配模式。 | checkpoint 与内部逐基因 32 维特征的存在均已核实。公共 `extract` 的列值经过投影。此上游需标准化 TPM、完整轴和 33 癌种码，适合固定癌症上下文对照，跨 GTEx/细胞系/未知癌种需单独资格检查。不能拿 ICI 权重当无监督基线。 [论文](https://doi.org/10.1038/s41591-026-04502-7) · [官方库](https://github.com/mims-harvard/COMPASS) · [本地器件和权重合同](../configs/compass.json) |
| **BulkFormer** [源码/发布材料] | 作者提供了论文 Atlas 及持续更新的 Latest 权重。已核对 Latest epoch 20 manifest（619 MB 权重），19,973 基因→768 维，12 层、12 头 Performer，配置 154,551,299 参数。连续表达用正余弦特征，与 gene ID 及全局表达 MLP 广播相加，另走稀疏 CSR 基因先验，重建表达及 missingness 校准。逐基因选择接口为 extract_latest(...,gene_indices=...)，内部先产出全轴 [B,19973,768]，另可返回按观察掩码聚合的样本表示。Atlas 有不同输入轴/提取机制。入口见 `src/bulkformer/inference.py`、`latest.py`、`_backbone.py`、`configs/latest_model.json` 和词表。 | 作为同任务预训练供体重叠及成本审查后的第二上游，配对测 sample、gene、本征特征各自的作用。本研究没有把该发布权重加入比较。 [论文](https://www.sciencedirect.com/science/article/pii/S2405471226001390) · [固定源](https://github.com/KangBoming/BulkFormer/tree/cec8b90587691341f44e9ac6b46ce18c82c60bcd) |

**BulkRNABert 兼容性收据 [本地实测]。** `4ee84d5` 权重 SHA-256 为 `20769ab08873906efaec0509f065530243240b60db0090452b6aa5606863f340`。6,006,130 参数严格加载。Gene ID 3,812,400，gene 投影 51,456，值嵌入 16,896，四层 2,108,416，LM 头 16,962。官方 `data/tcga_sample.csv` 删除 `identifier` 后 19,062 个唯一 Ensembl，按 LF 拼接且无末尾 LF 的轴 SHA-256 为 `a93accc9a436780ee3da5bc2475539748d504caaebbc1b7adf3b2f48157d433c`。与 Human-GEM 2,870 基因直接 Ensembl 匹配 **2,670（93.0%）**。仍需按源测有效可见率，200 项有明确的本地标量/未知回退。旧 `b3c76bb` 的值嵌入为 [64,256]，当前为 [66,256]，需要与各自分箱/特殊 token 合同配套。当前 tokenizer 可定义 CLS ID 66，但模型 66 行合法索引为 0–65，不能擅自开启 CLS。旧快照没有当前 tokenizer 三件套。

**全长逐基因提取 [本地实测]。** 用作者模型与 tokenizer 数学路径直接载入 safetensors，注册类用最小兼容占位，未测试 Transformers Hub 自动加载。将多头块中的显式注意力运算替为同 Q/K/V、无 dropout 的 torch SDPA，2×127 token 掩码子例输出最大绝对差 `4.77e−6`。作者 TCGA 样例单行在本地 CPU 六线程跑完四层，四个输出均为 `[1,19062,256]` 且末层值有限，另有 `[1,19062,66]` logits，单次前向约 2.58 s。此数字只代表本次兼容诊断。全长官方显式 kernel 未作逐值对比，完整缺失掩码、等价性、数据分布和 GPU 性能仍需验证。缓存键应绑定权重、基因顺序、表达单位/对数底、缺失策略、层和代码版本。平台只给 rank/微阵列的队列不能假装是官方 TPM 管道的输入。  
[固定模型类](https://huggingface.co/InstaDeepAI/BulkRNABert/blob/4ee84d56647299e0b0143a6f1b91d9905209f6df/bulkrnabert.py) · [固定 tokenizer](https://huggingface.co/InstaDeepAI/BulkRNABert/blob/4ee84d56647299e0b0143a6f1b91d9905209f6df/tokenizer.py)

### 3.2 单细胞和通路层级模型

- **scBERT [源码]。** 作者 `pretrain.py` 和 `finetune.py` 构造固定基因顺序的 16,906+1 长度，Gene2vec 位置/基因表示和值 token 相加。作者下游默认 depth=6、dim=200、heads=10。 `PerformerLM.forward(return_encodings=True)` 可返回 `[B,L,200]`，默认 `to_out` 恢复表达 bin。全局 FAVOR+ 核近似将注意力核心改为近似 $O(Lmd)$，QKV 和 FFN 仍按每位置做矩阵乘法。下游脚本改变输出头并选择性解冻，固定表达分箱、序列末项、Gene2vec 参数与索引必须和 `panglao_pretrained.pth` 对齐。作者发布权重链接可查，本文没有加载该权重。单细胞的观察零与平台缺失、bulk 的低表达零必须区分。 [论文](https://doi.org/10.1038/s42256-022-00534-z) · [模型类](https://github.com/TencentAILabHealthcare/scBERT/blob/master/performer_pytorch/performer_pytorch.py) · [训练](https://github.com/TencentAILabHealthcare/scBERT/blob/master/pretrain.py) · [权重清单](https://github.com/TencentAILabHealthcare/scBERT)
- **scGPT [源码]。** `TransformerModel._encode` 将 `GeneEncoder(src)` 和连续 MLP、categorical 或按表达缩放的值表示组合，进入可选 fast backend 的 Transformer，得到与输入 ID 一一对应的 `[B,L,d]`。MLM 的表达解码器和 MVC 分支各有角色，cell token/池化由配置决定。已核对 human release `args.json` 为 512 维、12 层、8 头、FFN 512、51 bins、训练 max_len 1200，值编码实际 continuous，`USE_CLS=false`、`MVC=true`。故框架能力、当前权重和下游示例不可混用。可用同版本 `vocab.json` 和 token/padding mask 解出可见基因向量。受截断和零值策略影响，不能把 pad 或缺席酶当模型已估计。权重未在本轮载入。 [论文](https://doi.org/10.1038/s41592-024-02201-0) · [模型类](https://github.com/bowang-lab/scGPT/blob/main/scgpt/model/model.py) · [发布权重和参数](https://huggingface.co/wanglab/scGPT-human/tree/main)
- **scFoundation/xTrimoGene [源码]。** `get_embedding.py` 严格匹配 `OS_scRNA_gene_index.19264.tsv`。read-depth token 随输入和输出策略构造。Cell 路用 `gatherData` 将正值基因和深度位点送入 encoder 后池化，gene/gene_batch 走 `getEncoerDecoderData`、重新插入位置和 decoder，基因目标与可见 encoder token 有不同语义。`MaeAutobin` 将连续值变为可学习的软码本组合并加位置，稀疏非对称 encoder/decoder 做深度条件重建。宏观量级约 100M。有效长度 $L_+$ 决定 sparse encoder 的 dense attention 成本，bulk 稠密输入削弱此优势。看自定义代码时同时核对 `load.py` 的 checkpoint key、encoder/decoder 和 read-depth 配置。原始权重没有在本轮载入。 [论文](https://doi.org/10.1038/s41592-024-02305-7) · [源码与权重](https://github.com/biomap-research/scFoundation) · [逐基因入口](https://github.com/biomap-research/scFoundation/blob/main/model/get_embedding.py)
- **Geneformer [源码]。** `TranscriptomeTokenizer` 使用每基因跨语料中位数对样本表达缩放，再按样本排名。V1 配套最大 2,048、约 10M 参数，V2 最大 4,096，有 104M 和 316M 权重。BERT 预测被 mask 的基因 ID。基因排位、可见集合与离散 token 定义构成信号，没有额外的连续绝对表达通道。 `EmbExtractor`/ `get_embs` 可读取 BERT 层向量或聚合，若要每样本逐基因表示，需要保留启用 mask 的 hidden state 与 token-to-Ensembl 定位，避免默认按基因跨样本汇总。当基因未出现时该病例没有对应 token。适合测试排序鲁棒性，v7 不应假定全部关键 Human-GEM 基因可从此恢复。V2 不是 V1 的扩轴替换。 [论文](https://doi.org/10.1038/s41586-023-06139-9) · [作者 release](https://huggingface.co/ctheodoris/Geneformer) · [嵌入实现](https://huggingface.co/ctheodoris/Geneformer/blob/main/geneformer/emb_extractor.py)
- **Pathformer 和 PathTIGR [源码/历史实测]。** Pin Pathformer `e94b319`。 `CustomizedLinear` 按 [G,P] 硬 mask 将 `[B,11560,D]` 映到 `[B,1497,D]`，各模态共享权重。实现存约 17.3M 权重槽，86,485 真边。三块、8 头，沿通路做带 BinoX bias 的注意力并沿模态做 row attention，outer mean 更新通路对状态。通路轴 dense 部分约二次成本。监督分类，无固定预训练表示合同。PathTIGR 源的 `Code/pathway_activity.ipynb` 按通路用 3 个二进制事件通道、两层 GCN 加 MHA 解码 adjacency，任务分类用通路嵌入。二者适合结构化聚合及真/乱通路先验对照。局部基因状态、ATP/redox 和交换物理不是这些模型的输出语义。 [Pathformer 论文](https://doi.org/10.1093/bioinformatics/btae316) · [Pathformer 固定源](https://github.com/lulab/Pathformer/tree/e94b3199c3c0e9bb5d6017e544ff59e54c568bb0) · [PathTIGR 源](https://github.com/hanjunwei-lab/PathTIGR) · [历史复现](reference_architecture_review.md)
- **T2Pdecoder [源码/历史实测]。** Gemini 标为未知的架构在 PR #12 有作者源码和权重回放。`src/model.py::EmbeddingModel` 为 RNA 与蛋白 MLP 及 12 维对齐，GBM VAE 蛋白恢复走 5,738→470→462→244→12 后镜像还原。已记录 RNA 约 18.15M、蛋白 5.67M、VAE 6.07M，CPU/MPS 对 161 个作者配对 GBM 样例绝对差上限 $8.35×10^{-6}$。样例用于权重可运行性，未知训练暴露使它不适合作为新外部结果。为 CPTAC 目标提供蛋白跨模态和 cis 基线。 [论文](https://www.nature.com/articles/s41467-026-74209-3) · [固定源码](https://github.com/Lucienxy/T2Pdecoder/tree/f56595d44fc0b9b8534bb050d4d187c9547a97e6) · [历史回放](reference_architecture_review.md)

### 3.3 代谢模型及任务接口

| 方法 | 核实的算子和输出语义 | 适合比较的条件 |
|---|---|---|
| **Wagner Compass** | `compass/compass/penalties.py::eval_reaction_expression_single` 从基因表达与 GPR 产生条件 penalty。`algorithm.py::compass_reactions` 约束目标反应至其可行上限的一定比例，再最小化全网加权 penalty。一类逐反应 LP 可并行，另有 exchange 处理。输出是使用本模型/培养基时的反应潜力代价。没有神经 checkpoint。 | 反应潜力和机制教师。比较前固定方向、培养基和证据轴。双向 LP 得分不可直接当净通量。 [论文](https://doi.org/10.1016/j.cell.2021.05.045) · [固定源码](https://github.com/YosefLab/Compass/tree/7fb705641b5e4db74c6a386732fa59b9c0258a64) |
| **METAFlux** | `R/calculate_score.R::calculate_reaction_score` 包含 isozyme、complex 和多复合物规则。 `R/optimization.R::compute_flux` 用 MRAS 设方向相关上下界、按培养基开放摄入，构造 $[S;I]$ 并用 OSQP 解带二次最小范数与 biomass 项的逐样本 QP。单细胞配套 bootstrap 平均和 `R/scflux_calculation.R`。没有学习神经参数。 | 给定介质、目标及表达推导边界的可行解。用于基线或蒸馏，保留解算器状态和适用场景。 [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10423258/) · [固定源码](https://github.com/KChen-lab/METAFlux/tree/c904a9ce46e4f9aba431237c33be240cf09bc903) |
| **scFEA** | `src/ClassFlux.py::FLUX` 对每个模块固定输入维度跑 **Linear→Tanhshrink→Linear→Tanhshrink**，不是每个反应多头 GNN。拼接模块值经系数矩阵产生失衡。 `src/scFEA.py::myLoss` 对每样本组件失衡平方、负值与总和对 RNA 规模罚。作者默认实现中的 SciPy Pearson 转标量项无法给 PyTorch 提供可微梯度，需要按具体运行确认。人类模块/代谢因子规模随资源版本和选择而变，约为数百个，代表约简后的模块流。 | 开发集重拟合的因子图基线，用可见数据定义模块并披露 transduction。守恒与表达尺度罚可以导出候选状态，不能靠该目标识别实测通量。 [论文](https://doi.org/10.1101/gr.271205.120) · [模块网络和训练代码](https://github.com/changwn/scFEA/tree/master/src) |
| **MetroSCREEN** | `MetaModule` 从引用的反应模块基因集构造样本级活性，实际 cal_MetaModule 对 [genes,samples] 用 Gaussian GSVA，在大样本时分组运行，并合并重复模块。论文另用底物/产物丰度和反应网络解释模块。 `MetaRegulon` 推断配体、TF 和靶点等上游调控候选，结合相关/条件独立性筛查。查看 `R/cal_MetaModule_score.r`、`R/cal_MetaRegulon_score.r` 和 `R/kpc.r`。输出模块/调控活性，图上方向是模型推断。 | 加入局部生化拓扑基线和基因表达以外调控候选。实测扰动与条件假设决定可解释范围。 [论文](https://doi.org/10.1186/s13073-025-01572-z) · [固定源码](https://github.com/wanglabtongji/MetroSCREEN/tree/f75f0fac97a08cf25360158e3a182f049d91622c) |
| **UnitedMet** | `UnitedMet/impute_met/pyro_model.py::PlackettLuce_2D/run_pyro_svi` 用 $W_{N×K}H_{K×F}$ 表示 RNA/代谢共享协变。按批对 feature 排名建截断/删失的 Plackett–Luce likelihood 并用 SVI。后验重采样输出排名和不确定性。发布 rank 30 的 RC18 4,000 步脚本、代谢与同位素有各自入口。目标 RNA 参与学习其 $W$。 | 直推 lane。目标标签必须按对照协议掩盖。归纳 lane 需冻结共享载荷且禁止用整目标队列拟合。先验与 assay 范围变化都影响后验解释。 [论文](https://doi.org/10.1038/s43018-025-00943-0) · [固定源码](https://github.com/reznik-lab/UnitedMet/tree/a9a5a5c3d8980eab90843d47d3e7d32948e319fc) · [原始复现](metabolic_v3_benchmark.md) |

## 4. Human-GEM 的计算图和物理图

### 4.1 已有网络的实际大小

**[本地实测]** 读取 Human-GEM v2.1.1 解析产物 `network_registry.json`、`network_axes.json`、`stoichiometry.npz`，核对行列身份。矩阵 $S$ 为 8,374×12,748，54,325 个非零系数，密度 0.0509%。4,102 个 parent 化学身份、9 个区室、2,870 个基因，7,746 个反应有 GPR、5,002 个无 GPR。上下界支持 7,072 个正向、5,668 个可逆和 8 个上下界为 0 的反应。8 个边界固定反应与在某培养基下 FVA 阻断的反应是不同集合。物种关联数中位数 2，90 分位 7，99 分位约 74。胞质 H+ 2,663 条、H₂O 1,977 条、ATP 857 条、ADP 688 条。保留反应和物种身份的二部图有 60 个连通分量，最大分量 20,943 节点。

**[本地实测]** 按 release 完全匹配名称选取 ATP、ADP、NADH、NADPH、H₂O、H+ 和 CoA，覆盖 54 个区室物种及 13,124 项，占约 24.16% 的矩阵非零项。本轮仅用矩阵副本测试去掉其神经边的结构后果。剩 41,201 项、197 个分量、最大分量 20,678，并使 42 个反应失去所有端口。该对照也保留了被屏蔽物种为孤立节点，分量数包含这些节点。它支持测试角色/权重通道，直接屏蔽全部这些物种有可观察的信息损失。名单不应自动扩展到 NAD+、NADP+、Pi、Na+ 或特定区室的所有同物种。  
[Human-GEM v2.1.1](https://github.com/SysBioChalmers/Human-GEM/releases/tag/v2.1.1) · [Human1 atlas](https://doi.org/10.1126/scisignal.aaz1482) · [构建与校验口径](metabolic_v3_benchmark.md)

### 4.2 四种表达的取舍

| 表达 | 保留内容 | 主要损失和用途 |
|---|---|---|
| A. 原始反应–区室物种二部图 | 原始反应、支路、转运、方向、GPR 和候选分析物定位，反应和物种各一状态 | 原始 hub 可能主导表示。线性 SpMM、窄边消息和去度偏置足够低成本，避免用无类型的反应 clique。 |
| B. 正式约简 | 保护集合、特定外界条件下的可行域或目标集合可验证 | 删除的中间物种无法凭体系恢复其丰度，串联酶变化也可丢失。LOF、替代通路和换培养基需要重验。适合狭窄机制求解与部署。 |
| C. 保留 ID 的软层级 | 用稀疏 subsystem 或分层模块 token 读写全图。保留原反应、区室和候选物种，增强远程调节 | 训练可推到只读全局模块的捷径。模块 membership 和保留反应 ID 的原始细路径需共同测试。 |
| D. 双图 | $S_{\rm phys}$ 保留全部物理记录，$E_{\rm nn}$ 使用签名、方向、度数标准化、可调 currency 通道及可选层级 | 需为每条神经边保留物理 ID 和转换 provenance，训练显存和物理可行性各有验收。优先用 C 与 D 的组合。 |

**神经域。** 按 substrate/product、forward/reverse 及 transport/exchange 类型区分端口。对可逆反应允许两种消息，仍保留一个规范反应 ID。可用 $w_{sr}=\log(1+|S_{sr}|)/\sqrt{d_s d_r}$，另以有界系数衰减 hub，再将 ATP/ADP、NAD(H)/NADP(H)、CoA 与转运对作为显式角色协变量。H+ 在膜动力学和质子交换中另设 transport 类型。对局部支持和二跳可达性进行报告，包括 exchange、redox、energetics 和长链脂质子集。比较无衰减、训练内固定衰减和角色分流。高连接度本身不能判定为无用化学。

**物理域。** 原始有符号 $S$、净通量 $v$、上下界、外界物质、热力学注释独立存档。浓度观测通常来自跨区室混合。转运不会因为 parent 化学 ID 相同而短接。凡 GPR、内部质量行、可逆方向、交换定义、biomass 和人工 demand 有修改都另存 diff 及环境。保留 redox 和 ATP 行有助于检查错误边界及生成循环。元素/价态平衡还需逐条处理缺公式、质子化、聚合物池、伪反应。保留全矩阵不自动消除热力学不可行循环。  
[MEMOTE](https://doi.org/10.1038/s41587-020-0446-y) · [eQuilibrator 3.0](https://pmc.ncbi.nlm.nih.gov/articles/PMC8728285/)

### 4.3 允许约简的判据

**[推导]** 固定环境 $e$，令 $\mathcal F_e=\{v:S v=0, \ell_e\le v\le u_e, C_e v\in I_e\}$，最后一项可表达受测交换或指定任务。FVA 只能在这套约束下证明某反应 blocked 或变异范围，不能单凭区间或相关性证明两反应完全耦合。谨慎量化容差。对经过 LP 证明所有可行点都满足 $v_i=\alpha_{ij}v_j$ 的完整耦合组，使用显式提升矩阵 $T$，令 $v=Tz$，固定 $\alpha$ 并保存负系数的方向。需保留 $STz=0$、$\ell_e\le Tz\le u_e$ 与 $C_eTz\in I_e$。在该条件下 $T$ 覆盖原可行域，是精确坐标换元。对新增营养、恢复某些边界及拟做的 KO，必须重新检查在所有保护环境的交集是否仍满足恒定比。单向/部分耦合不足以这样替换。对于有聚支或环分支的反应，保留能独立改变的自由度。  
[Flux coupling analysis](https://genome.cshlp.org/content/14/2/301) · [fastFVA](https://doi.org/10.1186/1471-2105-11-489)

对 **redGEM/redHUMAN**，以保护通路及旋回/转运作为种子，再用图搜索选连接。**lumpGEM** 以 MILP 为指定合成或交换任务选平衡子网络。记录每个 lump 的原反应系数向量 $t_j$ 和净化学计量 $S t_j$，连同备选路径、消去的中间物种、方向、原反应 GPR 和环境。投影 $PST$ 到保留物种前，必须验证所有被删内部行在可行 lifted 解上都平衡。**NetworkReducer** 可以删除保持任务和灵活性约束的反应，但所保护性质和优化条件决定适用边界。验证产物、守恒行、能量生成循环、GPR 真假/缺失、原样例 KO 与 FVA 端点、净交换、所有受测分析物的回映射。按介质和任务给损失表。没有达成这些条件时限制为神经层级或独立子问题加速。模块数由保护范围及测量决定。1,800/1,500 不具有优先性。  
[redGEM](https://doi.org/10.1371/journal.pcbi.1005444) · [lumpGEM](https://doi.org/10.1371/journal.pcbi.1005513) · [redHUMAN](https://doi.org/10.1038/s41467-020-16549-2) · [NetworkReducer](https://doi.org/10.1186/s12918-015-0191-x)

## 5. 两个候选共用的代谢核心

### 5.1 输入、逻辑与有向传播

用固定 release 的 ID 表定义基因、原始反应、物种和化学 parent。原始 TPM、native assay 和 fit-only 处理版独立提供。用独立标志区分 observed zero、未测、实验删除、解析不确定。GPR 从原 SBML-FBC 解析为 DAG，保留逻辑门的相同子式。不要将 OR/AND 合并，也不需要展开为指数大的 DNF。对 gene ID、complex/group 注释和 reaction ID 分开保存。GPR group 表示催化逻辑组件。没有蛋白证据时，不能从 group 确定具体亚单位比和活性。

1. **显式逻辑与标量证据。** 精确布尔元计算已知 KO。未知叶用区间 $[0,1]$。可靠阈值或归一化蛋白只能产生有标度的可用性代理 $a_g\in[0,1]$。可用拟合集分位/单调校准构建 proxy，保留独立证据质量 $q_g$。AND 的区间下面和上面分别取子项最小值，OR 分别取最大值。Boolean 端点完全吻合。显式 KO 的叶是 $[0,0]$。无 GPR、异构转录本与未测基因使用未知或人工反应类型特征。连续学习先用 min/max 次梯度，必要时在标量证据尺度用可微近似并保留精确 Boolean 旁路。OR 蛋白丰度可相加只适用于各同工酶的单位和容量可比。禁止对任意隐空间维度声称 softmin 是限速。乘积 t-norm 或 noisy OR 只有在概率和依赖假设成立时才作候选。  
   **[推导]** 若 $r=(g_1\land g_2)\lor g_3$，且 $a=(0.8,[0,1],0.3)$，则 $a_r\in[0.3,0.8]$。KO $g_2$ 后为 0.3。只有 $g_2$ 缺测时不能把该值置 0 或宣告整个反应 KO。
2. **上下文向量。** 基因 $H_G$ 和 $[a_g,q_g]$ 独立。对布尔门用按子支类型共享、带 coverage 的本地 pooling，门向量保留子树类别和支持，重复基因/复合体保持可追踪。节点可按拓扑深度分批路由，门数取 release 实际值。对根向量与两端可用性做小投影，构成 $H_R^0=E_R+W_t t_r+a^{\rm eff}_r W_g c_r$。这里 $a^{\rm eff}$ 可取固定可信或区间中性代理、$t_r$ 包含可用性区间、覆盖和缺失类型。反应位点 $E_R$ 自带的是 identity。将其与局部上下文分开存储以能做同样本置换。物种 $H_M^0=E_M+E_{\rm compartment}+W_f f_m$，$f_m$ 包含已知化学类别及质量标志。
3. **受类型限制的稀疏传播。** 对 $x\in\{R,M\}$ 从上一层计算 $U_x=W_{x\downarrow}\operatorname{LN}(H_x)\in\mathbb R^{B×N_x×32}$。对四个有符号方向角色 $t$ 分别做稀疏 $A_t U_{\rm opposite}$，按行归一化。用上采样更新 $H_x'=H_x+W_{x\uparrow}\,\mathrm{GELU}(U_x+\sum_t V_{xt} A_t U_{\rm opposite})$。四块并行从上一块 R/M 更新，给 R→M→R 的反馈。forward/reverse 指向保留方向和路由签名。模型的累加 float32、节点表示 bf16 可分别 profile。
4. **模块与概念。** 稀疏反应→字典化 subsystem，按已审计模块集合聚合 $[B,K,96]$。有需要时在概念间小注意力，概念例为碳氧化、redox 缓冲、脂质合成/转运。模块派生于 release 分组及保护代谢任务，概念需固定 provenance。第一轮最多保留约 128 个计算 token，超出通过分组、只读汇总或小批计算解决，原始反应轴完整。概念供跨任务全局探针和可解释诊断，不作为单一代谢物的可替代捷径。
5. **控制全局信息。** 映射目标头只能从物种动态变化 $\Delta H_M=H_M(x)-H_M(\text{局部动态输入归零})$ 的等价控制路径或显式分支读局部信号。后者在每层把静态和动态状态分开，动态消息函数满足零动态输入时输出为零。动态支路用无偏置投影与无平移归一化，静态反应与物种 ID 用于样本独立的路由系数和反应子类型，避免每样本另一次 reference 前向。上下文只能乘性缩放，$\gamma=1+c\tanh(W h_{ctx})$，$c\le .25$ 初始建议。没有全局加性 $\beta$。恒定 ID × 样本 gate 仍能编码全局效应，故仅对动态响应调制，分别检查把局部值打乱、把上下文打乱、固定 $\gamma=1$ 及覆盖率扰动。局部模型单独训练并通过后，再校准与 Ridge 的 blend。固定 gate 或结构对照应匹配训练容量和特征，不以强制路由作为有效性证据。

### 5.2 观测头和未映射目标

| 报告的对象 | 读出 | 数据和含义 |
|---|---|---|
| 相对丰度 $y_{b,a,s}$ | 只在已确认候选物种集合内池化动态 $[B,M,96]$。权重从 assay 元数据和支撑估计，并约束向均匀/已知区室先验收缩。全局 gate 可选。跨源参数用 $w_{a,s}=w_a+U_z u_{a,s}$，未见源将 $u_{a,s}=0$，用于独立归纳预测。 | 跨区室组织 LC–MS 信号。训练秩/PIT 必须由训练源分-fold 估计，未知平台报相对分数和 OOD 置信度，绝对浓度需标准曲线、单位和新源校准。多物种的可辨识性另评估。 |
| 未映射/歧义分析物 | 维护稳定 source+assay 键、候选身份集合与分级可信度。无映射用独立低秩 query head 读 $H_{ctx}$ 或其他非结构统计回退。身份歧义可在确切/候选集合两种协议敏感性分析。盲评主要图分数只纳入预定义可达精确集，全支持集另报。 | unknown peak、同分异构体、脂质 sum species、异构 ID、化学库漏项及不同采样部位。可用 ChEBI、HMDB、KEGG、InChIKey 与 LIPID MAPS 的可溯源映射，别名冲突保留。无覆盖不构造假边。 |
| 酶蛋白 | 同一基因的 $H_G$、相应 GPR 路由、cis/蛋白共享头，按 peptide 支持及 cohort 标度。 | CPTAC 相对蛋白测量。同工酶未分、缺失或 mRNA 与蛋白脱耦很常见，需 cis Ridge 比较。没有活性/翻译后标签时语义保持蛋白丰度。 |
| 基因依赖 | 对目标基因读取 $H_G$ 与其 GPR 路由反应的 WT/KO 表示差异及 coverage，使用共享小头，KO 先切标量与对应动态叶，再从已缓存的 WT gene context 向下传播。 | Chronos score 是培养/时间条件下适应度依赖。用每基因平均、同输入 Ridge/多任务回归、mixture/lineage 与 DeepMeta 比较。除测 genetic interaction 外不宣称合成致死。 |
| 交换和条件可行流 | 交换头仅使用受注释 boundary 反应和基准符号。对同一胞外物种多个必要交换，用预注册线性组合 $P_{\mathrm{ex}}v$。在合适数据下选择可微 QP 或直接预测预定义观测，不共用丰度参数。 | 只在单位、净摄取符号、培养基和采样时间核实后验证。内部状态 $u_R$ 先称潜力或状态，公开输出带条件、区间和未建模边界。 |

**任务梯度。** 配对丰度梯度沿 分析物→候选物种→符号反应图→GPR 局部节点→基因投影传播。反应依赖/交换提供直接传播路径，蛋白任务约束基因与酶的局部特征。上下文主要来自全转录组 token，组织/assay 标签仅用于已知域校准，做 missing-metadata、域可预测性和纯度对照。把随机化图、GPR 置换、打乱同源真配对作为三个不同干预。图预训练的 RNA MLM 不得再通过全局 head 单独学到全部任务。先验证 loss 到图和基因适配器的路径，并测有量纲归一的梯度、输出动态、节点崩溃和干预前后的预测组成。

## 6. 候选架构与计算预算

两套采用第 5 节同一种图核心、处理后的数据合同、监督和评分。候选的区别在于基因上下文来自哪里、能否按监督更新以及算力投向。给定固定样本数，先做信息流与可迁移性对照，再按验证误差、条件功能指标和资源扩展曲线决定尺度。

### 6.1 候选 A · 冻结 bulk 编码器与双图适配

**[待验] 主要假设。** 固定成熟 bulk 编码器后，同一份基因上下文按酶逻辑和原始反应进行路由，会为相对丰度或实测功能任务带来常规线性读出之外的稳定增量。冻结能限制异质小样本更新，并允许缓存相同基因数据给多种下游对照。用严格匹配的图/基因对照，区分上游 checkpoint 的作用与图先验的作用。

```text
线性 TPM [B,19062] + Ensembl 轴 + 观察掩码
  → 表达 bins [B,19062] → BulkRNABert ×4 [B,19062,256]（冻结）
  ├→ 已对齐 Human-GEM 2670 个上下文位点 → 投影到 [B,2670,96]
  │   + 原始表达/缺测/未知回退 → [B,2870,96] 和 [B,2870,2] 标量区间
  │   → GPR 子树向量和标量可用性
  │   → [B,12748,96] reaction ↔ [B,8374,96] species（4 块签名 SpMM）
  │   ├→ abundance / protein / dependency / exchange（各任务头）
  │   └→ [B,K,96] modules → [B,C,96] 可独立冻结探测的概念
  └→ 全轴读出 [B,8,96] → 可选有限乘性调制、独立未映射头
原始 S、介质和方向 ─→ 有足够观测的 exchange 教师/可选稀疏约束头
```

| 层 | 形状与计算 |
|---|---|
| 分箱与四层 encoder | `[B,19062] → [B,19062,256]`。提取最后一层预先冻结，供参考对照的 layer 1–3 可单独缓存或用开发集预注册小型层混合。保留有效基因位点。严格官方路径要求完整可解释单位，带 key mask 的扩展单独验证。 |
| 适配和全局池 | 本地投影 $H_G = \operatorname{LN}(W_{256\to96}\hat H+f_{\rm local}(x,q,\mathrm{id}))$，缺上下文时掩掉第一项。全轴用 8 个固定初始 query 聚合或预先由训练轴冻结的原型得到 `[B,8,256]`，再映射 96。第一轮图证明用 gate=1。 |
| GEM core | $H_G$、标量区间 → `[B,J,96]` GPR 子树，$J$ 由 DAG 查表得到。图及概念按第 5 节。 |
| 输出与梯度 | 任务头以源 mask 取 loss，在共用节点处自下而上。冻结阶段梯度到投影、图与头，止于缓存。若上游受限后考虑 4 层 key/value/FFN scaling IA³，第一近似 $4(2×256+512)=4,096$ 新参数。重新计算端到端，GPU 仍要保留反向所需激活。把 PEFT 与相同样本预算下冻结、最后一层、随机同构比较。 |

**阶段。** 静态 GEM 元数据先搭图，锁定上游并做 2,670 Ensembl 映射和有效覆盖。图以配对真实标签预热。先做丰度和另一个验证充分的任务，按数据可用性做单任务与共享 backbone。用从未参与该标签训练的冻结探针评估新域/新端点。绝对预训练暴露必须核对。TCGA 与 GTEx 被上游用过的病例不能归为严格未见输入，旧样例仅用作兼容诊断。未知平台保留原值支路，仅在输入单位和覆盖通过审计的来源启用冻结模型。IA³ 放在获得可靠图贡献和平台数据之后。

**主要失败情形。** 定轴分箱对表达单位、批次、低值酶和缺失敏感。缓存加速拟合也会把域偏差固定下来。蛋白与代谢头可能共享的只有组织来源。归纳测试某一部分组织偏移更大。确认性证据要求存在真实图与匹配无图差异，且冻结特征在未用输出训练的功能任务上有增量。支持该主张所需的先验不来自模型大小。

### 6.2 候选 B · 从零训练的基因与潜在 token 双向编码

**[待验] 主要假设。** 在固定 mask/单位条件下，全轴低秩全局上下文加逐基因残差可以保留局部酶信号，并允许通过有标签任务更新。若固定上游的分箱、授权、覆盖或训练暴露限制候选 A，B 允许明确定义去重 RNA 和代谢优先的训练过程。全局位点数有限，预留真实基因的 skip 与 GPR 的局部 route，避免重演先将全部轴压成 44 个通路的早期结构。

```text
受审计 RNA [B,G≈16000] + 观察掩码/单位标志
  → gene ID + 连续值嵌入 + missing/zero 状态 → X [B,G,96]
  → 两轮 { 64 个 queries 读 X → latent self-attn+FFN
             X 读取 latent → gene residual+FFN } → H_G [B,G,96]
  ├→ 逐位点收集 Human-GEM 前置叶状态 [B,2870,96] + 证据区间
  │   → 复合物和方向图 [B,12748,96] ↔ [B,8374,96]
  │   → 任务头和模块/概念
  └→ 64 latent 选/聚合为 [B,8,96] 供受限上下文和未映射目标
原始 S 与环境 ─→ 机制教师或可行性诊断，与候选 A 同口径
```

实现考虑固定 G 轴，保留所有能唯一对齐并受测的 Human-GEM gene。16,000 是预算示例，从拟合源计数决定覆盖和排序。初始值特征可用 shared spline/软分箱 $f(x)$ 加直接连续 residual，而不是把数值离散桶当成生物门槛。缺测不参加注意力的 K/V，观测零携带自己的状态。每轮 $Z'=Z+\mathrm{MHA}(Z,X,X;\mathrm{mask})$，再做 $Z''=Z'+\mathrm{SelfAttn}(\mathrm{LN}(Z'))$ 及 latent FFN。$X'=X+\mathrm{MHA}(X,Z'',Z'')$ 再加逐位点 FFN。每个 MHA 采用 4 个 24 维头、scaled dot product，FFN 中间宽 192。使用 pre-norm，各块位置共享权重而保留 gene ID embedding。每轮使用参数独立的两组 cross-attn 及一组 latent self-attn。局部数据需独立从 X 输入 GPR，用局部/上下文置换及 gate 消融检查关注点。不在初版引入全基因两两注意力。若少数相邻酶上下文贡献被遗漏，再测试稀疏 GPR 邻居或小基因邻域 attention，同一 batch 的上下文由该样本自身决定。

**阶段与梯度。** 可用结构化 mask（GPR、资源子系统和匹配随机 mask）训练值适配器，验证暴露审计过的组织内/跨研究基因恢复指标。将无 labels 的 RNA 预训练视为受控 warm start，强制与无预热、冻结 Probe A 及无全局上下文的局部 gene MLP 共用后续头/图。配对和功能训练让梯度通过 GPR 及图回到 $X,Z$。前期可只解冻最后一轮或在 96 维局部分支用 PEFT，依据开发集确定。零预训练版本与先用 A 提供的更窄教师蒸馏属于不同因子。若标签不足，保持同样结构但限制训练到图/头。本地 23,018 条 v6 RNA 拟合记录 只有 3,793 维成品，扩大到示例的 16,000 需从原 GTEx/TCGA/CPTAC 源按原 donor 排除在 fit 中重新构建覆盖和归一化。小来源许可证和全原矩阵版本先核查。

**主要失败情形。** 64 latent 可能仍在学习组织身份，RNA pretraining 让小样本跨组织评分提高却使组织内功能退化。全局低秩信息不必精确反映 allostery。可测证据来自残差训练目标、酶/低表达分层、上下文移除及跨功能探针。从零训练需要更多独立 RNA 与至少一项功能标签验证。若 B 无匹配增益，不继续加 latent、加宽或更换成 Performer。  
[Perceiver](https://proceedings.mlr.press/v139/jaegle21a.html) · [Perceiver IO](https://arxiv.org/abs/2107.14795) · [FAVOR+](https://research.google/pubs/rethinking-attention-with-performers/) · [IA³](https://arxiv.org/abs/2205.05638)

### 6.3 两个候选的参数、FLOPs 和显存

**[估算]** 以单样本、乘加计 2 FLOPs、bf16 激活、float32 稀疏累加或敏感物理部分、$d=96,k=32,K\le128$、2,870 GPR leaves、四个 R/M block、543 个支持目标的头量级为例。图的 node identity 表可训练且计入参数，不在第一轮增加反应 × sample 专属矩阵。下列主项不计小型偏置、LayerNorm 参数、PyTorch runtime/scheduler、长曝光缓存和求解器。全模型误差约 0.1–0.3M，头和实际 GPR DAG 的实现需再次核算。

| 参数分量 | A | B |
|---|---:|---:|
| 上游 gene/value/attention | 6.006M 已核实，冻结 | 16,000×96 gene ID=1.536M。两轮各 $20d^2\approx184{,}320$。加上共享值编码和 latent 位点，约 1.93M 合计 |
| 每个基因局部适配/轴和 GPR 门 | 0.04–0.10M，包括 256×96 投影 0.0246M | 0.03–0.09M，连续值可用性与上下文投影，部分 value 与上行共享 |
| 全图 R/M identity | 两个轴共 21,122×96=2.028M | 同左 |
| 四图块与模块/概念 | $4\times2(2dk+4k^2)=81{,}920$ 主权重，另预留 0.015–0.08M 给部位、模块小投影、可选注意力 | 同左 |
| 任务及收缩头 | 约 0.10–0.30M，随有标签任务、分源维数和受支持目标 | 同左 |
| 合计 | 约 8.3–8.6M，初始可训练 2.3–2.6M | 约 4.2–4.6M，可冻结部分 |

- **图的算量 [推导/估算]。** 每块约 $2(R+M)(2dk+4k^2)+8\lvert E\rvert k$，为 0.45 GFLOPs/样本，四块约 1.79 GFLOPs。稀疏主项按每项可双方向/双流向，实际会更少。含 GPR、模块和任务小头约 **2.0–2.5 GFLOPs/前向**，训练按正反向合计约 **6–8 GFLOPs/样本**。KO 全图重跑按被询问目标数线性增大，先用带 WT 对照的少量按需目标、有限半径或共享 prefix，随后必须复核全图一致性。计算静态/动态差的两个完整图前向会额外增加约 1.8 G，预算选择单前向显式动态通道。将 $E_{\rm nn}$ 用常量系数或受限全局少数 gate 缓存为 CSR/二部 incidence，避免 $[B,\lvert E\rvert,d]$ 全维 edge tensor。SpMM 的内存带宽与累积 atomics 可能比 FLOPs 更限制吞吐。
- **A 上游的算量 [推导/估算]。** 原权重长度 $N=19062,D=256,h=8$，每层 $4N^2D+16ND^2\approx392$ GFLOPs，四层约 **1.57 TFLOPs/样本**。仅显式 $[1,8,N,N]$ 的 bf16 logits 就约 **5.41 GiB/层**（fp32 翻倍），softmax 和临时副本更大。全长 SDPA/Flash 不形成这张矩阵，仍然是二次算量。4 层原计算不能沿随意基因分片保持等价。单层 $[1,N,256]$ 为 9.31 MiB，Q/K/V 三份 27.9 MiB，FFN 中间 18.6 MiB。图拟合只读 2,670 个 GEM 位点约 **1.30 MiB/样本**，1,318 样本约 1.68 GiB，或全轴 12.0 GiB。实际 23k 大轴查验后按源缓存，训练时无需重复 RNA 大 attention。
- **B 上游的算量 [推导/估算]。** 每轮当 $G=16000,L=64,d=96$，含双向投影、latent attention、两路 FFN，主项 $(16G+24L)d^2+8GLd+4L^2d$。两轮约 **6.32 GFLOPs**，含图前向约 **8.3–8.8 G**，正反向约 **25–27 G/样本**。一个样本的 $[G,d]$ 为 2.93 MiB，每个未融合 cross-attn 的 $[4,G,L]$ 为 7.81 MiB。层数或位点导致线性代价增加，尺寸改动前需核实覆盖和开发残差。 
- **激活 [估算]。** 图一份节点状态 3.87 MiB/样本、一份宽 32 的单集合边暂存 3.32 MiB。四个图块最低常驻节点约 15.5 MiB/样本。按保存各类型输出、激活、routing 及 loss，计划 **40–100 MiB/样本**，batch 8/32 为 **0.31–0.78 / 1.25–3.13 GiB**。B 加上两轮 cross-attn 保存 QKV/FFN、skip/中间状态，暂按 **70–180 MiB/样本**，batch 8/32 为 **0.55–1.41 / 2.19–5.63 GiB**。范围用于区分实现，不是测得峰值。混合精度 AdamW 若按 16–18 bytes/参数计状态+梯度+权重，再加约 70–85 MiB（B）。A 解冻上游的 HBM 需要从实际使用的 SDPA/Flash backward profile，禁止将缓存方案的数字套用到端到端。
- **时间估算。** 1,318 个样本的 BulkRNABert 缓存约 2.07 PFLOPs。若测得有效 10–50 TFLOP/s，纯算术约 41–207 秒，I/O、预处理、不可并行片段与缓存写入另计。在本次 CPU 单例 2.58 秒的条件下，同样路径逐例冷静态估计约 57 分钟，必须以批次验证计时替换。B 若 23,018×20 epochs，每样本 26 GFLOPs，算术约 12 PFLOPs。这只是尺度比较，实训用每秒 profile、有效数据窗口、KO 开销和验证时间重新报计划。不存在已验证的 L40S/A100 吞吐或 24 小时保证。  
[FlashAttention](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) · [v6 既有 MPS 口径](metabolic_v6_compute.md)

## 7. 训练信号与可辨识性

### 7.1 以实测信号驱动表征，分阶段增加约束

| 目标 | 建议与证据 | 肯定结果仍不能说明什么 |
|---|---|---|
| 生物结构 mask RNA、图 KGE | A 维持 frozen checkpoint。B 可 mask 整个 GPR 或局部基因集合，并和大小/表达量/中心性匹配的随机 mask 比。KGE 可用 reaction-role、compartment、复合物真值或禁漏的边/实体遮罩帮助建图。可提供一项预热，里程碑仍用冻结功能探针。 | 结构重建可记住身份、词表和拓扑。RNA 恢复量化可预测表达，关联变好不等于代谢功能迁移。 |
| 配对临床等 assay | 从较准且可比的观测拟合，训练源中用分层稳健 Huber/顺序似然，记录批号和源，支持检测限或 censor mask。能恢复可靠检测注释后，用适当删失似然。排序 loss 在同源预采真实非平局对/按 study 累积，独立测试无 Pearson 的版本。 | 真配对提升能支持共变。药物、饮食、转运、组织组成和 assay 均可驱动共变。 |
| 局部跨模态学习 | 优先按已配对 gene→protein、reaction→exchange、species→assay 的局部 mask 监督。若要对比，源内置换患者标签和 assay missingness，拆同源以内污染和跨源校准。用 decoder 无对齐、单任务、多任务三路区分真实配对价值。 | 全局对比或遮盖重建只反映统计信息，不能凭同患者正负划分断定生化共性。 |
| 基因依赖及真实扰动 | 依赖头测单基因 CRISPR dropout phenotype。若可用同系 WT/KO 代谢、酶或交换，做 paired change 的方向/幅度。划出 gene-held 与 line-held，另报告双 held。交换测 Slopes/单位。记录拷贝数、筛选平台、培养基和增殖率。 | Chronos 是适应度，不是急性 knockout 的丰度变化、药物敏感或合成致死。 |
| 机制教师和图 prior | 先用原始 S 下离线解析或 solver，蒸馏独立培养基/扰动的反应 rank、交换区间、方向或 FVA 基，掩盖无关反应和高不确定范围。放低权重，和仅 teacher、无 teacher 及误设介质比。用同一实测标签检验 teacher 的增益。 | 学生模仿偏置教师也会得高分。AMP、growth、环境假设和模型版本是条件。不能把教师输出写作真通量。 |
| 概率代谢状态 | 学异方差丰度误差或排序后验。功能状态另可预测 ensemble/FVA 区间或条件可行样本。分开观测噪声、模型不确定性和目标未辨识。用严格 study-held 数据验证区间校准、错误检测、缺测/未见平台适用性。 | 预测分布的变异不能从训练损失分解为真实生物流量变异。 |

跨任务梯度以有效可用目标、来源和独立 donor 为基准归一化。预注册每轮最少覆盖全部拟合 donor 的调度和任务抽样，避免重复过少 CCLE 个体。初试只用一项丰度加一项已审定功能或蛋白目标。共享分支、各任务专属 readout 和旧单任务都要保留。对齐强度、相对 loss 权重、上游解冻只由开发折决定。监测任务间梯度夹角和对立数据来源，只有可复现负迁移时才试分头、按组冻结或受控梯度法。

### 7.2 守恒消除不可能的解，观测决定能识别的量

**[推导]** 开放系统可用内部反应 $S_{int}$ 和边界输入 $B v_{ex}$ 表达 $d c/dt=S_{int}v_{int}+Bv_{ex}$。原始全模型的 $S v$ 已含其交换反应时，不能再加一次边界项。稳态约束至少在动态可忽略的内部物种上应用。稳态浓度 $c$ 可有多种水平，通量不必为零，也无法仅由 $S v=0$ 导出丰度。无其余约束时 $v=0$ 最小化平方残差。即使 $S$ 满行秩，$\dim\ker(S)\ge 12{,}748-8{,}374=4{,}374$。实际利用边界和不等式可缩小，但在有近平坦方向的可行域中，VICReg 增加样本变化仍可能只选到任意零空间方向或内部循环。在测量矩阵 $P$ 下，只要 $w\in\ker(S)\cap\ker(P)$ 且 $v+tw$ 仍满足边界，数据无法在两者间选择。对 exchange、测得 isotope constraints、可能方向，报告各函数可行域宽度与校准。丰度监督没有 $P v$ 的物理线性含义。

**建议的求解分工。** 初始核心只给反应 embedding 与潜力。交换环境、单位、growth 约束可得时离线拟合教师并转移区间/相对方向。若为边界真实观测要内生约束，第二阶段再做稀疏 QP。一个可验证的设置为
$$
v^*(z,e)=\arg\min_{v\in\mathcal F_e}\tfrac12(v-z)^T W(v-z) + \tfrac{\lambda}{2}\|v\|^2,
\quad W\succ0,\ \lambda\ge0.
$$
强凸使给定目标与可行域时解唯一。它选择了与 $z$ 近的可行解，解不会因强凸而获得真实通量身份。介质未知/不一致独立输出。不能以无解释的大 slack 隐藏不可行，必要时对受测边界加显式单位/测量误差区间，并报 slack、primal/dual residual、方向违例和可行率。已知 `ΔG` 方向及浓度区间时，按有活性反应 $v\Delta G\le0$ 筛查。严格热力学常引入非凸或整数问题、未知跨膜电位和活度。先做 loopless/热力学离线压力测试，再取可微凸子问题。检查 active-set 变化导致的梯度不稳，log 稳定性、边界扰动、对偶容差、退化与求解失败率。若少量目标的已知介质仅能支持稀疏可行性，没必要让每个病例每次反向过全网 QP。  
[Differentiable convex optimization layers](https://arxiv.org/abs/1910.12430) · [eQuilibrator](https://pmc.ncbi.nlm.nih.gov/articles/PMC8728285/) · [AMN](https://doi.org/10.1038/s41467-023-40380-0) · [EINN](https://pmc.ncbi.nlm.nih.gov/articles/PMC13474246/)

## 8. 数据、任务与独立评估

### 8.1 当前可用数据和新的扩展候选

**[历史实测/本地核对]** v6 匹配 1,318 个供体或细胞系供体。CAMP 四开发源 300 例（PRAD 91、ICC 86、DLBCL 62、BRCA1 61），FUSCC 258 例，加总 558 肿瘤组织供体。CCLE 非 Lung 727、iPOP 基线 33。各源测量对象含组织、培养细胞或血浆。从 2,328 个并集目标到 543 支撑、292 物理映射。在 543 支撑目标上中位 203 个非缺失发布值，有些来源经过上游插补。CAMP 公共 release 有 988 配对样本、15 研究，764 tumor、224 normal。与 UnitedMet RC18/RC20 有 220 个可确证重用的样本。CCLE 24Q2 的较大库存 911 exact model pairs、895 distinct donor、225 assays。UnitedMet 的 246 例 primary tumor 与四研究和 cohort 标签已有完整历史。标签范围不能扩为 1,318 人的通量真值。RNA 预训练数据可复用原 split，未经对齐的 SRA 不能直接叠入。  
[配对新增与未通过的 join](metabolic-v6-results/corpus_inventory.md) · [早期完整库存](metabolic_v3_benchmark.md) · [CAMP 版本](https://zenodo.org/records/7874228) · [CCLE 代谢组](https://doi.org/10.1038/s41591-019-0404-8) · [GTEx](https://gtexportal.org/home/downloads/adult-gtex/bulk_tissue_expression)

| 资源 | 可用性与身份审计 | 监督及实验优先级 |
|---|---|---|
| **DepMap CRISPR** | 官方数据下载及 26Q3 发布已核对。固定一个版本和文件 SHA，读取 `CRISPRGeneEffect.csv`、`Model.csv`、screen 度量和 matched RNA 条目。先可先用与既有 CCLE 表达轴相符的 24Q2 核验，26Q3 的资格视 RNA 可用性和向后兼容性。用 ACH/ModelID、患者 donor、lineage、Cellosaurus 和 DepMap model alias 建跨资源 split，留出 rare genes/lineages。没有跑具体数据 join，规模不先承诺。 [官方数据](https://depmap.org/portal/data_page/) · [26Q3](https://forum.depmap.org/t/announcing-the-26q3-release/4692) · [24Q2 版本](https://doi.org/10.25452/figshare.plus.25880521.v1) · [Chronos](https://doi.org/10.1186/s13059-021-02540-7) | 优先功能轨。Chronos 按 gene 和细胞系评估，声明研究中筛选时间/培养、拷贝数残留，比较同源依赖均值、表达 Ridge、DeepMeta。药物和双敲数据是独立端点。 |
| **NCI-60 CORE / CellMiner** | Jain 等报告 60 个细胞系的 219 种 extracellular 代谢物 consumption/release profile。原文附件可靠性、观察单位、培养基组成及重复需本地登记。CellMiner 提供基因表达和 ID。用 Cellosaurus 与 DepMap 核对同一细胞系及培养表型，绝不让不同别名跨 split。未计算可用 RNA 配对或 Human-GEM exchange 覆盖。 [CORE 原文](https://doi.org/10.1126/science.1218595) · [CellMiner](https://discover.nci.nih.gov/cellminer/home.do) | 交换方向/速率，优先小样本外部功能验证。若可比单位与 modeled medium 完整，才拟合物理边界目标。它仍只测净胞外交换。 |
| **CPTAC 教师** | PDC/CPTAC 定量矩阵有可追溯样本、批次、蛋白定量与配对转录源。已有 MetaCOMPASS 队列。以 PDC+GDC case/specimen 和暴露关系为各任务统一去重。报告 unique peptide、proteotypic 与共有亚基。 [PDC](https://dctd.cancer.gov/data-tools-biospecimens/data/pdc) · [旧蛋白折](generalization_report.md) | 酶蛋白的 measured auxiliary，优先验证与被留出功能的相关性。直接 RNA cis 匹配是强对照。TMT 不等于反应活性或绝对容量。 |
| **FUSCC TNBC 脂质与泛亚型** | 既有样本脂质面板可拓展覆盖，不增加独立供体。泛亚型论文 773 指研究总体，不能当独立配对数。HRA004845/OMIX004302 含需要访问与去重的受控档案，来源明确可能重用 330 TNBC 子集。先登记新站点/唯一 patient 和同一样本多模态交集。 [TNBC 原论文](https://doi.org/10.1038/s41422-022-00614-0) · [泛亚型论文](https://doi.org/10.1038/s43018-024-00725-0) · [OMIX](https://ngdc.cncb.ac.cn/omix/release/OMIX004302) | 肿瘤同组织跨研究/独立丰度候选，只有准入、去重和测量口径均通过后才作盲测。脂质 sum species 分层，一组同谱峰不按独立验证数累计。 |
| **公开队列与标记数据** | GSE135251 在 v6 实测有 216 RNA titles，与 ST001964 的 41 个本地 assay sample IDs 无 exact 交集，subject 字段空。Gemini 提到的 MTBLS5765/12807 本轮未核实逐个配对或可用 crosswalk，先登记为线索。另寻新站点同样本组织 RNA+LC–MS 或 signed medium+供体可匹配的 isotope tracing。生物样本登记、原始测量/批次、数据使用权都比样本数优先。 [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135251) · [Workbench](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?StudyID=ST001964) · [示例肿瘤同位素研究](https://doi.org/10.1016/j.cell.2017.09.019) | isotope enrichment/fraction与通过 ¹³C-MFA 反演的 flux 两种量分开。少量病例适合机制验证，必须用被测条件与约束。没有核实足够的新增新鲜临床盲测供体。 |
| **recount3 / ARCHS4** | bulk RNA 无代谢标签，可能重复 TCGA/GTEx/多个 SRA 提交。按 submitter、BioSample、组织、表达指纹和公开 donor 元数据做去重，标记上游模型训练暴露不明的样本。 [recount3](https://doi.org/10.1186/s13059-021-02533-6) · [ARCHS4](https://doi.org/10.1038/s41467-018-03766-1) | B 架构有本地重建与功能增量后才扩源。 |

### 8.2 四条独立评估轨

| 轨道 | 切分和主要判据 |
|---|---|
| **同研究** | FUSCC TNBC、CCLE 或 CAMP 大源按 donor/条件/技术组分组。源内支持、校准、Ridge/linear probe 用嵌套 train folds。先记录底线、可测覆盖和源内相对信号。拟合期按患者去重。 |
| **同组织跨研究** | 用 UnitedMet ccRCC 四研究或有组织、亚型、平台交集的 CAMP BRCA1/FUSCC 作开发演示。BRCA1 与 TNBC 的亚型、流程分布先审计，不能把差异完全归因于平台。新 source 内无标签输入不更新模型或归一化统计，使用归纳式协议。可分开报告预先定义的有限标签校准。 |
| **跨组织** | CAMP LOSO 和跨组织同 assayed compound 的开发集合。独立的 v7 确证需新患者、新研究，锁定模型、预测、支持集与分析计划。v5 历史六队列、v6 GBM、v4 CCLE Lung、UnitedMet 四队列都已评分，只适用于回归与开发理解。CAMP BRCA2 零合格、ccRCC2–4 隔离中。 |
| **功能迁移** | 按 line/donor、lineage、环境和 gene 冷启动做分轨。每个标签与拟合使用的同系数据共享 fold。使用同一任务标签进行训练不能算该任务的独立迁移。依赖报告 macro per-gene 和 held-line/lineage，交换报告符号、按可比原单位误差和区间覆盖，iPOP 报同人随时间变化，不用于把组织丰度与功能合并计分。 |

所有模型匹配输入覆盖与 target 支撑，统一预先登记主指标，报告 mapped+port、mapped no port、ambiguous、unmapped 的覆盖分层。丰度优先每分析物 Spearman、各研究中位、研究等权，再报 source-level 误差和样本校准。宏均值只代表评分的研究。用配对 donor bootstrap 在固定队列算区间，研究样本很少时保留每研究估计，不冒充未来研究置信区间。队列数充分时对评估环境做层级 bootstrap 或随机效应。功能指标按 assay 先锁方向、单位和测试面板，允许有解释的失败，停止更换主指标。统计对照的预测也应封存。跟踪所有 sources 的训练暴露与 provenance，按 assay 成员删失和是否必须目标 cohort 输入，单列 UnitedMet 等直推法。

## 9. 最小验证、决策与算力

### 9.1 推荐顺序和退路

| 阶段 | 最小证据 | 继续或停留的条件 |
|---|---|---|
| **0. 已完成的本轮研究活动** | 查 21 个 PR、审源码。用已有权重/已有 RNA 核实 A 的提取和组织信息、v6 两路预测组成及全图库存。第 3 节记录两个 checkpoint 的精确接口。 | 目前可批准小型原型的技术评审，架构效果仍待实测。 |
| **1. 获批后的兼容与数值验证** | 本地最小 synthetic 梯度验证，测试 gene 列置换能重新对齐、观察零与缺失、真实 GPR Boolean/KO、双向端口、ATP/redox/分区、全图四块的 CPU 稀疏/小例 dense 等价，确认原始 S/IDs SHA。BulkRNABert 在 masked 官方示例和各类本地单位样本测范围，冻结 features 与 raw Ridge 重放。 | 物理/身份不一致、masked forward 无可比结果或真实图分支无梯度时，修复数值和数据合同后再比较。小型烟测无须上物理求解器。 |
| **2. 核心科学对比** | 在同研究、同组织跨研究各选可对齐的一个开发组合，预先选目标及独立供体。比较 raw + matched shrinkage Ridge、冻结 bulk + 同头、A 真图、同容量角色/度匹配重连、无 GEM 的同输入局部模型。可在真实图有效时追加单独 GPR 置换，而非混在一个随机化组。比较从头训练 B 的轻量同设置版本，观察低表达酶/映射成功层、局部扰动和同源残差。 | 先指定任务相关的最小效应并用 paired intervals 指出是否有辨别力。真实图应至少在一个有功能含义的目标上胜过结构对照且不产生明确临床转移损失，才能支持继续投资。只有同源/基因均值能解释结果时，优先修数据和目标。 |
| **3. 功能迁移和尺寸** | 新任务只用已通过 join 审计的 Chronos、酶蛋白或交换之一。把训练得到的表征冻住，在未用此任务标签的分支评估 shared representation 与 raw RNA 和 teacher。通过后才追加 partial adaptation/PEFT、B 从零预训练或条件求解器。 | 若 A 上游移植覆盖差但 local GEM 臂有增量，选 B 或保留 raw local 编码器。若 A 和 B 均无图增益，保留分源 Ridge/轻量读出，延缓大训练。 |
| **4. 外部确认** | 完成新患者/站点和细胞系 alias 去重后锁定输入条件、训练集、chemistry coverage、对照、效应、模型和预测。冻结功能头用未见来源测试。 | 只有在未评分研究和独立功能轨支持，才声称存在跨任务代谢表示增益。没有可用独立数据时，保留开发可行性结论。 |

单个 checkpoint 在不同套任务上重训各自的编码器不能作为冻结迁移。测试集未见输出标签但有预训练 RNA 暴露时标注 input exposure，并另做严格复核。研发阶段可显式进行同研究/外研究 paired variance 分解。统计规划不应把小队列偶然正值设为过关标准。可先估计样本足量做决策所需效应及独立研究数，再批量训练。

### 9.2 本地优先与 SICC 使用

- **本地 Apple Silicon** 先执行轴、映射、稀疏等价、固定实例 CPU/Metal 梯度、少量 batch profile 和现有 encoder 一次性缓存。v6 的 Metal 155 秒是 dense denoiser 的历史 epoch loop，不是 v7 图吞吐基准。Mac 用 CPU 做稀疏算子的可复现基准，MPS 支持的 CSR、index-add 原子操作及 dtype 用 smoke test 判断是否回退。记录系统、Torch、threads、driver/backend 和基线占用。
- **SICC 按需使用。** 资源清单来自任务说明，包括 L40S 48GB、A100/H100 80GB、PRO 6000 96GB、V100 16GB、CPU/高内存。实际 partition、队列、可用性、QoS、配额、driver、BF16、Flash 和网络没有现场核实。获批后本地暂存签名/固定权重和允许的数据，上传到自己的共享目录，核对 SHA，再在一张 L40S 或可获得的 A100 上 profile。V100 可用作独立的 CUDA 精度兼容控制，不能套用 BF16 路径。大 HBM 用于上游端到端、更大微批或多 KO 支路，对稀疏统计验证优先用 CPU/常规高内存。未使用无关实验室服务器。
- **测量计划。** 固定 sample manifest 与 seed，使用 synthetic 和已准入输入。热身后对 batch 1/2/4/8/16/32 分别测试，记录同步 step 吞吐、峰值 allocated/reserved、CPU RSS、CSR/edge 路径、optimizer、forward/grad split、样本缓存 I/O、loss NaN、FP32 偏差以及 OOM 恢复。以 microbatch+accumulation 和 activation checkpointing 对照，确认层级和边类型峰值。A 同时测 full-length SDPA、只取 GEM token 的缓存一次性耗时、装载速度及缓存空间。B 先 profile 一个固定形状的完整训练步。QP 求解器报一次 setup/solve 和 warm start、medium、残差和每例不确定性。profile 通过后才用实际速率估 GPU 小时及集群资源。

## 10. 新颖性、Gemini 复核与未决问题

### 10.1 最接近的竞争方法

- **丰度和相对秩。** UnitedMet 已覆盖跨源 RNA–代谢共变、排序后验和部分同位素迁移。Metab8D 用 CCLE 多组学与机器学习建立代谢 regulome 和预测。MetaCOMPASS 的假设更窄，要求同一个有反应/物种身份的表示，在 single-sample inductive 条件及冻结探针下迁移到另一个实测功能。可用 source Ridge、UnitedMet 的明确直推 lane、Metab8D 可匹配的队列切分对照。 [UnitedMet](https://doi.org/10.1038/s43018-025-00943-0) · [Metab8D](https://doi.org/10.1038/s42003-026-10409-3)
- **边界、网络与物理。** Wagner Compass、METAFlux 和 scFEA 已分别覆盖大规模反应潜力、GEM QP 与图分解/守恒损失。AMN、MINN、EINN 已展示神经向量与 GEM 或酶约束融合（例如 EINN 的神经先验加 ecGEM 机械模块），所以“神经＋质量守恒”不足以构成新颖性。若 v7 的观察头、原位反应表示和双图在匹配消融下提供跨 assay 转移，贡献才有清楚边界。 [AMN](https://doi.org/10.1038/s41467-023-40380-0) · [MINN](https://doi.org/10.1016/j.csbj.2025.08.004) · [EINN](https://pmc.ncbi.nlm.nih.gov/articles/PMC13474246/)
- **功能依赖和扰动。** DeepMeta 用样本特异 enzyme graph GAT 提取目标基因向量，用表达 MLP 提取细胞状态，两路融合预测代谢基因依赖。酶图节点另有化学和遗传扰动签名特征，所以对照时区分其原输入与同 RNA 条件。GEM+GNN 工作也已将 GEM 或 flux sampling 融入必需性预测。先用同数据、同输出来测试 v7 表示是否在跨基因/谱系、换组织或换观测上仍有收益。GEARS 等预测表达扰动，任务和细胞适应度/交换不相同。线性和扰动均值对照需要保留。 [DeepMeta](https://github.com/XSLiuLab/DeepMeta) · [GEM-GNN](https://doi.org/10.1038/s41540-024-00348-2) · [flux sampling/GNN](https://doi.org/10.1038/s41540-026-00738-8) · [GEARS](https://doi.org/10.1038/s41587-023-01905-6) · [扰动线性对照](https://doi.org/10.1038/s41592-025-02772-6)
- **架构既有技术。** Performer、Perceiver、FlashAttention、GPR Boolean 处理、软/硬路径聚合和 PEFT 都有先例。独立的新颖性问题是：能否用少量已配对标签学到一套可解释的**条件代谢表示**，完整保留反应/区室 IDs，并证明其跨真实端点的收益确实来自 GPR 和物理路线。确认需真实拓扑 vs 类型匹配重连、真/乱配对、基因/非图对照、严格冻结的新任务探针、不同 assay 的组织重复。若只改善丰度预测，对外贡献应表述为特定预测和评估结果。

### 10.2 对 Gemini 的逐项决策

| Gemini 论点 | 独立核查后的设计处理 |
|---|---|
| 先把全网约到 ~1,800 reactions/~1,500 species | 本地全矩阵约 0.051% 密度且 v5 已成功走全图。保留全分辨率物理和神经节点，软层级按任务支持。正式可逆约简只有在守护测试下才引入。 |
| 任意隐向量 SoftMin/SoftMax 实现限速酶，FiLM 带加性偏置却挡住全局捷径 | 真实 Boolean 与可用性区间单独执行，向量用于条件上下文。只对动态局部状态乘性缩放，加上下文置换和无 gate 对照。 |
| 质量守恒 + VICReg 提供无配对的实际代谢学习 | 约束核函数仍存在大量非零解。加入 measured boundary/perturbation 才增加可辨识信息，联合区间和误差，先做有边界的离线老师。 |
| 端到端过拟合和组织身份解释全部负迁移 | 匹配的预训练/随机及 GTEx 组织诊断证实保留组织强信号，结合历史后期退化支持检验。冻结与完整模型同时换了头和损失，未隔离单一机制。局部贡献实测不支持 <1% 的预期。 |
| BulkRNABert 能直接给基因输出，PEFT 立刻成为标准做法 | 权重输出已经端到端核实，要求固定列轴和版本，19,062 个位点、旧新 64/66 输出维不同。先冻结和缓存，验证实际迁移后再比较 PEFT。 |
| 蛋白与依赖辅助、同组织/跨组织拆分以及新盲测 | 采用并为不同终点规定单位、假设和 donor 冷启动，核查 FUSCC 的重用、CCLE/DepMap 别名和 SICC 的现场可用性。 |

### 10.3 未决问题与优先级

1. **外部组学轴与训练暴露。** 2,670/2,870 的静态交集在每个 v6 source 的受测 GPR 完整度有多少？候选 A 的未知 gene 和非 TPM 源触发怎样的预定义回退？上游训练样本能确定到病例还是只有 dataset/癌种级？
2. **跨组织学习的真实限制。** 在统一训练头和预处理后，frozen/PEFT 与全量的差距是否仍在？组织内残差对丰度/蛋白/功能有多少独立可预测性？真实图优势是否集中于 reaction-level 的可定位测量？
3. **化学和介质边界。** 251 无图的训练支撑目标有多少属于峰级未注释、兼容 ID 缺口、脂质异构层和真正 GEM 未覆盖？交换测量能否获得 assay＋介质＋单位的一致 crosswalk？组织的真实空间和转运信息缺失时哪些结论必须退回相对丰度？
4. **功能 cold start。** DepMap 与 CCLE/NCI 的 donor/lineage 严格去重后还有多少有效 held lines 和独立靶点？同流表征对不在训练目标里的 KO 与适应度是否有增量？组合 KO 需要什么额外验证？
5. **新确认集与算力。** 哪个可获批的新肿瘤研究提供未见真实配对、独立异构体与足够 assay 重合？集群网络与队列何时可用？全图反向瓶颈是 kernel 还是 I/O？

## 11. 证据复查索引

- **历史源码**。第 2 节逐条给出 PR 链接与 head。#1–10、#12–21 用 Git 对应 tree 或该变更集读取。#11 通过 GitHub PR 文件补丁读取。v6 分析使用本地有权重的研究快照与 review 文档交叉对齐。使用 PR head 的固定 SHA 可防后续漂移。 [最终 v6 PR](https://github.com/Jerrist00741/MetaCOMPASS/pull/21)
- **本地矩阵**。Human-GEM v2.1.1 的 `data/v3/processed/network_registry.json` SHA-256 `a99e82e99fe59b9ff10e23a0315b0d70cc1b3e46a5aa79a0497bf64aae4e9047`，`stoichiometry.npz` SHA-256 `b4d26a1a27861993e6be9ee76524c5a02fb81d5bad5f484af7347c805d1bcf31`。使用 `network_axes.json` 与 SciPy CSR，部位由 registry 的 compartment，连通分量用无向 `bmat([[None,S],[S.T,None]])`，方向以 bounds 的符号计数。 [GEM 解析器](../data_pipeline/human_gem.py)
- **本地 v6 诊断**。GTEx 用 `data/v6/pretrain/{x.npy,seen.npy,split.local.tsv}` 和 `artifacts/metabolic-v6/pretraining-wide/encoder.pt`，`load_encoder` 与 `torch.manual_seed(3019)` 同结构随机。只在 GTEx train 计算质心，held RNA 上测试。局部项用 `artifacts/metabolic-v6/inference/model-3019.pt`，按 `Predictor` 预处理后比较 `model(...,return_state=True)` 和 `model.head(state)`，用原 `support` 及 `port//2` 的非空目标，不按目标值或可见结果挑选。 [权重合同](metabolic_v6_inference.md) · [RNA 口径](metabolic-v6-results/pretraining/README.md)
- **上游 checkpoint**。BulkRNABert 核对 `bulkrnabert.py::BulkRNABert/MultiHeadAttention`、`tokenizer.py::BinnedOmicTokenizer`、示例数据轴和 safetensors header。COMPASS-PT 核对 `compass/main.py::PreTrainer.extract`、`compass/model/tune.py::Extractor`、`compass/model/model.py::Compass.inputencoder`，使用现有冻结 `data/raw/pretrainer.pt` SHA-256 `4fd174b45be816f3b1b3da32541a1c99d76771b37744a3292da977b2e0f71234`。其它权重在对应段记录为仅源码/文档核对。没有共享样本级输出。 [固定 bulk 发布](https://huggingface.co/InstaDeepAI/BulkRNABert/tree/4ee84d56647299e0b0143a6f1b91d9905209f6df) · [COMPASS 权重配置](../configs/compass.json)

### CAMP 队列与输入适用性

以下是 `data/v3/converted_extensions/inventory.json` 的 release 配对库存。在这张表的 raw release 层，代谢观测为原始 data sheet 的相对 assay 丰度。各工作簿的独立仪器、模式和批次以作者实验元数据为准。肿瘤列为样本，v6 数据载入时另做病例去重和支持筛选。至少三个 v6 开发源的 RNA 为归一化微阵列，导致 A 只能先在 TPM 合格的子集比较。对全七源的公平比较需要另启原始表达支路或经过审定的跨平台适配。 [CAMP release](https://zenodo.org/records/7874228) · [数据清单](metabolic_v3_benchmark.md)

| 队列 | 总配对 | 肿瘤配对 | 可观察 assay 特征 | RNA 单位 | v6 评估角色 |
|---|---:|---:|---:|---|---|
| BRCA1 | 108 | 61 | 533 | 标准化微阵列 | 开发 |
| BRCA2 | 18 | 18 | 397 | TPM | v6 零合格 |
| COAD | 76 | 37 | 161 | 标准化微阵列 | 历史评分 |
| DLBCL | 62 | 62 | 723 | TPM | 开发 |
| GBM | 80 | 74 | 713 | TPM | 历史评分 |
| HCC | 54 | 54 | 178 | 标准化微阵列 | 历史评分 |
| HurthleCC | 31 | 28 | 727 | TPM | 历史评分 |
| ICC | 86 | 86 | 178 | 标准化微阵列 | 开发 |
| OV | 45 | 45 | 374 | 标准化微阵列 | 历史评分 |
| PDAC | 39 | 27 | 350 | 标准化微阵列 | 历史评分 |
| PRAD | 137 | 91 | 464 | 标准化微阵列 | 开发 |
| ccRCC1 | 32 | 32 | 819 | TPM | 历史评分 |
| ccRCC2 | 30 | 30 | 773 | TPM | 与 UnitedMet 重叠，隔离 |
| ccRCC3 | 114 | 67 | 778 | TPM | 与 UnitedMet 重叠，隔离 |
| ccRCC4 | 76 | 52 | 1012 | TPM | 与 UnitedMet 重叠，隔离 |
