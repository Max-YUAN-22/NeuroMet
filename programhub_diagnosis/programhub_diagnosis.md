# ProgramHub 失败诊断与受控神经网络比较

**结论。** ProgramHub 的正式外折负相关，主要体现了有限配对监督下的低泛化，以及不同外折预测合并排名对结果的额外影响。小批次测试能学习真实标签，拟合与验证的差距很大。恢复存档训练的确切数据和目标顺序后，正式 OOF 抽查复现到约 10⁻⁶，**现有证据不支持把正式结果归咎于轴错配、符号反转或预训练漏载**。另有一项已修复的 V100 历史 checkpoint 回放兼容问题。经稳定化的小 MLP 仍低于 Ridge，本轮到此停止优化。

本诊断基于 PR #26 的 `8e3829e`。它分别使用正式三外折已有导出、历史全臂 fit/internal-monitor 和既有冻结/训练式消融。各分区与供体统计按原用途报告。原 [HSCI4012 成绩](../course_benchmark/RESULTS.md) 及其源码和图表保持在原位置。

## 1. 数据、输出和权重审计

| 核查 | 实测结果 |
|---|---|
| 样本、供体、面板和目标 | 核对种子 3019 的 3 外折 × 2 臂 × 3 模型 × 9 面板，共 162 份导出。原始 RNA profile row、供体、目标索引顺序和有限标签掩码一致。每次采样的行和目标在冻结面板上查验，并逐批重算有效监督数。 |
| RNA 归一化 | 统一 `prepared/bulk.npy` 和基因轴。训练与推理用同一拟合集表达均值/标准差以及缺失掩码。回放核对 checkpoint 的 `fit_mean`、`fit_std`。旧 V100 和后续 OOF 采样代码不同，比较使用真实日志逐批坐标。 |
| 代谢标签单位 | 监督使用 support 的 fit-only 中心和尺度。继承面板在标准化尺度裁剪至 [−8, 8]。直接输出乘原 fit 尺度再加中心，残差按自己的 anchor 训练尺度还原。正式合并排名使用冻结发布值。审计发现 FUSCC 与 DLBCL 的历史裁剪影响部分数值，有限观测掩码一致。 |
| FUSCC 观测性质 | 258 个原始配对样本组成的发布矩阵具有上游插补。研究未提供本项目可用的原始逐单元观测掩码。有限值、裁剪与插补分开记账。FUSCC 的 Huber、相关性及 tiny-batch 结果均针对发布值。 |
| 输出字段 | `absolute` 是直接神经输出。`residual` 是独立校正头的值，`prediction` 在指定 Ridge 时等于 Ridge + residual，未指定时等于 absolute。存档 `family_fixed` 数值与固定 800 步版本一致，`family_selected_family` 通过各任务的折内 step/η 记录和 Ridge 逐项复核。复合预测字段和模型对象的残差头都有实测断言。 |
| 外折 checkpoint | 18 个正式神经比较臂全部从私有存档核对。预训练文件散列与监督 `--init` 一致，数据、供体和阶段匹配。监督文件散列与各自预测导出的 encoder 记录一致。抽查第一折第一臂的三个模型、各九个面板，CPU 重跑与原 `absolute` 的最大面板 RMSE 为 1.44×10⁻⁶ 个标准化单位。 |
| Tiny-batch | 用实际 ProgramHub 在 FUSCC 发布矩阵的 8 供体、16 目标、128 个有限标签上训练 100 步。Huber 从 **0.41818** 降至 **0.02060**，证明该模型及监督通路能够拟合这个小批次。 |

[对齐报告](results/alignment.tsv) · [外折 checkpoint](results/oof_checkpoints.tsv) · [数值回放](results/oof_output_replay.tsv) · [Tiny-batch](results/tiny_batch.json) · [历史 FUSCC 观测说明](../docs/metabolic-performance-results/round2-followup/README.md)

### 已修复的兼容问题

早期 V100 加载器在 `Study._append` 中先随机打乱可监督的目标索引，再给匿名的面板私有目标分配 embedding 行号。后续嵌套 CV 代码按原始索引排序。两套映射的 embedding 张量形状可以完全相同，因此仅用 `load_state_dict` 不能验证行号语义。将旧权重与当前索引直接组合，FUSCC monitor 中 382 个目标绑定发生交换。直接回放三个模型时，该面板 RMSE 为 **0.17982 / 0.25789 / 0.18870**。恢复原版 fit-only 排序后，三个模型均低于 **9×10⁻⁷**。其余八个面板同样回到 FP32 回放误差量级。

修复限定在诊断的旧 checkpoint 入口。它识别原训练源码指纹、恢复原目标行号，拒绝用排序后的新轴静默回放旧权重。最小回归测试验证同形状 embedding 仍会错取并覆盖无法恢复的情况。正式 OOF checkpoint 使用后续版本且数值回放匹配，因而无需改动正式成绩。 [对照复现](results/offset_order_reproducer.tsv) · [修复](replay.py) · [测试](test_replay.py)

## 2. 低泛化来自哪里

### 过拟合、分数范围压缩和目标稀疏同时存在

- 历史全臂同目标训练/监控比较中，ProgramHub Direct 的代谢物 Spearman 从 **0.4021** 降到 **0.0782**，脂质从 **0.7601** 降到 **0.2274**。其监督窗口训练 Huber 从 **0.3881** 降至 **0.2352**，同期代谢物监控 Huber 从 **0.3938** 升至 **0.4049**。OmniPLE 的监控代谢 Huber 也上升，多任务训练改善了一部分脂质监控误差。训练与监控的差距明确，但仅凭这组曲线无法分离全部过拟合与平台噪声来源。
- 正式 OOF 中，ProgramHub Direct 的预测/标签 SD 比的研究宏中位数为代谢物 **0.218**、脂质 **0.342**。Ridge 为 **0.285 / 0.468**。在 1,124 个共同面板目标上，三种已训练神经模型都没有落到 SD 比 <0.05 的描述性近常数范围。主要问题是动态范围压缩和错排。负号诊断翻转代谢物和脂质的相关系数，无法同时改善两项任务。 [逐目标 Pearson、Spearman、预测均值、SD、IQR 与取负诊断](results/oof_targets.tsv.gz)
- 复算采样日志后，种子 3019 每种神经模型在 6,912 个 OOF 臂×面板目标位置中有 **574 个零监督暴露**，全部在 Cherkaoui（260）和 DLBCL（314）。外折臂中探针目标实际接触的独立供体中位数是 **18**，有限标签采样次数中位数为 **194**，抽中该目标的 optimizer updates 中位数也是 **18**。按同一目标分别计量的指标恰好具有相同的两个中位数，不代表抽样和独立供体等价。表中分别给出训练可用标签、见过的不同供体、重复使用的有限标签和抽样更新数。 [逐目标 OOF 采样账本](results/oof_sampling.tsv.gz) · [历史全臂采样账本](results/fit_monitor_sampling.tsv.gz)

### 跨折合并解释了部分负号，仍有相对 Ridge 的差距

固定候选目标为至少两折各有 8 个可用供体的 853 个代谢物、256 个脂质坐标。用标准 Spearman 作两种聚合。下表是诊断性重分组，课程主表仍是原 868/256 目标的 pooled OOF。

| 方法 | 代谢物折内平均 | 代谢物合并 | 脂质折内平均 | 脂质合并 |
|---|---:|---:|---:|---:|
| Ridge | 0.1052 | 0.0294 | 0.3092 | 0.2534 |
| ProgramHub Direct | 0.0506 | −0.0337 | 0.1878 | 0.1002 |
| ProgramHub Multi-task | 0.0606 | −0.0290 | 0.2264 | 0.1306 |
| OmniPLE | 0.0338 | −0.0351 | 0.1808 | 0.0972 |

折内评价把不同模型拟合不能互相排序的跨折成对预测排除。折间样本分布、预测中心和尺度都可能影响合并排名；这些数字说明影响存在，没有识别出唯一成因。Ridge 也受折合并影响，幅度更小。折内按研究汇总后，神经模型也低于 Ridge。逐研究表显示 Cherkaoui 与 DLBCL 的分数普遍很弱，FUSCC 与 SKCM 的 Ridge 优势较明显。这轮没有独立的平台迁移试验，研究/平台差异和测量噪声的相对贡献未被隔离。 [折内/合并同目标](results/within_fold_macro.tsv) · [每研究](results/oof_by_study.tsv) · [每面板](results/oof_by_panel.tsv)

## 3. 架构证据

| 通道 | 证据和限制 |
|---|---|
| 连续 RNA 旁路 | 在锁定的全臂多任务权重上，ProgramHub/OmniPLE 去掉旁路后，监控脂质 Spearman 从 0.2240/0.2209 降到 −0.0530/−0.0601。训练式的 no-skip 首折直接读出同样偏弱。冻结移除受分布扰动影响，不能反推移除通道后重新训练的最优表现。 |
| Biological Program Tokens 和目标局部通道 | 同一冻结权重关闭 program read 或 local value 时，ProgramHub 脂质绝对变化 ≤0.0007，OmniPLE ≤0.0025。首折重新训练的 no-programs 直接读出为代谢物 0.0122、脂质 0.0767。现有证据更支持旁路承载主要的可用预测信号。 |
| 目标描述符与私有 offsets | 目标描述符作用于 family decoder，局部 RNA 和程序状态由目标查询索引。已有去描述符首折直接读出为 0.0501/0.1036。完整三折的去身份大模型仍低于 Ridge，且该容量实验同时涉及更大主干，不能将结果单独归因于取消 803,808 个 offsets。 |
| 预训练与监督更新 | 18 个 OOF 臂的初始化文件全部吻合。历史全臂直接模型在监督后 program pool、trunk、global skip、target offsets 均有权重变化。Direct 的 program/register 表征在固定的 16 个支持 profiles 中，相对 L2 变化为 1.63、配对平均余弦 −0.33。整体表征确有变化。直接监督阶段的 residual head 存储值保持零，后续残差单独校准。尚无同预算随机初始化对照估计预训练的净增益。 |

[冻结对照](../docs/metabolic-performance-results/results/v100-frozen-inference-diagnostics.json) · [训练式旁路](../docs/metabolic-performance-results/round2-followup/no-skip-ablation-first-fold.json) · [训练式程序 token](../docs/metabolic-performance-results/round2-followup/no-programs-ablation-first-fold.json) · [训练式描述符](../docs/metabolic-performance-results/published-benchmark/metabolic-program-no-descriptors.json) · [权重变化](results/weight_changes.tsv) · [表征变化](results/fit_monitor_checkpoints.json)

## 4. 受控 v1.2 MLP 对照

使用冻结 v1.2 的原始全臂 fit/internal-monitor。九个面板覆盖 **223 个拟合独立供体或细胞系、72 个监控组**。监控 Cherkaoui 的 5 个独立细胞系低于 8 个单位阈值。为了直接比较训练和监控差距，下表两侧使用相同的 690 个代谢目标及 256 个脂质目标。RNA 从同一个 19,062 维台账读取，以相同的训练侧均值和标准差预处理。目标共用缺失掩码和 fit-only 标准化，所有 Huber 以那个标准化空间报告。Ridge 只在支持供体内选正则。

两版小 MLP 各运行 2,000 次更新，逐批重放原单任务 ProgramHub 的实际供体、目标和缺失标签坐标，累计均为 **3,786,259 次有限标签暴露**，采用相同的 Huber + Pairwise、学习率分组、调度及同面板重复供体逆频数权重。训练日志实际覆盖十个代谢面板和 236 个独立有监督组，其中九面板用于对照评分。直接输入的 MLP 全量输入、一个 64 维 GELU 隐层和小型面板读出。看到该版本近常数后，增加一次固定的 **32 维 fit-only 白化 PCA 层**作为稳定性对照，其输入 RNA、标签、优化器及预算相同。PCA 拟合使用这九个评价面板中有代谢监督的支持 profiles。选点只使用原监控分区。多任务 ProgramHub 的 4,000 更新含辅助监督。

| 方法 | 参数量 | 选中步 | Train 代谢 / 脂质 ρ | Monitor 代谢 / 脂质 ρ | Monitor 代谢 / 脂质 Huber |
|---|---:|---:|---:|---:|---:|
| Raw RNA Ridge | 每目标一组 RNA 系数与截距，双形式求解 | 闭式 | 0.8616 / 0.8950 | **0.1205 / 0.3191** | 0.4248 / **0.3601** |
| ProgramHub Direct | 2,284,105 | 1,750 | 0.4021 / 0.7601 | 0.0782 / 0.2274 | 0.4106 / 0.3889 |
| ProgramHub Multi-task | 2,284,105 | 4,000 | 0.4277 / 0.8030 | 0.0676 / 0.2240 | 0.4229 / 0.3927 |
| OmniPLE | 2,957,667 | 2,000 | 0.4499 / 0.7767 | 0.0480 / 0.2439 | 0.4355 / 0.4073 |
| 全 RNA MLP | 1,823,232 | 1,500 | 0.0060 / 0.0042 | 0.0355 / −0.0173 | **0.4077** / 0.3958 |
| PCA RNA MLP | 605,312 可训练 | 2,000 | 0.3601 / 0.6643 | 0.0865 / 0.1995 | 0.4081 / 0.3870 |

全 RNA MLP 近常数预测占监控目标的 100%。PCA 版恢复了动态范围，脂质监控预测/标签 SD 比中位数为 0.344，并学到了训练信号。在相同支持上的监控 Spearman 仍落后 Ridge。其代谢物 Huber 低于 Ridge，说明更低的误差不必然带来更准确的供体排序。PCA-MLP 到预设预算仍在改善，意味着本试验的结论是等预算结果，不能外推到收敛上限。各方法只在内部监控比较，单种子、历史复用。 [同目标训练与监控统计](results/matched_same_targets_macro.tsv) · [每面板支持](results/matched_panel_support.tsv) · [逐目标诊断](results/matched_targets.tsv.gz)

## 5. 判定与课设组织

| 类别 | 已确证 | 未解决的问题 |
|---|---|---|
| 实现与回放 | 早期 checkpoint 的目标 embedding 顺序兼容问题已复现并修复。正确顺序使存档预测恢复到 10⁻⁶ 量级。正式 OOF 轴、训练血缘与抽查输出匹配。 | 没有对不在存档范围内的 checkpoint 做全版本兼容承诺。 |
| 模型与监督策略 | ProgramHub 能拟合小批次和训练集，验证排序明显落后 Ridge。现有预测主要依赖 RNA skip。低秩 MLP 能学习，同预算仍落后。 | 预训练的净增益、Huber 与 pairwise 各自贡献未用新对照识别。 |
| 数据集 | 一部分面板外折的目标从未见到监督。重复采样不能增加独立样本。FUSCC 原始逐单元实测掩码缺失。 | 平台迁移、标签噪声和未观测代谢变化各自贡献未定量。 |
| 评价口径 | 同目标折内评价明显缓解 pooled OOF 的负相关。Ridge 优势仍在。历史内监控、折内敏感性和三折合并各自保留。 | 仍需真正独立外部队列才能量化转移效果。 |

本轮没有新增 ProgramHub 训练或 Phase 3 搜索。已有冻结和训练式消融覆盖最强的旁路信号；PCA MLP 同预算也无法追平 Ridge。课设按 **固定协议及支持量 → ProgramHub、MetaRidge 和 Ridge → 神经模型诊断和生物先验扩展** 组织。ProgramHub 是深度学习主实验，MetaRidge 是重点混合核方法，Ridge 是强统计基线。MetaRidge 的两种实现和协议特异性增益见[课程报告提纲](../course_benchmark/PRESENTATION_REPORT.md)。用 [训练与验证](figures/01_training_validation.pdf)、[预测方差](figures/02_prediction_variance.pdf) 和 [跨折与通道对照](figures/03_fold_and_path_controls.pdf) 展示这三个层次。
