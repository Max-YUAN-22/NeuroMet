# UnitedMet paper-native benchmark

本轮基于 PR #26 `891e17d`。四队列的 RNA 输入、GPR 先验和 GAZE 无标签预测均已保存。本轮按用户批准的 A、B 执行，采用 [同一模型与分割配置](../../../configs/metabolic-unitedmet-paper-native-final.json) 和 [简化运行入口](reproduce.md)。

## 实测结论

SICC CPU 作业 `29478` 完成八组拟合。UnitedMet 每组实际运行 2,000 步，八份日志的查询代谢似然项均为零。全部预测先写入私有目录，随后对 A、B 执行一次计分。采用 PyTorch 2.7.1、Pyro 1.9.1 和 Python 3.12.12。供体配对区间来自严格范围，标本范围保留原作者计分单位。 [统一成绩与供体配对区间](results.md) · [完整训练曲线](training.json)

- **Raw RNA Ridge 作为课设主预测器。** 严格供体范围中 Ridge mean Spearman 为 0.26554，UnitedMet 为 0.21384。Ridge 在四个队列的点估计都更高，CPTAC 和 CPTAC_val 的配对 95% CI 支持增益，RC18 和 RC20 的区间仍跨零。
- **GPR 作为生物先验对照。** GPR v2 在严格范围点估计最高（0.26704，较 Ridge +0.00150），GPR v1 为 0.26586。全目标与映射子集上的 v1/v2 配对区间均跨零。RC20 映射子集的 v2 增益为 +0.01246，95% CI [−0.00712, +0.02751]。这个方向值得展示，现有结果不足以确认生物先验带来稳定增益。
- **MetaRidge 的排序随评分单位改变。** RNA-only 适配版在作者标本范围领先 Ridge +0.00759。改为严格供体聚合后低于 Ridge −0.00730，四队列的配对区间均跨零。输入由 RNA rank/RBF 视图组成。
- **作者指标与本次实测。** UnitedMet 全标本范围的四个作者式 median Spearman 相对论文依次变化 +0.00423、+0.00382、−0.00873、−0.00621。正相关且 BH q<0.1 的数量依次为 76/156、89/129、449/709、462/718。预算、查询代谢全部屏蔽、标本和数值覆盖的差异均已记录，现有结果无法拆分各自的影响。 [UnitedMet 原文](https://doi.org/10.1038/s43018-025-00943-0)
- **GAZE 单独报告。** cohort-only 在 RC18/RC20 的 median Spearman 分别为 −0.00044、0.03337，复现作者发布报告的 −0.0004 和 0.033。cohort-plus-targets 在各自的有效目标上为 0.03545、−0.08013。R² 直接依据作者 assessment 与已封存输出计算，未进行外部校准。两种任务的覆盖不同，结果分别展示。 [GAZE 官方发布](https://github.com/nrclaudio/gaze-reproducibility/releases/tag/v2026.11.11)

课设可展示严格供体共同支持表和 GPR 消融作为有监督预测比较，并用作者标本范围、UnitedMet 作者指标与 GAZE 单列解释复现协议。四个肾癌队列已有历史使用记录，结果属于历史论文基准重跑。现有结果支持同协议的模型比较，独立临床泛化仍未验证。

## 原论文设置与可复核差异

Extended Data Fig. 1a 的四组统计数据各有 36 个维数 × 10 折。以 Kneedle 0.8.5、convex/decreasing 对每个维数的平均 MAE 寻找拐点，实际复算得到 **51 / 81 / 31 / 51**。最小平均 MAE 所在维数分别为 331 / 341 / 351 / 241。十折按参考中可跨批次比较的代谢目标分组，论文以目标排名 MAE 选拐点。四轮最终设置使用该表复原，而严格供体敏感性沿用同一组预先固定的维数。 [论文 Extended Data Fig. 1 与 Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12122372/#Fig6) · [作者统计工作簿](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs43018-025-00943-0/MediaObjects/43018_2025_943_MOESM7_ESM.xlsx)

官方 RNA loader 分队列过滤全零或全缺失列，再取交集。按作者的 CSV 解析方式处理重名基因列后，实测交集 **20,171**，与论文一致。代谢组是 harmonized 目标并集。Zenodo 本版表头并集 **1,147**，CPTAC 为 182 列，论文 Methods 各多报 1 个。四轮跨队列可比的表头数相符。实际有限观测由同支持成绩表报告。论文原计分用队列内 TIC 后的分特征排序和删失排名，并以正 Spearman 及 BH q < 0.1 计入 well-predicted。共同支持表在真实有限观测上计分，不把删失填充值当测量。 [作者数据](https://zenodo.org/records/11286535) · [TIC 和特征处理源码](https://github.com/reznik-lab/UnitedMet/blob/a9a5a5c3d8980eab90843d47d3e7d32948e319fc/Performance_Benchmarking/scripts/data_processing.py)

| 查询队列 | 作者标本数 | 严格已解析标本 / 供体 | 待解析或冲突 | 参考覆盖目标表头 | 查询独有表头 | 冻结潜在维数 |
|---|---:|---:|---:|---:|---:|---:|
| CPTAC | 50 | 50 / 50 | 0 | 156 | 26 | 51 |
| CPTAC_val | 71 | 71 / 56 | 0 | 129 | 1 | 81 |
| RC18 | 144 | 114 / 17 | 30 | 709 | 74 | 31 |
| RC20 | 76 | 70 / 12 | 6 | 718 | 294 | 51 |

Tang 的原始配对表与 Golkaram Supplementary Table S3 在 29 个已确认 MSKCC 供体间形成唯一双向别名。以原始 RNA 标本、组织类型及已锚定别名交叉核对，又确认 RC18 2 个、RC20 10 个标本，供体总数维持 29。另有一个 RC20 标本虽在 RNA 表中出现，其代谢配对与原来源冲突，继续隔离。重新检查了 Tang WTS/WES 元数据，WTS 只有批次证据。严格范围已验证的跨队列供体交集为零，未解析记录归属仍未知。 [Tang 来源方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC10603615/) · [Golkaram 原始 RNA 来源与补充表](https://doi.org/10.1186/s13073-022-01146-3) · [审计输出](renal-audit.json)

作者最终 CLI 的 SVI 默认 2,000 步、Adam 0.001、seed 42，后验 1,000 次抽样。论文称 ELBO 相对变化阈值 0.01，固定提交的实现按相邻两步**绝对**差 ≤ 0.01 停止。最终各轮历史实际更新次数及提交参数无法由已公开日志确认。登记的本次复跑遵循已发布代码和默认预算，并记录实际步数及完整曲线。作者超参 CV 拟合脚本采用加权 SVI；Figure 2 benchmark 最终调用 unweighted SVI。更改预算、RNA、权重与掩码均是单独协议。 [官方训练源码](https://github.com/reznik-lab/UnitedMet/blob/a9a5a5c3d8980eab90843d47d3e7d32948e319fc/Performance_Benchmarking/scripts/PL_rna_trial_pyro.py) · [官方 CV 源码](https://github.com/reznik-lab/UnitedMet/blob/a9a5a5c3d8980eab90843d47d3e7d32948e319fc/Performance_Benchmarking/scripts/CV_pyro.py)

## 两个结果范围及外部曝光

- **作者标本范围。** 50/71/144/76 标本。在整块屏蔽的共同对照中，UnitedMet 使用查询队列 RNA 联合拟合，属于转导模型。Ridge、GPR 和 MetaRidge 用三参考队列拟合、逐标本推理，输入可用基因轴固定为作者公开预处理交集。刊载 Figure 2b 已有聚合参照，四轮 numeric median 为 0.2683、0.3278、0.2432、0.2985。RC18 发布源有 708 条数值，候选分母为 709。本轮实测见结果表。 [已归档的发布结果](../../metabolic-v3-results/published_fig2_summary.csv)
- **严格供体敏感性。** 50/71/114/70 标本中，按每目标可用标本在供体内聚合。不同方法使用同一批观测支持并计算相对于 Ridge 的配对差值及供体 bootstrap。无需用查询标签来选择局部核权重。
- **GPR 覆盖。** 仅接受 RC18 的 CAMP ccRCC2/3 与 RC20 的 ccRCC4 对同名条目提供一致的标识并链接到固定 Human-GEM parent。可用 GPR 至少需两个 direct genes。各查询表头有 84、71、242、242 个满足此条件。CPTAC 两轨是作者 harmonized 名称加 RC 标识的跨队列映射，尚未单独证明 CPTAC 原 assay 化合物身份。全部与映射子集分别评分。 [先验覆盖凭证](chemistry-coverage.json)
- **已见历史。** v3/v4 的四队列旧评估及 RC18 作者脚本复现已公开。v1.2 拟合/上游原登记未发现精确供体命中。本轮只能提供两套不同口径的历史基准再现。更严格的泛化证据需要未曝光队列。 [历史结果与 RC18 全标本复跑](../../metabolic_v3_benchmark.md)
- **GAZE。** 两个官方 checkpoint 均已对 RC18 144 条和 RC20 76 条 RNA 生成并封存预测，均有 1,438 个有限图输出。正式计分冻结 author assessment 的 324 个唯一映射图节点，joint holdout 使用作者 20 节点。单列 cohort-only 与 cohort-plus-targets。 [密封预测凭证](gaze-blinded-receipt.json) · [作者发布](https://github.com/nrclaudio/gaze-reproducibility/releases/tag/v2026.11.11)

本轮所有 UnitedMet 拟合都整块屏蔽当前查询队列的代谢组。作者发布脚本保留查询独有代谢信号的分支未执行。GPR v3 搜索暂停。
