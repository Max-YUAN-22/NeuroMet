# MetaCOMPASS · HSCI4012 小组项目

**最新升级（Nextgen · RankNet + DeepKernel-MetaRidge v2）**：在小组原项目与补充实验的基础上，新增面向 $p \gg n$ 场景的 `RankNet` 与自适应核融合旗舰模型 `DeepKernel-MetaRidge v2`，并完成五大公开基准测试（四中心肾癌 ccRCC & GAZE、SICC A100 150M BulkFormer 消融、多癌种 v1.2 公平审计、CMUH 肝癌配对脂质组、Washington → Sydney 外部盲测与 829,440 次精确置换去混杂），所有预测均经 SHA-256 锁定。[一键复现与完整说明](SUBMISSION_README.md) · [详细实验记录](docs/nextgen-upgrade/PROGRESS.md) · [最终 4 页报告 PDF](course-submission/report/HSCI4012_MetaCOMPASS_Report.pdf) · [汇报 PPTX（待继续细化架构/参数页）](course-submission/presentation/HSCI4012_MetaCOMPASS_Presentation.pptx) · [论文级主图](course-submission/figures/)

**此前补充实验**：在队友完成三种模型的课程基准后，我们检验了一个问题：在原始 RNA 预测之外，冻结的 BulkFormer 表征还能带来多少增益？[补充实验总览、图和数据](extensions/metaridge-kernel/README.md) · [队友主仓库的补充实验 PR #27](https://github.com/Jerrist00741/MetaCOMPASS/pull/27)

| 研究阶段 | 内容 | 结果 |
| --- | --- | --- |
| **Nextgen 升级版（最新）** | `RankNet`（五种子）+ `DeepKernel-MetaRidge v2`，覆盖 ccRCC/GAZE、A100 150M BulkFormer、v1.2、CMUH 肝癌 HCC 与 Sydney 心脏盲测 | 肾癌四中心两协议 **8/8** 胜过 Ridge（`+0.0102*` / `+0.0214*`）、60.7% 靶点胜过 UnitedMet、**2.1×** 于 150M BulkFormer；CMUH 肝癌 **6/6** 轨领先（Joint Adj. `+0.0388*`）；Sydney 负离子盲测 **`+0.1021*`**（12/14 提升）且组内真实生物信号放大 **4.3–10.7×**。 |
| 小组原项目 · PR #26 | ProgramHub、Raw RNA Ridge、两个版本的 MetaRidge；UnitedMet 和 GAZE 基准 | RNA-only MetaRidge 在 GAZE 的一项供体已解析比较中提高了平均相关系数 0.02269。 |
| 新增对照实验 | 统一 Ridge 惩罚和核尺度，做模拟、CAMP 乳腺队列及华盛顿队列内比较 | 模拟能检出人为植入的信号；CAMP 和华盛顿的主要比较区间均跨零。 |
| 新增外部验证与诊断 | 用华盛顿 28 位供体训练，在悉尼 16 位独立供体上评分，再检查旧版模型与年龄、性别分组 | 最新模型在两个面板都选中了零辅助权重，每条预测都与 Ridge 相同。 |

## 按需阅读

- **最新最终提交包（Nextgen + 报告 + PPT + 主图）** · [Written Report PDF](course-submission/report/HSCI4012_MetaCOMPASS_Report.pdf) · [LaTeX 源码](course-submission/report/HSCI4012_MetaCOMPASS_Report.tex) · [PowerPoint（高信息密度组会风）](course-submission/presentation/HSCI4012_MetaCOMPASS_Presentation.pptx) · [四张顶刊级多面板主图](course-submission/figures/) · [一键复现说明](SUBMISSION_README.md)
- **原版三讲者汇报存档** · 15 分钟英文汇报，含逐页讲稿和 7 页答辩备用材料。[PowerPoint](course-presentation/MetaCOMPASS-HSCI4012-Three-Speakers.pptx) · [PDF](course-presentation/MetaCOMPASS-HSCI4012-Three-Speakers.pdf)
- **查原来的课程实验** · 模型结构、训练、消融和肾癌基准。[课程结果](course_benchmark/RESULTS.md) · [ProgramHub 诊断](programhub_diagnosis/programhub_diagnosis.md)
- **复核新增实验** · 查看供体分组、共同靶点和配对区间，或从 PR #26 单独复跑研究代码。[补充实验](extensions/metaridge-kernel/) · [详细实验记录](docs/metabolic-performance-results/kernel-complementarity/README.md)

[项目原说明与安装方法](PROJECT-OVERVIEW.md) · [私有副本来源](IMPORT-PROVENANCE.md) · [队友的 PR #26](https://github.com/Jerrist00741/MetaCOMPASS/pull/26)
