# MetaCOMPASS 扩容语料 v1

本发布建立核心训练语料、学术用途训练语料和外部功能验证材料。训练入口沿用 v8 的 prepared 与 assays 格式。PR #23 的 23-panel 结果继续作为旧数据规模参照。旧数据的大规模 HPO 保持暂停。

[覆盖清单 CSV](Dataset_Manifest_v4.csv) · [覆盖清单 JSON](Dataset_Manifest_v4.json) · [语料摘要及验证回执](release_summary.json) · [构建说明](rebuild.md)

## 实际纳入的数据

- **SKCM 多组学**。104 位供体的 GDC RNA 逐文件核对官方 MD5，按唯一病例及生物样本键连接原作者定量表。纳入四块代谢丰度、两块脂质丰度、一块 DIA 蛋白丰度和一块 TMT 磷酸化丰度。各色谱、极性、测量端点有独立面板。代谢与脂质使用校正前工作簿，蛋白和磷酸化使用明确未插补表。[SKCM 论文](https://doi.org/10.1158/2159-8290.CD-26-0302) · [PDC RP](https://pdc.cancer.gov/pdc/study/PDC000739) · [PDC HILIC](https://pdc.cancer.gov/pdc/study/PDC000740) · [PDC lipidome](https://pdc.cancer.gov/pdc/study/PDC000741) · [PDC DIA](https://pdc.cancer.gov/pdc/study/PDC000742) · [PDC phospho](https://pdc.cancer.gov/pdc/study/PDC000733)
- **细胞系监督**。恢复 15 条 ProCan、35 条 PRISM 配对及 150,131 个有限实测值。扣除两端点共享和已登记 RNA 后，共增加 29 位细胞系供体。用 Cellosaurus、ACH、SIDM 和既有供体分区核对。26Q3 门户返回验证页，核实采用已登记的 24Q2 文件。[DepMap](https://depmap.org/portal/data_page/) · [Cellosaurus](https://www.cellosaurus.org/) · [ProCan](https://figshare.com/articles/dataset/ProCan-DepMapSanger/19270670)
- **GDSC 学术轨**。GDSC1 和 GDSC2 分别有 539、540 位 RNA 配对的细胞系供体。两个版本各保留 AUC 和 ln(IC50) 面板，共 646,184 个端点值。同一细胞系可参加两个屏幕。Sanger 使用条款允许内部研究，学术扩展使用独立本地目录。[数据说明](https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/) · [Sanger 使用条款](https://depmap.sanger.ac.uk/documentation/data-usage-policy/)

## 来源审计和重复核对

清单保留 Quick 的 193 条输入，再分别解析 Gemini 两轮的 62、10 条编码表格行及 29、11 条 JSON 记录，并索引正文的 DOI、accession 和资料出处。Gemini 第二轮正文和 JSON 的 FUN 编号含义不同，两者单独解析。CAMP 原始子研究、UnitedMet 四队列、CPTAC 研究、GDSC 版本和 Replogle 条件背景分开登记。公开版清单保留出处及审计状态，私有版同时保留附件原文证据索引。

A4 表示已有源矩阵或实验记录，并具备所列身份层级的匹配证据。A5 表示通过对应训练轨准入，含专用扰动训练。源内记录、独立供体和实测值分别计数。未明确实测的插补值、计算通量和发布预估不计入新增训练量。

- **UnitedMet 与 CAMP**。核实 341 和 988 个源内配对标本，220 对重复。1,329 条源内记录已登记于 v3。RC20 的一条样本在联合发布与原作者工作簿间有不同 RNA specimen 归属。CAMP 七项微阵列保持原尺度。四项上游处理状态不完整的队列保留源值，无法证明直接检测的格位保持屏蔽。[UnitedMet Zenodo](https://zenodo.org/records/11286535) · [CAMP Zenodo](https://zenodo.org/records/7874228) · [RC18/RC20 作者映射](https://zenodo.org/records/8071888)
- **CPTAC**。13 个指定代谢或脂质 PDC studies 均实际调用 GraphQL 核实。共解析 17 块作者端定量面板，另接通上述两块 SKCM 蛋白与 PTM 定量面板。GDC 查询得到 765 个开放定量文件，其中 753 个可唯一定位到 specimen。ccRCC discovery/validation 的旧语料重叠、GBM 留出保护、AML 的病例级对应及胃癌 LinkedOmics 条款限制其他队列的拟合使用。[PDC](https://pdc.cancer.gov/pdc/) · [GDC 政策](https://gdc.cancer.gov/about-gdc/gdc-policies)
- **历史标签**。旧 CCLE 丰度板使用插补数据，扩容训练入口移除该板。原作者预插补表核实 189,615 个峰区，矩阵许可仍待审查。旧 CCLE TMT 从扩容入口隔离，等待其发布矩阵许可核验。旧版本的两块面板及结果保留。FUSCC 的预留脂质端点继续隔离。[CCLE 代谢组论文](https://doi.org/10.1038/s41591-019-0404-8) · [CCLE TMT 作者发布](https://gygi.hms.harvard.edu/publications.html)

## 独立功能资料

| 资源 | 配对结果 | 数据边界 |
| --- | --- | --- |
| Bezwada | 123 条 GEO RNA。葡萄糖示踪连到 50 位供体、81 个供体—组织组，240 个示踪列及 15,141 个数值 | 分样身份待核。原生 log2 CPM 与同位素分数。乙酸和谷氨酰胺表尚无对应 RNA。 |
| Scott | 3 位 RNA 供体连到 6 条肿瘤区记录，1,317 个 M+n 百分比 | RNA 亚区标记缺失，按供体和来源区域保存。 |
| Willemsen | 1 个小肠类器官背景，7 个条件各 2 条记录。14 条 GEO 与 RNA counts 精确配对 | 同溶剂车辆与共测代谢矩阵未核实。 |
| NCI-60 CORE | Robinson 格式子集有 11 株 RNA 配对，20 个通道、220 个有限交换率 | 原论文 219 通道完整表及培养代次同源性待核。 |
| Ortmayr | 原作者定量表有 54 株，现有 RNA 子集实际配对 9 株 | 2,181 项基于实测峰信号的相对丰度估计与另列的葡萄糖/乳酸交换率。 |
| TCGA RPPA | 7,790 个唯一病例—组织类型键，其中 6,885 个连接到本地 Xena RNA，涉及 6,852 位供体 | 198 个抗体端点，1,322,284 个有限值。来源批次校正和分样匹配尚待复核，8 条受保护病例记录单列。 |

[Bezwada](https://www.nature.com/articles/s41586-024-07812-3) · [Scott](https://www.nature.com/articles/s41586-025-09460-7) · [Willemsen GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273646) · [Jain CORE](https://doi.org/10.1126/science.1218595) · [Ortmayr](https://doi.org/10.1038/s41467-019-09695-9) · [TCGA RPPA](https://gdc.cancer.gov/about-data/publications/pancanatlas)

SXO 的 ST004507 代谢端和 GSE312748 RNA 来自不同材料，示踪使用 ¹⁵N 谷氨酰胺。Courtney 和 Faubert 已定位到人类术中示踪原文，同标本 RNA 与既有示踪队列的重叠仍待确证。Rossiter 的 GSE164693 有四条 K562 培养基 RNA 样本。Rossiter、Jain 全表和 Chen 的补充矩阵请求返回验证 HTML，当前矩阵配对仍未完成。[SXO](https://doi.org/10.1093/neuonc/noaf248) · [Courtney](https://doi.org/10.1016/j.cmet.2018.07.020) · [Faubert](https://doi.org/10.1016/j.cell.2017.09.019) · [Rossiter GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164693) · [Chen](https://doi.org/10.1016/j.molcel.2019.08.028)

## 保护集与尺度

- 旧语料恢复 3,231 条 RNA 和 3,222 位供体的身份。CAMP GBM 与 PDC000204 有 74 位供体交集，其中 53 位曾在旧 fitting 中。扩容版屏蔽这 74 位的拟合和开发标签。已登记受保护供体与扩容 fitting 的交集为零，以核实到的病例及细胞系别名为限。BulkFormer 外部预训练仍缺公开样本级清单。
- 官方 BulkFormer 有 19,973 个位置，checkpoint 为 latest-20261106-epoch20-update148300。v8 保留 19,062 位存储顺序。GDC TPM 明确转为 log2(TPM+1)，DepMap 已是该尺度。BulkFormer 入口乘 ln(2)。PAR-Y 标识单独对齐。计数、logCPM、微阵列及结构性缺失保留各自语义。拟合统计量只用训练分区。
- Tahoe 保留 14 板、64,018 个同细胞系同板 DMSO 配对条件及 687 个车辆背景。扩容下游隔离后有 15,655 条拟合、48,363 条留出。另给出 13–14 板留出索引，响应面板从其余板拟合。分组粒度为作者发布的车辆组和板，逐井重复标识仍缺。
- Replogle K562 保留 1,972 个条件。RPE1 增加 2,259 个匹配对照的条件，1,785 个拟合靶点、474 个留出靶点。两者共享 Ensembl 靶点划分，拟合与留出靶点交集为零。RPE1 已通过独立扰动入口验证，正式跨任务迁移仍需处理细胞系衍生株家系和下游留出。[Tahoe 官方发布](https://huggingface.co/datasets/tahoebio/Tahoe-100M) · [Replogle 作者发布](https://doi.org/10.25452/figshare.plus.20029387)

## 复现与尚未完成的资源

私有目录包括 prepared、assays、sparse、perturbation、registry、evidence、供体划分、RNA 位掩码和 fingerprint。data_inventory.json 逐面板给出样本、独立供体、真实标签覆盖及分区。每个有效数值均有独立 mask，原始缺失保留。

Quick 原包保持原样。在临时副本修复离线脚本加载路径后 8 项测试通过，compileall 与 Bash 语法检查通过。旧下载器的断点范围和缓存身份需额外核验，未执行全包自动下载。实际调用了 PDC GraphQL、GDC、DepMap/CMP、Zenodo、GEO 及 Hugging Face 官方端点。

覆盖清单保留尚未获得 A4/A5 的资源。主要缺口包括其他实体瘤新队列、NCI-60 完整 CORE 和 Metabolon 源矩阵、更多扰动背景以及外部队列的样本级暴露核查。固定语料后，再进行正式扩容实验。
