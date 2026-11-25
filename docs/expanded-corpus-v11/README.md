# MetaCOMPASS Expanded Corpus v1.1

v1.1 冻结开放核心和内部学术两版。开放核心比 v1.0 增加 **7,267 位独立供体、7,578 条 RNA profiles 和 4,787 条 fitting profiles**。拟合供体增加 4,576 位。旧语料的 31 个监督面板在同一 RNA 顺序和 donor split 下通过原始标签逐值校验。内外层开发与保留供体的身份检查均在构建时执行。 [开放核心摘要](release_core.json) · [内部学术版摘要](release_academic.json)

## 版本比较

| 语料 | RNA profiles | 独立供体 | Fitting profiles | 监督面板 |
| --- | ---: | ---: | ---: | ---: |
| PR #23 固定参考 | 3,231 | 3,222 | 2,414 | 23 |
| v1.0 开放核心 | 3,374 | 3,355 | 2,004 | 31 |
| v1.1 开放核心 | 10,952 | 10,622 | 6,791 | 39 |
| v1.1 内部学术版 | 11,125 | 10,783 | 6,907 | 45 |

表中 v1.1 拟合 RNA 数来自冻结分区。按监督训练入口的有效标签、目标支持度与面板限制统计，开放核心实际可采样 6,754 条，学术版 6,876 条。新增的四条 non-ccRCC 蛋白记录以及学术版三条 PRISM RNA 配对只有审计级用途，达不到独立面板的最少拟合目标支持度。 [采样审计](validation.json)

### 开放核心新增测量

| 任务 | 有限实测值 | 拟合分区有限值 |
| --- | ---: | ---: |
| 抗体 RPPA 信号 | 1,320,756 | 834,596 |
| 蛋白丰度 | 1,503,034 | 942,070 |
| 磷酸化位点 | 4,003,496 | 2,547,687 |
| 代谢物原始峰面积 | 5,439 | 5,439 |
| 患者来源 ex vivo 单药 AUC | 53,561 | 32,812 |

这些数字包含低支持面板的实际观测值。学术版额外保留 608,463 个 ProCan 蛋白观测和 20,041 个 PRISM 标签。PRISM 的三条恢复记录达到源数据配对要求，独立训练面板仍待更多供体。新增 CRISPR 功能数据来自下节的转录响应轨。 [逐面板和分区统计](release_academic.json)

## TCGA RPPA

GDC PanCanAtlas 与 UCSC Toil RNA 初始配对 6,885 条、6,852 位供体，与 v1.0 有 195 位病例级交集。排除八位受保护供体后，6,831 条达到 RNA 和蛋白上游同 vial 证据，包含 13 条同 portion。等价性证据止于 vial 或 portion。弱配对轨 46 条，其中 4 条为跨 vial，42 条 RNA vial 候选存在歧义。两轨合计新增 6,649 位独立供体。拟合分区分轨为 4,320 条和 26 条。主比较固定使用同 vial；弱配对单列，平衡训练配置给予约 1% 的 RPPA 采样权重。 [GDC 样本条码](https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/) · [RNA aliquot 索引](https://github.com/jvivian/ipython_notebooks/blob/master/tcga_rnaseq_analysis/unaligned.tsv)

PanCanAtlas 信号沿用发布方的抗体级处理和跨批校准，开展数据内部比较时保留该归一化背景。官方单标本 GDC 文件与 PanCanAtlas 同名的 180 个抗体中，示例文件的原始值与发布矩阵存在全列差异。TCPA RPPA500 的 7,828 × 447 文件作为单独核查来源。三套尺度分别归档，训练使用 PanCanAtlas 标定。Toil 的 `log2(TPM+0.001)` 先恢复 TPM，再转换到固定 `log2(TPM+1)`，结构缺失保留。198 个名义抗体终点中有 73 个得到直接基因锚点。 [GDC RPPA 流水线](https://docs.gdc.cancer.gov/Data/Bioinformatics_Pipelines/RPPA_intro/) · [TCPA 发布方](https://bioinformatics.mdanderson.org/public-software/tcpa/) · [Toil 口径](https://github.com/ucscXena/cohortMetaData/blob/master/hub_toil.xenahubs.net/info.mdown)

## 新增临床与扰动背景

- **BeatAML2** 由作者的样本表、收录且拟合收敛的单药曲线和 GDC RNA aliquot 严格相交，520 条 RNA 全部通过官方 MD5 核验，覆盖 479 位 AML 供体，321 条进入拟合分区。 [BeatAML2 v3.0 归档](https://github.com/biodev/beataml2.0_data/tree/v3.0)
- **CPTAC** 胃癌的 160 条真实 RNA 配对覆盖 139 位新增供体，蛋白和磷酸化共享 RNA profile 标识。PDC000544 的原始峰面积增加 21 条拟合配对，涉及 17 位现有 non-ccRCC 供体。既有 GBM、ccRCC 和外部 transfer 划分保留。 [胃癌蛋白](https://pdc.cancer.gov/pdc/study/PDC000614) · [胃癌磷酸化](https://pdc.cancer.gov/pdc/study/PDC000615) · [non-ccRCC 代谢组](https://pdc.cancer.gov/pdc/study/PDC000544)
- **原代 CD4** 从作者 arrayed 验证释放中实际聚合 342 个条件，245 个可拟合，覆盖 11 位源内供体、28 个靶点及六种设计背景。按同一供体、实验背景及非靶向对照匹配。CZI 的大规模 pooled cohort 有独立发布与处理要求。 [原文](https://doi.org/10.1016/j.cell.2026.08.002) · [GEO 矩阵](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314342) · [CZI 发布](https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq)
- **GPSAdb** 校验 20 个官方 counts ZIP 中的 19 个，产出 4,443 个条件，其中 1,532 个可拟合，覆盖 393 个规范化细胞供体。纳入 821 个原始来源标为 ENCODE 的条件。每项比较须至少有两个处理和两个作者对照样本。同一原始对照的重叠基因 counts 必须一致，按各比较的实际基因覆盖进行归一化。两版语料的已知下游留出供体与 GPSAdb 拟合供体零交集，并使用与 Replogle 一致的全局遗传靶点划分。 [Zenodo 固定 release](https://doi.org/10.5281/zenodo.23585244) · [最终扰动统计](perturbation_summary.json)
- **Parse PBMC** 学术版实际下载并核验 120 个作者发布的 pseudobulk ZIP 成员。过滤一条计数分母不一致和真正对照或细胞量不足的记录后，得到 1,210 个同 donor、同 cell type、PBS 对照的刺激条件，672 个可拟合，覆盖 12 位源内供体、12 种细胞背景与九种刺激。 [发布及 CC BY-NC 条款](https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/)
- **Tahoe 14 plates** 历史配对 64,018 条原样保留。30,091 到 15,655 的变化可全量追溯至新增受保护的 12 个细胞系，共 14,436 条从拟合进入留出，0 条反向移动。13–14 号板额外从响应基因筛选中隔离；表型条件划分保持原有细胞系规则。对两种 v1.1 监督语料分别重绑后，仍是 15,655 个拟合条件。 [划分差异](tahoe_split_audit.json) · [发布者伪 bulk](https://huggingface.co/datasets/tahoebio/tahoe-de-rhaister)

新增扰动合计开放版 **4,785 个条件、1,777 个可拟合**，学术版 **5,995 个条件、2,449 个可拟合**。条件由各研究设计界定，供体与细胞背景另外计数。 [扰动训练矩阵统计](perturbation_summary.json)

## 尚待准入的高价值资源

| 资源 | 已实际核实或处理 | 当前约束 |
| --- | --- | --- |
| STAD PDC000621 | 160 条本地 GDC RNA、60,895 个作者代谢观测 | LinkedOmics 矩阵适用训练条款仍待确认 |
| CPTAC AML | 两个矩阵为 91 和 96 个病例，GDC 开放 RNA 病例交集为 77 和 83 | 病例编码无法判定 marrow/blood specimen 对应，已确认 specimen-level 配对为 0 |
| Novartis PDXE | 原始出版商 workbook，178 个 exact-model RNA–药效配对，2,577 个单药体内实测反应，五类疾病背景 | 矩阵训练许可与参与患者到 PDX model 的跨研究别名待确认 |
| Arc PIE / Nadig | 1,253 条 HepG2、1,439 条 Jurkat fold changes，条件索引与对照均值 SHA-256 通过 | tested mask 和数据文件级许可待确认，衍生数据隔离 |
| X-Atlas | Orion 已下载基因元数据和两个 Parquet 分片片段，作者将发布标为 CC BY-NC-SA。Pisces 固定版本只有 release card、许可和属性 | Orion 待完整非靶向对照匹配。Pisces 矩阵发布待核对 |
| PerturbAtlas | 实际读取作者下载应用和 API 元数据 | 未核完可下载的人类 count/control 固定版及与 GPSAdb 的交集 |
| sci-Plex | sci-Plex3 原始 4,992 条 well design；sci-Plex2 原始计数逐细胞核对，165 条真实零剂量匹配放入本地审计包 | sci-Plex3 全表达矩阵尚未完成，A549 审计包仍待范围和别名审核 |
| DRUG-seq | 核对 Novartis GSE120222 文件入口；复核 GSE214965 12,738 × 160 正式矩阵中的两批次、两时点、八个 DMSO 列 | 原始设计与药物、时间及对照条件还需冻结 |
| Open TG-GATEs | 原始档案含 2,610 条 human array 属性 | 微阵列探针映射与跨研究控制比较待完成，遵循档案附加许可 |
| PDO | 已登记临床候选和访问入口 | 公开可用 RNA–药效原始矩阵和患者匹配仍待核实 |
| 历史 CCLE、Cherkaoui | 核对 Broad 相关版本和 MassIVE 发布范围，保留未插补恢复候选 | CC0 生效资源是原始 spectra/metadata。用于训练的指定处理矩阵仍需核清许可和真实观测 mask |

准入账本覆盖 292 条资源，33 条记录本轮有新增证据。每条保留原始研究来源以及准入、隔离、重复和访问状态。 [完整覆盖账本](coverage_ledger.csv) · [追踪条款与尝试](admission_decisions.json)

## 训练接口和公平比较

- 七个任务各抽到 200 批。开放版 SKCM phosphosite 为 58/1,400 批。每批每位供体一次，1,400 批内重复供体为零。目标从批内有实测标签的终点抽取。Point loss 按供体平均，rank loss 按每个有支持目标平均。Teacher 能在同一分区内汇合同一供体的多个面板。 [平衡配置](../../configs/expanded-corpus-v11-balanced.json)
- PR #23 的原始 23 面板结果继续作为历史参考。由于两项历史 CCLE 监督仍隔离，公平扩容对照锁定其余 21 面板、v1.0 donor split 和同一标签处理。v1.0 与 v1.1 另有完整 31 个共同面板，29 个达到 Ridge 评分样本条件的面板逐项完全复现。新增任务的 Ridge 走各自训练分区和目标面板；弱 RPPA 的可评分开发支持不足。 [23 面板共同范围](panel_scope_harmonized_v8.json) · [v1.0 共同面板](panel_scope_v1_common.json) · [Ridge 与接口验证](validation.json)
- 最终目录用 Direct、JEPA、Tahoe 初始化 JEPA 各完成 14 个本地训练更新。该规模用于接口检验。正式全量 BulkFormer 学习曲线与数据扩容收益待后续固定配置实验。大规模 HPO 继续暂停。 [复建与验证命令](rebuild.md)
