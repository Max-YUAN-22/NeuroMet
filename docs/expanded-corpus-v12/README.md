# MetaCOMPASS Expanded Corpus v1.2

v1.2 聚焦直接代谢监督。本版冻结开放核心和内部学术语料，保留 v1.1 RNA、标签、训练分区及附件的原始版本。新增训练监督来自 ETH CCL180。AML 骨髓脂质配对保留在语料中，其样本支持度不足以成为独立模型训练面板。BRCA1 微阵列与 Ortmayr 交换速率各走具备独立数据合同的训练／开发轨。

## 代谢样本规模

| 直接代谢及脂质监督 | v1.1 | v1.2 开放核心 | v1.2 学术版 |
| --- | ---: | ---: | ---: |
| 有测量的独立供体 | 441 | 480 | 486 |
| 有测量的 RNA profiles | 445 | 484 | 490 |
| Fitting RNA profiles | 294 | 318 | 323 |
| 有 RNA、蛋白丰度和代谢测量的共同供体 | 121 | 156 | 160 |
| 代谢物／脂质面板 | 7／2 | 8／4 | 8／4 |
| 原始有限监督值 | 814,034 | 881,341 | 892,195 |
| 拟合分区有限监督值 | 510,226 | 551,479 | 560,524 |

开放核心新增 **39 位原先没有代谢标签的供体和 67,307 个有限观测**。39 位中，36 位来自 ETH，3 位来自 AML。ETH 有 22 条拟合 profiles 和 39,798 个拟合观测。AML 的 2 条拟合 profiles 和 1,455 个拟合观测保留待扩样，现行每靶点至少 8 条训练观测的门槛会跳过该面板。上表是冻结分区计数，包含这两条 AML profiles。

以具备唯一 Human-GEM 实体映射的旧靶点计算，已验证、去隔室重复的物质为 315。以原作者高置信名称计算，审计另得到 275 个规范化字面名称。两套数字有交集。6 个旧 SKCM MS 面板中可明确标为未知的未鉴定特征计入合计 3,616；另外 5,205 个面板内靶点尚无可验证的单一化合物身份或明确未知标记。ETH 新增的 1,809 个 FIA 离子只有推定的精确质量注释，AML 新增脂质按原报告的鉴定层级保留。分子名、脂质总组成、m/z 峰及代谢功能读数使用各自的统计口径。 [开放核心](release_core.json) · [学术版](release_academic.json)

## 把已核实的测量纳入训练

- **CCLE Metabolomics** 从作者 `1-raw data` 读出 928 × 225 表中的 189,615 个有限值，19,185 个原始空格继续缺失。原作者方法及工作簿给出 136 个极性代谢终点和 89 个脂质终点。Broad 公开的 clean 表用于确认身份与顺序，和原始峰面积的数值尺度不同。旧 727 条已配对记录中恢复 663 条，另找到 17 条新配对。总计 680 条、667 位供体、140,074 个值，其中 5 条使用可核对的 Sanger RNA。剩余 248 条因保护名单、Cellosaurus 身份、交叉映射或无合格 RNA 排除。当前 404 条可拟合候选已打包，训练复用仍缺书面许可。Broad 官方目录和原出版方分别核对后，适用条款缺口仍在。 [原论文及工作簿](https://www.nature.com/articles/s41591-019-0404-8) · [Broad 发布目录](https://sites.broadinstitute.org/ccle/datasets) · [Broad 原始许可答复](https://forum.depmap.org/t/ccle-terms-and-conditions/1372) · [配对流失漏斗](cell_metabolite_funnels.json)
- **Cherkaoui CCL180** 找到独立的 ETH Research Collection 数据级 CC BY 4.0 发布。下载的 mzTab 成员经 ZIP CRC、解压长度及 SHA-256 核验；整个 ZIP 的第二个成员仍受限流。1,153 个采集号、冻存样本／培养标识和 1,809 个 m/z 用于与作者 QC 表逐一对账。497 个通过身份与 RNA 保留检查的注射中，280 个属于相同的原作者 Medium1 并满足两次以上独立培养，学术版在培养内和样本层各取实测中位数。核心版限定 DepMap RNA，保留 244 个注射和 122 个培养，形成 36 条配对；学术版增加 6 条 CMP RNA。峰强度由 ETH 的 MS1 最大强度直接产生，原代码仓库的归一化值仅用于前序身份审计。 [作者 ETH 数据发布](https://doi.org/10.3929/ethz-b-000511784) · [原研究](https://doi.org/10.15252/msb.202211033)
- **AML PDC000561/562** 将作者 Table 6 的 105 条 case–parent specimen–aliquot 对应关系与 PDC 和 GDC 交叉校验。99/101 个 HILIC/RP 列能映射到标本，只有 3 位供体的开放 RNA 和代谢检测有同一骨髓标本证据。两种脂质模式保留 1,279 和 904 个正峰强度，通过 PDC 的独立观测掩码交叉核对。HILIC/RP 共 7,350 个有限条目仍留审计，来源处理包含队列级校正、潜在插补。 [原研究](https://doi.org/10.1038/s43018-026-01175-6) · [PDC 脂质研究](https://pdc.cancer.gov/pdc/study/PDC000562)
- **STAD 和 non-ccRCC** 胃癌 160 条精确 RNA 配对及 60,895 个 LinkedOmics 代谢观测已本地冻结为待许可矩阵。已核查 LinkedOmics 项目条目和下载许可标志、论文 Data Availability、开放 PDC 文件目录、原作者补充数据。PDC 的该版本只有原始光谱及补充资料，未找到受明确条款约束的定量矩阵。若要进入训练，应由作者或原平台书面确认。non-ccRCC 保留 21 profile／17 donor／5,439 个原始峰面积及 12 条既有留出配对，未找到可立即增加的独立标本。 [胃癌原文](https://doi.org/10.1016/j.xcrm.2026.102756) · [LinkedOmics](https://www.linkedomics.org/data_download/CPTAC-GC/) · [non-ccRCC](https://pdc.cancer.gov/pdc/study/PDC000544)

## CAMP、UnitedMet 和功能任务

逐项核验 15 个 CAMP 研究和 4 个 UnitedMet 参考队列，复核 1,329 条候选样本配对和 220 条完全重复关系。19 项队列逐列记录历史登记、真实训练、开发选择、可见外部评分、重复数据和当前保留状态。利用 GEO 重新确认 BRCA1 的参与者 ID，得到 108 条原生 Affymetrix RMA 表达及 63 位供体，其中 47 条邻近正常样本和 10,431 个实测代谢值在 v5/v6 原开发中未使用。按供体分组的微阵列 Ridge 拟合 78 profiles／46 donors，开发 30 profiles／17 donors，357 个可评分代谢物的中位 Spearman 为 0.407，组织均值基线为 0.247。它属于历史开发轨，RNA 数值保留原始 RMA 尺度。GBM 和 UnitedMet 全部历史测试案例维持原保护；新增 189 个可解析的保留供体哈希与父分区无冲突。 [队列流失和历史用法](camp_unitedmet_coverage.tsv) · [CAMP 固定发布](https://zenodo.org/records/7874228) · [UnitedMet](https://doi.org/10.1038/s43018-025-00943-0)

| 功能轨 | 实际样本与处理 | 用途 |
| --- | --- | --- |
| Ortmayr 原生交换速率 | 21 位已配对供体，42 条葡萄糖摄取／乳酸分泌读数。撤回来源的跨细胞系体积校正，保留三次培养拟合的每细胞速率 | 独立训练接口。旧外部行和历史保留行排除 |
| Jain CORE | 已配对 10 个细胞系和 20 个交换终点，共 200 个速率。原始论文观测 219 个通道，报告检出 140 个 | 跨测量正交依据。原始 219 通道矩阵仍待获取 |
| NCI DTP Metabolon | NCI 原始导出 58 × 352，38 条 RNA 配对。原作者表含最低值替代，公开技术重复可用于敏感性检查 | 待实测掩码，保留矩阵并禁用拟合 |
| Ortmayr 胞内组 | 39 组配对，83,262 个全队列拟合的离子丰度估计 | 共享估计参数的正交审计 |
| Chen NSCLC | 73 条 RNA 配对、72 位供体、6,808 个同位素分布观测，全部与历史肺癌保留集重叠 | 保留为独立于拟合的功能测量 |
| Rossiter HPLM | 同一 K562 来源的四个 RNA 库和 50,343 个营养环境相关依赖值 | 既有保留供体的正交数据，不进入拟合 |
| Bezwada、Scott | 按原 SHA-256 复制既有临床同位素验证包 | 继续锁定。MFA 通量尚无新增已验证的配对拟合集 |
| FUSCC Luminal | 原始 OMIX 子集标注为 94 条 HR+/HER2− 和 330 条泛乳癌 MS 资源 | 官方受控访问。加入前需获取审批及样本对照表 |

[Ortmayr 原研究](https://doi.org/10.1038/s41467-019-09695-9) · [Jain CORE](https://doi.org/10.1126/science.1218595) · [NCI DTP 发布](https://dtp.cancer.gov/discovery_development/nci-60/) · [Chen NSCLC](https://doi.org/10.1016/j.molcel.2019.08.028) · [Rossiter](https://doi.org/10.1016/j.cmet.2021.02.005) · [FUSCC OMIX](https://ngdc.cncb.ac.cn/omix/release/OMIX004302)

筛查父版 292 条资源，其中 87 条进入直接代谢相关范围，30 条的准入决策依据本轮可查证材料更新。其余条目保留原证据及状态。 [全量范围筛查](scope_review.csv) · [准入决策](admission_decisions.json)

## 模型选择及消融

主要得分固定为各面板先算 measured-target Spearman，再按任务聚合的 70% 代谢物与 30% 脂质得分。并行记录单任务及总体排行榜。总体比较要求共同多组学开发面板覆盖，只在覆盖全集的 E/F 比较中报告。A–F 固定相同 donor split、9 个共同代谢开发面板、目标种子、宽度、训练预算、每面板的诊断 RNA 数和标签定义。各组实际接触的 profile 和有限标注明细单独保留。F 只使用绑定本版划分的新 Tahoe 合同。 [固定消融入口](../../scripts/v12_aux_ablation.sh) · [验证与结果](validation.json)

本地 A–F 各执行 28 个学生更新，F 另执行两步扰动初始化。代谢曝光随辅助任务加入而变化，必须结合实际代谢 RNA 和标签曝光阅读。正式 BulkFormer/GPU 多随机种子实验尚未运行，大规模 HPO 继续暂停。开放核心全部 202 个文件和学术版全部 224 个文件通过指纹核验，145 项测试通过。冻结的数据矩阵、个体身份映射、审计包和模型权重保留在私有工作区。 [复建命令](rebuild.md)
