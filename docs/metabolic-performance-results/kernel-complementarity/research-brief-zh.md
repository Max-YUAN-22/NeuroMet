# MetaRidge 核互补性研究报告

**当前结论**　已用 28 位华盛顿左心室供体训练模型，在 16 位独立的悉尼供体上完成实测代谢组评分。两项检测的训练内折都选择零 BulkFormer 权重，核融合的预测与 Ridge 完全一致。正离子主分析相对最强 RNA 对照的 ΔSpearman 为 **+0.0133**，95% 配对供体区间为 **[−0.0204, +0.0452]**，未达到预先设定的增益和精度标准。华盛顿队列内留供体比较、CAMP 和 PR #26 归档同样未确认稳定增益。 [华盛顿 RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029) · [悉尼原始研究](https://doi.org/10.1111/acel.70219) · [悉尼检测数据](https://doi.org/10.21228/M8N42X) · [PR #26 原始归档](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/metabolic-performance-results/round2/nested-bulkformer.json)

## 本机已验证原版 BulkFormer

已下载并校验 PR #26 使用的 BulkFormer-Latest 最终权重。发布清单和实际模型均指向第 20 轮、第 148,300 步，权重 SHA-256 与 PR #26 归档一致。发布包另附的训练配置显示第 19 轮、第 140,885 步。模型身份以发布清单和权重内元数据为准。训练配置给出了训练样本总数，样本级预训练清单仍缺失。 [上游固定发布清单](https://github.com/KangBoming/BulkFormer/blob/cec8b90587691341f44e9ac6b46ce18c82c60bcd/src/bulkformer/manifests/latest.json)

上游第 19 轮的历史说明公开了预处理后的 719,174 份 RNA 来源。ARCHS4 有 668,208 份，DiSignAtlas 有 3,899 份，GDC 有 27,279 份，GTEx 有 19,788 份。第 19 和第 20 轮发布清单引用的训练配置逐字节相同。按第 19 轮记录的 7,348 份验证样本上限，训练部分至少含 19,931 份 GDC 样本。原始黑色素瘤面板在公共数据中追溯到的 104 份候选 RNA 也来自 GDC，属于 CPTAC-3。这证明来源平台有交集。是否包含任一候选标本，以及两轮的样本名单是否一致，仍需原作者的标本级名单确认。 [第 19 轮历史说明](https://github.com/KangBoming/BulkFormer/blob/bd01091143b52a82eb7d9b77b1dda2d75297c2cf/docs/models/latest.md) · [第 20 轮发布记录](https://github.com/KangBoming/BulkFormer/commit/cec8b90587691341f44e9ac6b46ce18c82c60bcd)

在脑转移瘤和脂肪性肝炎型肝癌的四份公开 RNA 标本上，CPU 与 Metal 均生成了有限的 768 维向量。两种运行方式的最大相对 L2 差为 2.47 × 10⁻⁶。Metal 路径保留 CPU 上的稀疏图计算。脑转移瘤的匹配轴为 12,837 个模型基因，肝癌为 19,807 个。本次只验证推理与基因对齐，代谢结局未参与。

新增的拟合缓存重建流程会比对原始 scope、RNA 与供体分区的校验值，只编码拟合标本。用三份 CMUH 真实 RNA 和模拟的 v1.2 分区测试时，两条非拟合记录被排除，代谢目标数组保持封存。三个向量与直接编码的结果逐元素一致。原始 v1.2 矩阵和 scope 仍是复跑历史分数的前提。

## 官方数据复跑

核验 Zenodo v0.3.4 发布包的校验值后，只提取 CAMP BRCA1 的 RMA 表达、配对表和填补前的代谢量。GEO 的标本记录复原了 63 位供体及原有分区。拟合分区 46 位供体、78 份标本，开发评估分区 17 位供体、30 份标本。全队列有 20,032 个表达特征及 29,393 个有限代谢观测。拟合内折锁定 Ridge 惩罚 1，并从 rank、RBF 和随机投影中选出权重 0.25 的 RBF 混合。 [Zenodo 数据](https://zenodo.org/records/7874228) · [GEO GSE37751](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37751)

| 评分口径 | 共同靶点 | Raw RNA Ridge ρ | RNA + RBF ρ | 配对 Δρ | 95% 区间 |
|---|---:|---:|---:|---:|---:|
| 全部开发标本 | 349 | 0.36955 | 0.37091 | +0.00137 | [−0.00383, +0.00633] |
| 供体内先聚合 | 349 | 0.30828 | 0.31146 | +0.00318 | [−0.00331, +0.01071] |
| 肿瘤标本 | 346 | 0.31005 | 0.31653 | +0.00648 | [−0.00085, +0.01401] |
| 邻近正常标本 | 196 | 0.19843 | 0.19033 | −0.00809 | [−0.02267, +0.00630] |

主比较使用 7,683 个共同观测，按供体做 2,000 次配对重抽样。组织均值基线为 0.23109，说明 RNA readout 提供了组织标签之外的排序信息。各组织的核增益方向不同，配对区间均跨零。这是历史开发供体上的微阵列实验。BulkFormer 的新增真实数据检验仍需要可用的 RNA-seq 和对齐特征。

### 供体分折敏感性

只使用 CAMP 的原 46 位拟合供体和 78 份标本，重复五次供体分组的嵌套三折交叉验证。每次只在对应内折选参，Ridge 惩罚与核尺度匹配。五次比较共享 386 个目标和 20,265 个标本观测。

| 分组种子 | 相对 Ridge 的 ΔSpearman | 95% 配对供体区间 |
|---|---:|---:|
| 3019 | 0 | [0, 0] |
| 3027 | −0.00464 | [−0.00803, −0.00047] |
| 3041 | −0.00243 | [−0.00502, +0.00029] |
| 3053 | −0.00194 | [−0.00377, −0.00025] |
| 3061 | −0.00306 | [−0.00583, −0.00028] |

四次点估计为负，一次各折辅助核权重为零，与 Ridge 得到一致预测。标本口径的中位增益为 −0.00243，供体聚合后为 −0.00252。五次复用同一批供体，区间分别条件于各次已经生成的预测。17 位历史开发供体没有用于这轮调参或评分。结论限于这个微阵列队列的 RNA 核对照。 [CAMP 官方发布](https://zenodo.org/records/7874228)

## 原始研究归档复核

| 终点 | MetaRidge 相对同惩罚 Raw RNA Ridge | 95% 配对供体区间 |
|---|---:|---:|
| 综合分 M | +0.00027 | [−0.00139, +0.00182] |
| 代谢物 | +0.00070 | [−0.00124, +0.00280] |
| 脂质 | −0.00073 | [−0.00361, +0.00181] |

27 个面板外折中，6 个选择了非零 BulkFormer 权重。合并外折预测后，9 个面板中 4 个点估计为正，2 个为负，3 个为零。归档采用拟合供体内部的外折。已有肾癌复核也提示评分单位会影响结论。RNA 版 MetaRidge 在标本口径下相对 Ridge 为 +0.00759，在严格供体口径下为 −0.00730。 [肾癌共同支持结果](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/metabolic-performance-results/paper-native-final/results.md)

## 新增受控评估

新版以三个既定供体外折做评估，所有核权重、预处理和 Ridge 惩罚在对应训练分区内确定。同一外折的各模型使用同一惩罚，混合核的中心化总尺度固定在 Raw RNA 核的尺度。对照包括 BulkFormer 单核、RNA rank、RBF 和等宽随机投影。最强 RNA 对照在内折选出。评分使用共同观测，报告配对供体区间，并增加聚合到供体后再评分的敏感性分析。

| 模拟条件 | 五个种子的 ΔSpearman ρ 中位数 | 观察结果 |
|---|---:|---|
| 植入 RNA 非线性交互 | +0.63570 | 五个种子均检出增益。相对内折选出的最强 RNA 对照，中位增益为 +0.49678 |
| 重复 RNA 视图 | 0.00000 | 15 个外折的辅助核权重均为零 |
| 无关视图 | −0.00243 | 五个种子的配对区间均跨零 |

每个种子包含 72 个模拟供体、每供体两个标本、六个目标和约 20% 缺失标签。区间在各个种子内按供体计算。这些结果记录了评估器在已知数据生成机制下的表现。

## 独立验证资格

| 候选 | 已有证据 | 进入独立验证前需核实 |
|---|---|---|
| 台湾 CMUH 肝癌队列 | 使用作者对照表、GEO 逐标本记录及 Workbench 元数据关联 122 份 RNA 与脂质组样本，涉及 67 位供体。55 位同时有肿瘤和邻近组织。Metal 为全部 122 份 RNA 生成了有限的 768 维 BulkFormer 向量，匹配 19,856 个模型基因。脂质和临床结局仍封存。 [作者对照表](https://zenodo.org/records/22057859) · [肿瘤 RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242315) · [邻近组织 RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE339353) · [脂质组](https://doi.org/10.21228/M8DS1X) | 两套 RNA 的 GEO 记录早于固定权重的发布日期。需要核实预训练是否包含该队列，锁定可比脂质目标和预测后再评分 |
| 脑转移瘤双中心队列 | 公开 RNA、代谢组样本清单与论文补充表精确匹配 74 位供体。中山大学肿瘤防治中心 41 位，玛丽医院 33 位。 [研究论文及补充表](https://doi.org/10.1038/s41467-026-68748-y) · [RNA 存档](https://zenodo.org/records/17879312) · [代谢组发布](https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS13554/) | 公开表的 74 个样本定量列为空。论文提供分组汇总及主成分坐标。后续需要逐标本定量、化学目标映射和预训练暴露核验 |
| 脂肪性肝炎型肝癌 | 官方归档的 RNA 与三个检测面板精确匹配 15 份标本，涉及 8 位供体。6 位同时有肿瘤与邻近组织，5 位各有一份。以上计数来自样本标识和表头。 [BioProject](https://www.ncbi.nlm.nih.gov/bioproject/1427671) · [作者 v1.5 数据](https://zenodo.org/records/19926040) | 可用于输入和配对核查。配对供体数低于 8 位的评分门槛，预训练暴露仍待核验 |
| 乳腺癌多地区取样 | 作者分别报告 100 份标本做 bulk RNA 和 102 份做代谢组。 [预印本](https://doi.org/10.64898/2026.08.10.744069) | 核实成对样本与独立供体数。预印本的数据可用性声明列出了蛋白组存档，RNA 和代谢组获取路径仍待确认 |
| 人心脏双组织队列 | 按供体和组织对上 68 份标本。定向代谢组质控后保留 62 份，涉及 34 位供体。已完成同队列留供体实测比较。 [GEO RNA 存档](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029) · [Workbench 代谢组存档](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/summary) | 作原始模型外部验证时，仍需确认预训练暴露并锁定可比靶点和原始模型预测 |
| UNC 乳腺癌队列 | 原论文在同一标本上检测 RNA 和代谢物，GEO 有 24 份可用于肿瘤预测的 RNA。已冻结来自 CAMP 拟合供体的跨队列预测。 [GEO 数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE173991) · [原论文](https://doi.org/10.1158/0008-5472.CAN-21-2745) | 仍需核对代谢表中的逐样本、逐供体与共同化学靶点，才能运行实测评分 |

已核对归档和上游公开清单的 BulkFormer checkpoint ID 与权重 SHA-256，二者一致。预训练暴露仍需追溯到标本层。脑转移瘤论文描述了按队列的基因过滤和 ComBat-seq，公开计数矩阵对应的处理阶段需核实。对官方质控谱图的结构检查发现 273 条 SRM 过渡。80 项代谢物注释缺少产物离子过渡。仅按前体质量相差不超过 0.05 Da 匹配时，60 项存在多个候选，3 项只有一个候选。这项检查使用 RNA、样本和谱图元数据。独立评估前应确定队列、最低有意义增益、所需区间精度和目标匹配规则，封存预测后再评分。按《Nature Machine Intelligence》的报告要求，原始 v1.2 的数据复跑、原模型的独立验证和样本级预训练暴露核查仍待完成。 [归档 checkpoint 的公开清单](https://github.com/KangBoming/BulkFormer/blob/cec8b90587691341f44e9ac6b46ce18c82c60bcd/src/bulkformer/manifests/latest.json) · [Nature Portfolio 机器学习清单](https://www.nature.com/documents/ML-reporting-summary.pdf)

### CAMP 到 UNC 乳腺癌队列的盲态预测

使用 CAMP 原拟合分区中 45 位有肿瘤标本的供体训练。UNC 数据使用 24 份人肿瘤 RNA，剔除正常组织、异种移植物及表达表中的分组行，按原始基因符号对上 15,253 项。用其 RNA 的无标签分布对齐 CAMP 的微阵列表达尺度，未来的跨队列评分须以能取得整批查询 RNA 为条件。目标需有至少 8 位 CAMP 拟合供体实测且有唯一 KEGG 或 HMDB 候选编号，共保留 238 项待核验。 [CAMP 发布](https://zenodo.org/records/7874228) · [UNC GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE173991) · [AACR 原始检测表](https://doi.org/10.1158/0008-5472.22431225.v1)

在 CAMP 拟合数据内选出的 Ridge 惩罚为 8，秩核、RBF 和随机投影三个辅助权重均为零。五种配置各生成 **24 × 238** 个预测，逐项与 Ridge 相同。两次预测和封存凭据均逐字节一致。尚无实测 Spearman、有效外部供体数或置信区间。该试验比较 RNA 核，未使用 BulkFormer。 [CAMP 发布](https://zenodo.org/records/7874228) · [UNC 原文](https://doi.org/10.1158/0008-5472.CAN-21-2745)

GEO 中 40 条 UNC RNA 记录在官方 ARCHS4 快照的 1,133,451 条索引和论文版 PreBULK 的 581,503 条索引中均无直接命中。原始测序走受控 dbGaP，公开 GEO 只提供处理后的表达矩阵。该证据无法确认最新版 BulkFormer 的训练清单。历史 CAMP 队列来自巴尔的摩地区，UNC 队列来自北卡罗来纳大学组织库。24 条肿瘤记录有不同 BioSample 编号，供体级配对仍待检测端证据。 [CAMP RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37751) · [UNC RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE173991) · [ARCHS4](https://archs4.org/download) · [PreBULK 索引](https://github.com/KangBoming/BulkFormer/issues/8)

### 检查点发布后的公开队列筛查

以 BulkFormer 权重发布日期为界，检索 2026 年 11 月 7 日至 25 日新公开、具有人类物种索引的 GEO 条目。共返回 521 条研究记录，其中 20 条匹配代谢组、脂质组或质谱关键词。逐条核查这 20 项后，未确认同一标本具有 bulk RNA 和定量代谢组、且可用于供体验证的公开癌症队列。按记录更新日搜索另找到 6 项早已公开的研究，包括 CMUH 肿瘤 RNA。结果限于这段时间的 GEO 索引和指定检索词。 [NCBI GEO 检索说明](https://www.ncbi.nlm.nih.gov/geo/info/qqtutorial.html) · [BulkFormer 发布清单](https://github.com/KangBoming/BulkFormer/blob/cec8b90587691341f44e9ac6b46ce18c82c60bcd/src/bulkformer/manifests/latest.json)

人心脏队列的 80 条 GEO 标本记录均已于 2026 年 9 月 15 日公开。在 ARCHS4 官方快照的 1,133,451 条 accession 中，核实 52 条心脏 RNA，覆盖与 Workbench 对上的 44 份标本和 31 位供体。论文版 PreBULK 的 581,503 条公开索引无直接命中，最新版 BulkFormer 的具体训练成员仍待确认。此处只核查样本、质控及检测元数据。 [GEO RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029) · [Workbench 检测元数据](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/analysis) · [ARCHS4 官方发布](https://archs4.org/download) · [作者公开的 PreBULK 索引](https://github.com/KangBoming/BulkFormer/issues/8)

在 Workbench 返回的 1,347 条心脏化合物注释中，只找到与原始三项候选脂质之一 **CE 18:1** 完全一致的 RefMet 编号。注释覆盖已登记的五个分析中的三个。该 CE 的检测摘要缺少定量单位，仍需确认加合离子、定量口径和观测覆盖。 [Workbench 化合物注释](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/metabolites) · [检测元数据](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/analysis)

### 心脏队列的实测留供体比较

在读取定量前登记左心室正离子面板为主分析。核融合、Ridge 和三个 RNA 视图使用同一组基因、供体分区及 Ridge 惩罚，并匹配核尺度。各组织分别训练。同一供体的两种组织使用相同外折编号。表中是平均 Spearman 的变化及 2,000 次配对供体重采样区间。 [正离子面板](https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN008898/mwtab/txt) · [负离子面板](https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN008899/mwtab/txt)

| 检测面板与组织 | 供体 | 实测目标 | 按版本号匹配 Δρ vs Ridge | 稳定基因编号补配 Δρ vs Ridge |
|---|---:|---:|---:|---:|
| 正离子，左心室 | 28 | 230 | −0.0168 [−0.0534, +0.0210] | +0.0021 [−0.0323, +0.0324] |
| 正离子，心外膜脂肪 | 34 | 230 | −0.0029 [−0.0197, +0.0140] | 0.0000 [0.0000, 0.0000] |
| 负离子，左心室 | 28 | 191 | −0.0571 [−0.1324, +0.0075] | −0.0499 [−0.1253, +0.0069] |
| 负离子，心外膜脂肪 | 34 | 160 | −0.0080 [−0.0358, +0.0179] | −0.0046 [−0.0277, +0.0165] |

主分析相对最强 RNA 对照的增益分别为 +0.0162 [−0.0254, +0.0503] 和 +0.0336 [−0.0105, +0.0784]。两种基因匹配方式下，主分析的两项对照均未满足最低增益 +0.01 和区间半宽 0.02 的预设条件。零区间对应三折辅助权重全为零、两模型预测逐项相同的情况。

两份 GEO 文件在同一批 80 个 RNA 库上有 4,853,440 个完全相同的计数。按 Ensembl 104 外显子并集长度计算 TPM 近似值。严格按版本号匹配的读数覆盖为 49.3%–71.1%，查看分数前登记的稳定基因编号补配达到 99.932%–99.984%。共享输入基因数由 14,341 增至 19,860。本机 Metal 分别用 101.78 秒和 106.97 秒编码 62 份 RNA。官方索引中，62 份评分 RNA 里的 42 份已有 ARCHS4 记录，涉及 31 位供体。最新版 BulkFormer 的实际训练重叠仍待确认。 [GEO RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029) · [Ensembl 104](https://ftp.ensembl.org/pub/release-104/gtf/homo_sapiens/) · [ARCHS4](https://archs4.org/download)

查看合并评分后的诊断发现，仅预测每折训练均值的模型在主分析上的合并 Spearman 为 −0.2881，折内均值为 0。按版本号匹配时，Ridge 与核融合的折内均值分别为 −0.0138 和 −0.0209。稳定编号补配时分别为 −0.0205 和 −0.0296。折间训练均值差异会放大合并相关的负值，折内仍未发现正向增益。原先登记的合并结果、各折选择及全部次要比较均已保留。 [交叉验证的分布偏差研究](https://pubmed.ncbi.nlm.nih.gov/41313770/)

### 华盛顿至悉尼的跨队列实测验证

读取悉尼定量前，先在本地提交 `b7c3a68` 登记两项分析和评分规则，再锁定模型与预测文件。用华盛顿 28 位左心室供体做训练和内折调参，用悉尼 16 位左心室供体验证。同一离子模式内，RefMet 编号在两队列各自唯一，提交名称经预定规范化后一致。正、负离子各找到 21 和 16 个候选靶点，继续要求华盛顿至少有 8 位供体实测，最终保留 13 和 14 项。 [悉尼 RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263566) · [悉尼检测登记](https://doi.org/10.21228/M8N42X)

| 悉尼检测 | 供体 | 靶点及观测数 | Ridge ρ | 核融合 Δρ vs Ridge | 核融合 Δρ vs 最强 RNA 对照 |
|---|---:|---:|---:|---:|---:|
| 正离子，主分析 | 16 | 13 项，208 个 | 0.1514 | 0.0000 [0.0000, 0.0000] | +0.0133 [−0.0204, +0.0452] |
| 负离子，次分析 | 16 | 14 项，221 个 | 0.0652 | 0.0000 [0.0000, 0.0000] | −0.0065 [−0.0453, +0.0343] |

最强 RNA 对照在训练内折选出，正离子为秩核混合，负离子为 RBF 核混合。两项检测的 BulkFormer 权重均为零。区间由悉尼供体做 2,000 次配对重采样。两项主增益检验均未达到预设标准。主分析相对秩核混合的区间半宽为 0.0328，超过 0.02 的预设值。两年龄组各有 8 位供体，组内相对最强 RNA 对照的区间均跨零。所有次要比较和分层评分均保留。

悉尼 GEO 标本说明提及 Voom 归一化，实际下载的 CSV 为非负整数且每样本计数合计在千万量级。本分析按计数型矩阵处理。两队列用共同的 24,735 个基因计算外显子长度校正的 TPM 近似值，模型统一输入 19,046 个基因。转换后保留的原始计数比例为华盛顿 91.34%–96.96%、悉尼 35.79%–93.87%。这一差异可能影响跨队列比较。正离子 REST 文本接口返回空文件，改用官方 mwTab JSON，全部 2,000 个值与官方可下载表逐一相同。JSON 中的两处名称引号转义均未涉及锁定靶点。负离子使用官方 mwTab 文本。空白保留为未观测。 [正离子 JSON](https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN005082/mwtab/json?download=1) · [正离子官方表](https://www.metabolomicsworkbench.org/data/study_textformat_view.php?STUDY_ID=ST003104&ANALYSIS_ID=AN005082&MODE=d) · [负离子官方表](https://www.metabolomicsworkbench.org/rest/study/analysis_id/AN005083/mwtab/txt)

悉尼供体独立于有标签训练。16 份悉尼 RNA 有 13 份在 ARCHS4 下载索引中命中，论文版 PreBULK 清单无直接命中。BulkFormer-Latest 的样本级训练成员仍待核实。原始 v1.2 拟合数据、配置和独立验证继续列为缺口。 [ARCHS4 发布](https://archs4.org/download) · [论文版 PreBULK 清单说明](https://github.com/KangBoming/BulkFormer/issues/8)

本机 Metal 重跑后，冻结单核预测有至多 2.98 × 10⁻⁶ 的数值差异，所有预测排序、选参和评分完全一致。对同一封存预测重复评分得到逐字节一致的输出。模拟修改已封存的负离子预测文件后，评分器在读取任何定量前停止。

#### 论文版 BulkFormer-147M 的敏感性检验

已知最新版的悉尼实测分数后，按本地提交 `8613a23` 登记这项敏感性检验。两版使用同样的 28 位华盛顿拟合供体、16 位悉尼供体、19,046 个实测输入基因及相同靶点。论文版按作者接口对 20,010 个词表位置的输出取均值，保留三个汇总通道，得到 643 维向量。等宽随机投影对照相应调整。两版的 Ridge、秩核和 RBF 核预测逐项相同。 [论文版权重与汇聚规则](https://github.com/KangBoming/BulkFormer/blob/cec8b90587691341f44e9ac6b46ce18c82c60bcd/docs/original-paper.md) · [论文版输入文件](https://zenodo.org/records/15744294)

| 悉尼面板 | 靶点 | 论文版融合权重 | 融合 Δρ vs Ridge | 融合 Δρ vs 最强 RNA 对照 |
|---|---:|---:|---:|---:|
| 正离子，主分析 | 13 | 0.25 | −0.0355 [−0.1017, +0.0330] | −0.0222 [−0.0955, +0.0486] |
| 负离子，次分析 | 14 | 0 | 0.0000 [0.0000, 0.0000] | −0.0065 [−0.0453, +0.0343] |

正离子两项比较的区间均跨零，且未达到预设精度。负离子核融合与 Ridge 的预测逐项一致。Metal 在 65.19 秒内编码 44 份 RNA。用两份真实 RNA 核对 CPU 和 Metal，向量的最大相对 L2 差为 1.51 × 10⁻⁶。重复实测评分逐字节一致。论文版与最新版的预训练和汇聚方式均可能影响结果，当前比较无法拆分两者的作用。

对作者公开的 581,503 条 PreBULK 记录核对后，未发现两个 GEO 系列、44 个 GSM 样本号及 88 个关联 BioSample 或 SRA 实验号的直接交集。该核对仍受未登记别名和重复供体的限制。论文版使用的 TCGA 图以及最新版的训练清单需要各自的样本来源证据。 [作者 PreBULK 索引](https://github.com/KangBoming/BulkFormer/issues/8)

### CMUH 预训练与靶点核查

BulkFormer 作者公开了论文版 PreBULK 的 581,503 条 accession，其中训练集 580,315 条，测试集 1,188 条。CMUH 的两个 GEO 系列和 146 个 RNA 标本在该索引中均无直接登记。PR #26 使用的 BulkFormer-Latest 配置列出 711,826 条训练样本，对应的标本级清单仍缺。当前证据也无法排除以其他 accession 收录的重复标本。 [作者索引说明](https://github.com/KangBoming/BulkFormer/issues/8) · [论文版模型](https://doi.org/10.1016/j.cels.2026.101657)

对照官方 ARCHS4 2026 年 11 月 6 日发布的 1,133,451 条样本索引，核实 CMUH 的 146 条 RNA accession 中 **124 条已有记录**。在与脂质组相连的 122 份 RNA 中，101 份已有记录，涉及 67 位供体中的 64 位。两组 GEO 样本均与 NCBI BioSample 和 SRA 逐一对应。71 条肿瘤测序记录于 2025 年 8 月 29 日公开，75 条邻近组织记录于 2026 年 8 月 26 日公开。直接命中证明公开可获得。新版 BulkFormer 的具体训练样本与数据截止时间待核实。核查只读取 accession 元数据，完整表达矩阵及脂质结果保持封存。 [ARCHS4 官方发布](https://archs4.org/download) · [肿瘤项目](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1013091) · [邻近组织项目](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1498489)

CMUH 的 Workbench 标签表有 2,324 个脂质特征和 2,140 个唯一 RefMet 编号。77 项的提交名用下划线、标准名改用斜杠，匹配时须核实检测能分辨的结构层级。官方 PDC000741 注释与 CMUH RefMet 标准名一对一匹配得到 **56 个候选名称**。新定位的公开靶点表提供原始名称和分子式，且与 PR #26 评估范围及目标审计的校验值和目标顺序一致。在 256 个原始坐标里，11 个同名并且分子式一致，涉及 10 个不同名称。8 个得到 PDC 来源极性佐证。继续对照 CMUH 方法后，两项 TG 和一项 CE 都报告了相同的铵加合离子，分别是 **TG 58:6、TG 51:4 和 CE 18:1**。证据支持同一总组成层级，量化口径和有效观测覆盖仍待核实。两侧定量表均保持封存。 [Workbench 注释](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005107/metabolites) · [NCI PDC 脂质组](https://pdc.cancer.gov/pdc/study/PDC000741) · [公开靶点表](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/metabolic-performance-results/published-benchmark/mapping.tsv) · [CMUH 检测方法](https://doi.org/10.1186/s12929-025-01178-y)

CMUH RNA 覆盖了 v1.2 公开输入轴的全部 **19,062 个基因**，原始 RNA 对照可以采用同一输入坐标。当前缺少原 v1.2 拟合矩阵和评估配置，无法生成真实锁定预测。 [公开基因轴](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/metabolic-performance-results/published-benchmark/mapping.json)

已在本地记录 CMUH 开封前的评分设计。肿瘤标本为主分析，比较对象为 Ridge 和训练内折选出的最强 RNA 对照。预先设定两项平均 Spearman 增益的最低有意义阈值均为 +0.01，要求配对供体 95% 区间的下界高于阈值，且区间半宽不超过 0.02。邻近组织和同供体组织差异作为敏感性分析。当前尚无可锁定的预测和外部评分。

### CMUH 真实 RNA 的核结构

对 67 位供体做三折分组，预处理参数由各折拟合供体确定。用留出供体计算去除自相似项的核对齐。以下对齐值是三折均值，末列是 BulkFormer 核在四个 RNA 对照张成空间之外的平方范数比例，报告三折范围。

| 留出分析 | Raw RNA | RNA 秩 | RNA RBF | RNA 随机投影 | 对照之外的比例 |
|---|---:|---:|---:|---:|---:|
| 全部 122 份 RNA | 0.789 | 0.640 | 0.775 | 0.817 | 16.0–37.2% |
| 59 份肿瘤 RNA | 0.793 | 0.559 | 0.750 | 0.811 | 15.4–41.2% |
| 63 份邻近组织 RNA | 0.831 | 0.586 | 0.811 | 0.859 | 7.7–34.8% |
| 55 位供体的组织差异 | 0.777 | 0.610 | 0.639 | 0.799 | 19.7–46.4% |

同宽随机投影在四项分析中都与 BulkFormer 最接近。匹配到同一供体后，四个 RNA 对照仍有无法复现的样本相似结构。该比例是表达空间的描述量，是否能预测脂质丰度仍需锁定后的真实结局评分。运行两次结果逐字节一致，脂质定量维持封存。 [核对齐方法](https://proceedings.mlr.press/v97/kornblith19a.html) · [CMUH 配对数据说明](https://zenodo.org/records/22057859)

### 预测封存演练

用 48 位模拟拟合供体的 128 个目标完成训练和内折调参，再对 122 份真实 CMUH RNA 为三个候选脂质生成预测。Ridge、MetaRidge 和最强 RNA 对照均生成 122 × 3 个有限预测值。两次生成的预测文件逐字节一致，重复写入同一位置被拒绝。测试覆盖了两种矩阵存储布局，并验证拟合读取只把拟合行转成数值。CMUH 脂质结果和项目外留出始终封存。本次预测演练使用模拟拟合数据，真实锁定仍需 v1.2 原始矩阵和配置。

### 盲态评分演练

评分程序先核对封存预测指纹，再按样本 accession 和 RefMet 编号对齐带观测掩码的 pmol 数据。使用真实的 CMUH RNA 和供体关系，模拟拟合数据及结局，完成了 59 位肿瘤供体、63 位邻近组织供体和 55 位配对供体的三项评分。两项主要对照均正确给出零增益和 [0, 0] 区间，重复评分的输出逐字节一致。独立测试还验证了正负效应、缺失观测处理以及预测文件改动后在读结局前拒绝评分。真实脂质结局仍封存。

作者论文的统计分析对未检出值做过插补。官方 Workbench 存档另行说明，发布矩阵保存绝对 pmol，低于报告阈值的单元格留空，存档未做插补。其 168 个样本表头与作者对照表逐一匹配。导入程序会核验原始 v1.2 预测封存和存档，再提取对应单元格，将空白保留为未观测。用官方表结构和模拟结局验证了完整导入及评分。正式候选靶点的有效观测数仍未核算，真实数值继续封存。配对评分使用实测 pmol 的肿瘤/邻近组织 log2 比值。 [Workbench 官方存档](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005107/mwtab/txt) · [CMUH 原文](https://doi.org/10.1186/s12929-025-01178-y)

## 复现状态

按同一病例和标本提交编号连接 NCI PDC 与开放 GDC STAR 文件，三个黑色素瘤项目都得到同一组 **104 份原发肿瘤 RNA 文件**。按项目对新增供体的默认分组规则，得到 **64 位拟合、16 位内部验证、24 位外层开发供体**。三组人数均与 v1 六个面板的存档一致，拟合人数也与 v1.2 一致。具体成员的身份仍须用冻结分区和保护登记验证。公开补充包还列出原研究使用的两份校正前工作簿。审计只读取了目录、样本文件元数据与两份经校验的特征注释。作者档案中的验证队列有表达矩阵，已发布的代谢物和脂质工作簿都属于发现队列。 [NCI PDC 黑色素瘤项目](https://pdc.cancer.gov/pdc/study/PDC000741) · [GDC 元数据接口](https://docs.gdc.cancer.gov/API/Users_Guide/Search_and_Retrieval/) · [v1 分区归档](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/expanded-corpus-v1/release_summary.json)

六个面板的 768 个目标坐标与原始顺序指纹一致。512 个代谢物目标名称均可在对应检测模式中找到，其中 10 个名称对应多个源特征。脂质注释能按原名或特征编号对上负离子面板的 19 项和正离子面板的 108 项，每面板各 128 项。脂质注释表记录的 862 项加合离子均为正离子，另外 57 项未标记电荷。负离子面板的匹配只支持名称关联。 [原始目标映射](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/metabolic-performance-results/published-benchmark/mapping.tsv) · [NCI PDC 注释来源](https://pdc.cancer.gov/pdc/study/PDC000741)

原始三折复跑现在会在解码标签前检查发布记录中的配置、目标分层、拟合 RNA、供体分区、受保护供体登记及九个检测矩阵的指纹。九个面板各 128 个目标的顺序，已与历史基线记录逐一核对。复跑只把拟合行解码成数值。历史 BulkFormer 缓存使用原始 RNA 输入包校对行顺序，重建缓存使用源 RNA 与行指纹。用 48 位模拟拟合供体和 128 个模拟目标完成了端到端三折演练。本机预检未找到原始资产，正式复跑尚未启动。 [原始基线记录](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/metabolic-performance-results/results/legacy-statistical-and-external.json)

逐一核对了 GitHub 上 28 条分支与本机克隆的提交。对可追溯历史中的 1,353 个文件内容及其中的 Git LFS 指针比对，17 个已知原始输入指纹均未命中。只读取文件字节作校验，未解码任何检测矩阵。由官方来源下载的替代数据可以验证方法，原始 v1.2 复跑仍缺作者冻结的拟合材料。 [原始发布说明](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/expanded-corpus-v12/README.md)

本地分支 `research/metaridge-kernel-complementarity` 从 PR #26 的 `5ebb8d6` 创建，最新提交为 `69568e8`。核心、课程基准和 ProgramHub 三套测试合计 252 项通过、2 项跳过。CAMP 与模拟使用 CPU，官方 BulkFormer 推理在 CPU 与 Metal 上均已验证。已通过 GitHub 核对 PR #26，原始矩阵和逐供体结果保存在 SICC 私有工作区。该仓库没有 GitHub Releases，当前可见的 Actions 运行也为空。v1.2 冻结矩阵和 scope 尚未获得。拿到这些原始输入后，可用已校验的模型权重重建拟合特征。项目受保护测试集维持封存，代码和结果保存在本地。 [v1.2 数据说明](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/docs/expanded-corpus-v12/README.md)

## Nature Portfolio 报告审计

| 审阅项目 | 本地证据与缺口 |
|---|---|
| 代码与数据可用性 | 有本地提交、运行说明、测试及真实和模拟复现记录。CAMP 与 CMUH 的官方来源和输入指纹已记录。原始 v1.2 矩阵仍在 SICC，审阅端的访问方式待确认。 |
| 数据预处理与偏差 | 保留原始观测，统一供体身份，并在训练折内拟合基因筛选、目标变换和尺度。重点偏差包括小样本、组织组成、检测平台变化及预训练暴露。 |
| 模型与分组 | 相同惩罚的原始 RNA Ridge 为主对照。候选用相同供体内折选参，并匹配核尺度。项目留出供体、CMUH 脂质结局均封存。 |
| 衡量指标与不确定性 | 报告共同观测支持上的平均 Spearman、配对供体区间及逐供体敏感性。区间条件于现有队列与已拟合的预测。阴性结果和中间比较均留档。 |
| 独立验证与可解释性 | 已完成华盛顿队列内留供体实测比较，以及从华盛顿训练到悉尼外部供体的锁定实测评分。原始 v1.2 模型的独立跨队列评分尚未完成。ARCHS4 命中提示潜在预训练重叠。 |
| 计算资源 | 本机为 Apple M5 Max，18 个逻辑 CPU，macOS 26.5.1、Python 3.12.16、NumPy 2.5.5、SciPy 1.18.1、PyTorch 2.10.0。五次 CAMP 重复分析的本机 CPU 实测耗时 194.71 秒，数值计算线程上限 4。已核对的冻结推理使用 CPU 或 Metal。 |

该表记录当前可核查的证据。它同时保留真实原始复跑、完全独立测试、数据访问条件及生物机制验证的缺口。 [Nature Portfolio 机器学习报告清单](https://www.nature.com/documents/ML-reporting-summary.pdf)

[配对效果与不确定性图](kernel-evidence.png) · [汇总评分](research-results.json)
