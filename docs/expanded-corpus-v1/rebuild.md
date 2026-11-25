# 构建和验证 MetaCOMPASS Expanded Corpus v1

运行命令时使用项目根目录和已安装科学依赖的 Python 环境。需要把用户交付的两个压缩包放入私有目录。独立 Quick 压缩包与统一资料包内部副本的 SHA-256 均为 `9bb78e1219246a4f931cc71da90b4b49613833536a7d6a6f1dfba2ad76a637fb`。仅使用其中一份实际内容。

## 输入与目录

| 目录 | 输入来源 |
| --- | --- |
| intake/MetaCOMPASS_Data_Expansion_Package | Quick 原包 |
| intake/combined/Gemini | 统一资料包内两篇 Gemini 报告 |
| renal_camp | UnitedMet 原始 CSV、CAMP 0.3.4 及 coevolution 原作者对照 |
| cell_lines | DepMap 24Q2、作者 ProCan、PRISM、CCLE、Cell Model Passports 和 Cellosaurus |
| cptac | 图谱 API 记录、GDC STAR、PDC 作者文件及其 SHA-256 |
| functional | GEO、Nature 附表、GDSC、TCGA RPPA、Replogle、Tahoe 数据和处理回执 |
| inherited-replogle | 旧项目 Replogle K562 的 conditions.npz、conditions.json |
| legacy-registry | 旧 RNA、assays、保留供体、BulKFormer 和摄入回执 |

## 源处理入口

以下模块提供参数帮助。来源许可和直接下载键保存在私有发布的 evidence 与各新增面板的 provenance 中。受控文件需使用源平台自己的授权流程。

| 模块 | 工作 |
| --- | --- |
| metacompass.expanded_quick_check | 临时副本修正 Quick 测试、离线校验 |
| metacompass.expanded_renal | 重新读取 UnitedMet、CAMP、交叉原作者及历史样本索引 |
| metacompass.expanded_registry | 核验 BulkFormer 权重、重建旧身份、冻结跨库保留集 |
| metacompass.expanded_cptac | PDC GraphQL、GDC specimen 与作者定量表 |
| metacompass.expanded_pdc_assets | 使用 PDC 官方案例表和版本化 ZIP 成员 CRC32 提取指定文件 |
| metacompass.expanded_gdc | 取得 GDC STAR TPM，实际 MD5 校验，组装 SKCM 代谢与脂质面板 |
| expanded_gdc.join_skcm_proteomics | 将同标本 DIA 和磷酸化定量表连接至 SKCM 批次 |
| metacompass.expanded_cell_lines | 从原始 release、Cellosaurus 和小分子筛选元数据恢复配对 |
| metacompass.expanded_recovery | 用已审查的匹配生成 A5 ProCan/PRISM 包 |
| metacompass.expanded_functional | Bezwada、Scott、Willemsen、NCI-60、GDSC、RPPA，及可选学术包 |
| expanded_functional.perturbation_partition | 检查 Replogle 靶点，以及 Tahoe 供体和板分组 |
| metacompass.v8_perturb | 用 RPE1 官方 raw aggregate 按滤后细胞数重建 pooled CPM |
| metacompass.v8_tahoe_matched | 从已有 14 板聚合数据重建与扩容分区绑定的匹配扰动文件 |
| metacompass.expanded_manifest | Quick、两份 Gemini 及实际证据合并 |
| metacompass.expanded_corpus | 原子发布、生成掩码、保存稀疏标签、执行冻结的交集保护 |

RPE1 资源是作者 Figshare 的文件 35775581，官方 MD5 为 `74765fa87635467a869ea972356ae0e7`。用 `v8_perturb prepare` 的 `--replogle-author-averages --target-column gene_transcript --cell-count-column num_cells_filtered --control non-targeting`。原始 RNA 输出为伪 bulk CPM 的日志差值。NCI、Bezwada 和 Scott 的功能包使用原始报告单位。[Replogle 固定发布](https://doi.org/10.25452/figshare.plus.20029387)

## 封存

在已完成源处理并得到两个训练包目录后，先用 `expanded_corpus` 生成监督候选语料。此时可省略扰动附件。用候选的 `prepared/manifest.json` 作为 Tahoe 的 `--axis`，加入 `--protected-registry`、`--exclude-inner` 和 `--panel-held-plates 13 14`，把生成结果写到 `functional/tahoe-core`。覆盖下游样本的正式构建需要匹配此合同。

```bash
corpus_root=artifacts/expanded-corpus-v1
bash scripts/build_expanded_corpus_v1.sh \
  "$corpus_root" artifacts/v71/prepared-v2 artifacts/v8/assays-h800
```

最终创建 `MetaCOMPASS_Expanded_Corpus_v1` 和 `MetaCOMPASS_Expanded_Corpus_v1_Academic`。构建拒绝覆盖既有目录。封存时生成每个实际文件的 SHA-256，并以按路径排序的映射生成总指纹。源原文、病例/细胞系原始 ID、权重和矩阵留在私有目录。

## 训练入口检查

```bash
release=artifacts/expanded-corpus-v1/MetaCOMPASS_Expanded_Corpus_v1
mode=direct
python -m metacompass.v8_train --prepared "$release/prepared" \
  --added "$release/assays" --out "artifacts/expanded-corpus-v1/smoke/local-$mode" \
  --mode "$mode" --device cpu --split inner --width 32 --heads 4 \
  --latents 8 --blocks 2 --max-genes 3500 --updates 2 --teacher-updates 2 \
  --batch 4 --targets 32 --eval-rows 12 --eval-targets 12
```

更换 mode 为 jepa 验证 teacher/student 路径。对单独扰动入口使用 `v8_perturb train` 和 `v8_tahoe_matched train`。只有具有相同下游 prepared 指纹和足够留出隔离的 Tahoe checkpoint 可初始化对应分区。小预算 smoke 仅验证加载、分割、数值和模型接口。
