# MetaCOMPASS v7 原型修订与验证

2026-11-21 · 以 [已评审的架构报告](metabolic_v7_architecture_review.md) 为基线。本轮交付全图原型、两档容量的本地实测、上游及功能标签兼容性和内部开发小试。

## 1. 全图主干与可回写层级

保留 2,870 个基因、12,748 个反应、8,374 个区室物种、9 个区室和全部 54,325 个物理化学计量系数。原始化学计量和上下界由独立物理域保存。神经域以正/逆向 × 底物/产物的四种稀疏路由传播，可以降低泛在辅因子的消息权重。容量匹配对照在区室及四类度数签名相同的物种之间重排神经边，共改变 23,940 个端口。GPR、模块、每类端点度数、原始物理矩阵和上下界保持一致。 [图编译](../metacompass/v7_network.py) · [模型](../models/metabolic_v7.py)

| 层 | 轻量参考 | 强档原型 |
|---|---|---|
| 反应与物种宽度 | 96 | 128 |
| 双向稀疏传播 | 4 块、32 维消息 | 6 块、64 维消息，接收端动态调制角色 |
| 节点非线性 | 基础残差 | 每节点 128→256→128 FFN |
| 层级 | 146 个 SBML 子系统、8 个规则定义概念 | 同一生物轴，较宽模块/概念 FFN |
| 主要计算用途 | 计算成本和正确性参考 | 增加方向与角色表达容量、组合局部信号、在层级回写后继续更新 |

更宽消息为不同角色保留独立信号，节点 FFN 组合接收端状态与各类型消息。接收端的有界门控在稀疏聚合后运算，避免逐边生成宽 attention 张量。图结构控制和强档使用相同权重数。

```text
RNA [B,2870] + 冻结上下文 [B,2870,256]
  → 动态基因 [B,2870,128] + GPR 可用性区间 [B,12748,2]
  → 反应 [B,12748,128] ⇄ 有向稀疏图 ⇄ 物种 [B,8374,128]
    中间层反应 → 学习加权模块 [B,146,128] → 概念 [B,8,128]
    概念间注意力 → 模块回写 → 限幅乘性调制局部动态 → 余下图块
  → 映射丰度读取物种。依赖读取基因关联的反应。蛋白读取反应与 cis 基因
  → 未映射分析物由独立头输出
```

GPR 的 AND/OR 分别取可用性区间两端的最小/最大值。缺测是 [0,1]，显式 KO 是 [0,0]。GPR 向量另用按门类型共享的动态投影。KO 清除该基因输入，并保留其邻域变化的表征。向量表示、RNA 支持的可用性代理和反应实际活性是不同端点。没有启用可微通量求解。

反应与物种 ID 仅提供静态乘性增益。偏置自由的动态投影、归一化和 FFN 保证零动态输入仍为零。概念只能调制已有动态，映射丰度头无法直接读取全局概念或未映射输出。域增益只校准已知域。映射丰度的单独反向测试验证了模块评分、概念注意力和局部回写的梯度。强档实测层级干预会改变映射读出。模块可以学习并参与预测，概念含义还需用独立功能与蛋白标签验证。

## 2. 编码器兼容性与真实配对

**BulkRNABert。** 固定发布 `4ee84d5`、19,062 Ensembl 轴、6,006,130 冻结参数、256 维逐基因输出。精确匹配 **2,670/2,870** 个 Human-GEM 基因。TPM 使用作者的 log10 和固定 binning，CCLE 的 log2(TPM+1) 先求逆。SDPA mask 屏蔽未测 key，未测位点输出清零。它是为真实输入缺测而验证的兼容扩展。已实测真实样例和本轮开发缓存，继续作为首轮实践上游。COMPASS-PT 仍可作为低成本参考，采用已有的 TPM、固定基因轴和匹配癌种码。其公开 gene extract 是标量，内部编码器输出 32 维。 [BulkRNABert 固定发布](https://huggingface.co/InstaDeepAI/BulkRNABert/tree/4ee84d56647299e0b0143a6f1b91d9905209f6df) · [缓存代码](../metacompass/v7_bulk.py) · [COMPASS-PT 合同](../configs/compass.json)

**BulkFormer Latest。** 下载并逐个核验 epoch 20 / update 148,300 发布资源。源码固定 `cec8b90`，154,551,299 参数、19,973 Ensembl 位点、768 维。轴 SHA-256 为 `3be9c24c2348bc25ccca3f1445cedd387e4441e7e6808f8bc63b8f7f595b4543`，精确匹配 **2,865/2,870** 个 Human-GEM 基因。用官方函数读 ln(TPM+1)，未测置 −10，表达零独立保留。官方 CPU 路径在两个已发布 TPM 样例上返回有限的 [2,2865,768]，含一次人工缺失挑战。两样例约 21.0 s、进程峰值 2.53 GiB。同批 BulkRNABert 约 12.2 s。Latest FP32 权重约 590 MiB，GEM 位点 BF16 缓存约 4.20 MiB/例，BulkRNABert 裁至其共同轴约 1.30 MiB/例。Latest 的单例全轴 BF16 隐态约 29 MiB，单层 FFN 中间张量约 117 MiB，Performer feature maps 与后端 workspace 另计。SICC 从一张 L40S/A100 的 batch 1–2 推理验证起步。GPU 峰值未实测。

Latest 有 MIT 源码许可。未核实独立的权重再分发许可。训练配置记录 711,826 条输入但缺乏可逐供体核查的表。配套训练配置保留了 epoch 19 字段，模型元数据与已验证 manifest 一致为 epoch 20。原论文、旧 PRIMO 权重和当前 release 需要分别记录训练暴露。 [作者固定源码和下载清单](https://github.com/KangBoming/BulkFormer/tree/cec8b90587691341f44e9ac6b46ce18c82c60bcd) · [本地兼容脚本](../scripts/v7_upstream_check.py)

**初步表示可用性。** 在同一个 CCLE 内部小试的 16 个拟合 donor 和 8 个验证 donor 上，用相同的 2,652 个两编码器共同观测 GEM 基因作冻结均值池化，用相同 Ridge 协议预测 20 项映射丰度和 32 项依赖。BulkRNABert 的中位 Spearman 为 0.333/0.119，BulkFormer 为 0.143/0.024，raw RNA 为 0.357/0.095。以这组小样本和实测兼容性选择 BulkRNABert 作为本轮主上游。该嵌套子集用于实用性筛查，不能外推模型排序。BulkFormer 在 CCLE 和 CPTAC 的覆盖优势保留为后续对照。

按配对 ID 重新加载原矩阵，基因用原映射与 v6 FUSCC 的 GENCODE v26 共同解析，冲突及重复按未测。下表的缺项数为至少一个基因未测的 GPR 规则数，目标两列分别为源内 ≥8 次观测和来源登记可映射。 [源矩阵与审计](../metacompass/v7_data.py)

| 源及 RNA 单位 | 配对 | GEM 基因 / 缺项规则中位数 | BulkRNABert / BulkFormer 可观测位点 | ≥8 测量 / 已映射目标 |
|---|---:|---:|---:|---:|
| CAMP PRAD，归一化微阵列 | 91 | 2,806 / 227 | 17,410 / 17,335 | 424 / 240 |
| CAMP ICC，归一化微阵列 | 86 | 2,807 / 301 | 17,282 / 17,323 | 178 / 70 |
| CAMP DLBCL，TPM | 62 | 2,821 / 176 | 17,119 / 17,163 | 653 / 285 |
| CAMP BRCA1，归一化微阵列 | 61 | 2,789 / 343 | 16,300 / 16,982 | 437 / 211 |
| CCLE，24Q2 uncorrected log2(TPM+1) | 727 | 2,755 / 359 | 16,699 / 18,128 | 225 / 79 |
| iPOP，发布的运动 RNA VST | 33 | 2,070 / 3,721 | 12,250 / 12,471 | 728 / 27 |
| FUSCC，外显子长度归一化 TPM 类值 | 258 | 2,868 / 66 | 19,062 / 19,662 | 594 / 209 |

总计 1,318 配对，2,328 个分析物身份，543 个训练支撑目标，292 个支撑且映射。90% 覆盖线在 BulkRNABert 上只纳入 FUSCC 的 258 例。评分前为验证 key mask 路线设了 85% 探索阈值，两者均纳入 DLBCL、CCLE 和 FUSCC 共 1,047 例。CCLE 上 BulkRNABert 为 87.60%，BulkFormer 为 90.76%。该兼容子集有 188 个跨源支撑分析物，其中 173 个映射 GEM。三组微阵列及 iPOP VST 输入 bulk TPM 编码器会报错。回退方案是用平台原生观测和单病例 rank 原始分支，令 bulk context 为空并显式传递覆盖。该路径需在各平台训练和校准。临床报告对超出验证分布的病例标记 OOD 或中止相应输出。

**DepMap/CPTAC/NCI-60。** DepMap 24Q2 三个发布文件 checksum 校验通过。实测 RNA/Chronos/Model 交集 **1,066** 个 ModelID，去重为 **1,026** 个有身份 donor。排除 Lung 及其跨模型 donor 后 **907** 个，对 **2,710** 个 GEM 基因有 ≥8 个测量。与 CCLE 开发精确重合 **526** 个。CPTAC 已有训练锚 PDC000125 **94** 个 RNA–TMT 蛋白病例配对，**1,871** 个 GEM 基因有 ≥8 个蛋白测量。该队列的 BulkRNABert 和 BulkFormer 位点覆盖分别为 84.23% 和 87.46%，蛋白路径优先检验后者或域内原始分支。NCI-60 原作者数据的后续发表汇编子集中，RNA TPM 与净交换匹配 **11/11** 个细胞系，均有唯一 DepMap ModelID。**20** 个胞外交换均可定位至当前 GEM，**220** 个有限值的作者单位为 mmol/gDW/hour。重复基因列排除。两个测量的同批培养基和 passage 未核实，因此这一子集只准备了身份核对，未作拟合或外部评分。 [DepMap 24Q2](https://doi.org/10.25452/figshare.plus.25880521.v1) · [CPTAC](https://doi.org/10.1016/j.cell.2020.01.026) · [NCI-60 原研究](https://doi.org/10.1126/science.1218595) · [交换数据、培养条件分析与单位脚本](https://github.com/Radboud-YuLab/FluxProfilingREGP/tree/a5b70ce87e1ffa8b801e089dc2e76ef6f8dbd49e)

## 3. 实例化参数、梯度和测量

| 可训练分量 | 轻量参考 | 强档原型 |
|---|---:|---:|
| 基因输入、GPR 和起始反应 | 52,320 | 82,048 |
| 反应、物种、区室静态增益 | 676,192 | 1,352,384 |
| 有向稀疏块和节点 FFN | 81,920 | 1,182,720 |
| 模块和概念层级 | 119,904 | 278,656 |
| 543 目标丰度、依赖、蛋白、未映射域头 | 634,470 | 843,782 |
| 合计 | **1,564,806** | **3,739,590** |

上表不计冻结 BulkRNABert 的 6,006,130 参数。Apple Silicon CPU、5 线程、FP32 COO、batch 2、1 步热身和 3 步中位数，使用合成输入、三个任务头及 AdamW。轻量档前向 0.060 s、反向 0.083 s、进程峰值 1,044 MiB。强档前向 0.254 s、反向 0.402 s、进程峰值 2,560 MiB。两者优化器约 0.003/0.007 s。强档联合 loss 的层级梯度 L2 为 4.57×10⁻⁴，关闭层级使映射输出平均绝对变化 2.36×10⁻⁴。所有动态张量在零动态输入下精确为零。测试覆盖 GPR/KO、稀疏/dense/index 前向和梯度等价、物理不变性、动态旁路、样本独立性及冻结权重加载。Apple Metal 也在设备可访问的本地运行中完成了强档 batch 1 的原生索引路由，禁用 CPU fallback。前向/反向/优化器中位 0.096/0.131/0.030 s，更新后 driver allocation 为 2,450 MiB，进程 RSS 峰值 495 MiB。这与 CPU batch 2 不是严格的设备吞吐对照。主算子约 25 GFLOPs/样本强档前向，为公式估算。集群脚本供单卡 L40S/A100 profile，CUDA 峰值与吞吐未测。 [本地 profiler](../scripts/v7_prototype.py) · [SICC 脚本](../scripts/v7_profile.sbatch)

**开发小试。** 从 526 个非 Lung、同时具备 CCLE 与 DepMap 测量的 ModelID 中按固定 seed 3019 抽 64 个不同 donor。用 48 个拟合、16 个验证。相同输入/标签涉及 28 项丰度（20 映射、8 未映射）和 32 项代谢基因依赖。每条神经路径用 8 epochs、96 次更新，相同掩码和 Huber 任务权重。没有根据验证标签选择 epoch。Ridge 仅在拟合集内选惩罚。

| 开发模型 | 丰度中位 Spearman | Chronos 中位 Spearman |
|---|---:|---:|
| 原始 RNA Ridge | 0.387 | 0.009 |
| 冻结 bulk + 无图读出 | **0.390** | **0.106** |
| 强档真实神经图 | 0.313 | 0.012 |
| 同容量重连神经图 | 0.204 | 0.010 |

真图和重连图的训练 loss 分别从 0.817 和 0.817 降到 0.433 和 0.432。真实路由相对重连的丰度差为 +0.109，尚未超过统计或无图基线。依赖先检验局部路由和靶标头的有效性。此单个开发折证实训练路径可运行。相对基线的顺序不能外推到独立研究，亦不能区分真实图收益与随机差异。训练得到的真实图 backbone 已独立导出，同一已处理输入的 backbone 重载差异为 0。含原输入标准化封装的另一次回放最大绝对差 7.16×10⁻⁷。

## 4. 完整后训练计划

| 阶段 | 冻结/训练、数据和梯度 | 输出与验收 |
|---|---|---|
| **0 · 上游** | 冻结发布编码器、基因轴、缺测策略与表达单位。按真实 TPM 和平台做引入资格检查、缓存及预训练暴露登记。 | 有效 RNA 输入、唯一基因轴和冻结缓存 receipt。先用已在完整原型跑通的 BulkRNABert，针对覆盖较好的酶蛋白域配对验证 BulkFormer。 |
| **1 · 可迁移代谢表示** | 冻结上游，更新 GPR 上下文、反应、物种、模块和概念。联合测量 LC–MS 相对丰度和 Chronos，沿物种与基因关联反应向下监督。酶蛋白有已验证配对后按学习计划加入许可的开发研究，保留不参与该监督的独立研究。用域内标准化、失配 mask 和来源收缩。对模块增加预注册的蛋白靶点聚合探针与相同覆盖对照。 | 导出不含头的 checkpoint，绑定物理/神经图与上游 SHA，从任一用户授权 RNA 取得基因、反应、物种、模块和概念。真图、容量相同重连、冻结无图与 raw Ridge 共同审查。 |
| **2 · 下游适配与独立功能迁移** | 先冻结代谢 backbone，只拟合头。在不使用该任务标签训练表示的折上检验酶蛋白、依赖或交换，并将同一 donor/系别、谱系、研究分开。必要时只更新末块或轻量适配。交换环境可查时才用新数据增加条件物理约束。 | 锁定模型、支持集、平台、来源和推理后再评分新研究。分别报告丰度、蛋白、依赖、交换，检验结构和概念是否在不同任务复用。 |

本轮的蛋白读数为相对丰度，CRISPR 为特定条件下适应度，LC–MS 为相对分析物信号。静态网络和条件可行流属于不同数据合同。完整训练和新独立验证须继续评审。本轮可复用 checkpoint 的加载器见 [FrozenRepresentation](../metacompass/v7_checkpoint.py)。

## 5. 重放

```bash
python -m scripts.v7_prototype profile --root PROJECT_DATA_ROOT \
  --capacity expressive --batch-size 2 --out PROFILE.json
python -m scripts.v7_prototype audit --root PROJECT_DATA_ROOT --bulk BULK_DIR \
  --bulkformer-vocab LATEST_DIR/gene_vocab.csv --chronos CRISPRGeneEffect.csv \
  --audit-protein --nci-source FLUXPROFILINGREGP_DIR --out COMPATIBILITY.json
python -m scripts.v7_prototype pilot --root PROJECT_DATA_ROOT --bulk BULK_DIR \
  --bulkformer-vocab LATEST_DIR/gene_vocab.csv --chronos CRISPRGeneEffect.csv \
  --samples 64 --batch-size 4 --epochs 8 --out PILOT.json
python -m pytest tests/test_v7_prototype.py
```

PROJECT_DATA_ROOT 指现有 v6 研究资料目录。审计可加 --prepare-functional LOCAL_DIR 生成只供本机使用的 DepMap 和 CPTAC 配对包。工作区的本地原型产物在 artifacts/metabolic-v7-prototype/。 [可选 bulk 依赖](../requirements-v7.txt) · [机器可读运行结果](metabolic-v7-prototype-results.json)
