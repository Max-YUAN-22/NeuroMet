# v1.2 统计基准与外部方法

以下为冻结历史开发集。代谢物与脂质采用同一目标面板，UnitedMet 单列为转导参考。

| 方法 | 代谢物 | 脂质 | M |
|---|---:|---:|---:|
| Raw RNA Ridge | 0.18027 | 0.23121 | 0.19555 |
| Elastic Net | 0.15805 | 0.21746 | 0.17587 |
| Raw RNA MLP | 0.13929 | 0.16037 | 0.14561 |
| Frozen BulkFormer + Ridge | 0.18063 | 0.15385 | 0.17260 |
| Frozen BulkFormer + MLP | 0.09798 | 0.07531 | 0.09118 |
| Raw RNA + Frozen BulkFormer 双核 Ridge | 0.18434 | 0.22009 | 0.19506 |
| Raw RNA 线性或 RBF Ridge | 0.18058 | 0.22991 | 0.19538 |
| Ridge + 交叉拟合神经残差 | 0.18011 | 0.21925 | 0.19185 |
| RNA Skip + Direct | 0.16563 | 0.18794 | 0.17232 |
| UnitedMet，转导 | 0.17229 | 0.27536 | 0.20321 |

冻结 BulkFormer 使用官方 epoch-20，在 GPU 上提取 362 条符合划分的 RNA。表中的冻结表示将实测基因向量平均成 768 维。逐面板及目标分层见机器可读文件。 [统计、模型与外部方法结果](results/legacy-statistical-and-external.json)
