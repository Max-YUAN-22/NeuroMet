# v1.2 复建与验证

从 PR #25 的核心和学术父语料开始。使用 `metacompass.expanded_v12_cell_metabolites` 恢复作者的原始 LC–MS 峰及候选 RNA 配对。CCLE 与 Cherkaoui 的候选审计入口都保留原始观测掩码。可训练的 Cherkaoui 标签使用独立发布的 ETH 原始 mzTab。作者 ZIP 的 MD5 和固定 mzTab SHA-256 位于 `metacompass.expanded_v12_ethz`，也可使用已复核的首成员精确字节范围、原成员 CRC 和 SHA-256。

| 源 | 入口 |
| --- | --- |
| CCLE 与 Cherkaoui 原工作簿、DepMap 和 Sanger RNA | `python -m metacompass.expanded_v12_cell_metabolites --help` |
| ETH 原始 MS1 峰 | `python -m metacompass.expanded_v12_ethz --help` |
| CPTAC AML、STAD 和 non-ccRCC | `python -m metacompass.expanded_v12_cptac --help` |
| 19 个 CAMP／UnitedMet 队列和微阵列开发轨 | `python -m metacompass.expanded_v12_camp --help` |
| 正交功能测量包 | `python -m metacompass.expanded_v12_functional --help` |
| 原生交换速率验证 | `python -m metacompass.expanded_v12_exchange --help` |

构建脚本中列出了所需的私有输入目录。核心和学术版的监督候选先分别构建，用其 `prepared/manifest.json` 和 `registry/protected_donors.csv` 执行 `metacompass.v8_tahoe_matched prepare`。使用原 14 板输入、原先和现行的相同身份映射、`--exclude-inner --panel-held-plates 13 14`，输出到对应的 `tahoe-core` 及 `tahoe-academic`。使用最终新目录重建两版。新 Tahoe 包的 downstream prepared SHA-256 必须等于对应的发布矩阵。旧 Tahoe 和其他扰动条件原样继承作为父版参考。

```bash
v1=artifacts/expanded-corpus-v1/MetaCOMPASS_Expanded_Corpus_v1
v11=artifacts/expanded-corpus-v11/MetaCOMPASS_Expanded_Corpus_v1.1
work=artifacts/expanded-corpus-v12
for edition in core academic; do
  suffix=
  [ "$edition" = academic ] && suffix=_Academic
  opt=()
  [ "$edition" = academic ] && opt=(--academic)
  python -m metacompass.expanded_v11_ledger --parent "$v11$suffix" --revision v1.2 \
    --decisions docs/expanded-corpus-v12/admission_decisions.json --output "$work/ledger-$edition" "${opt[@]}"
  bash scripts/build_expanded_corpus_v12.sh "$edition" "$v11$suffix" "$v1" "$work" \
    "$work/MetaCOMPASS_Expanded_Corpus_v1.2$suffix"
done
bash scripts/v12_aux_ablation.sh "$work/MetaCOMPASS_Expanded_Corpus_v1.2" "$work/rebuild-ablation"
```

消融命令默认是短程 CPU pilot。正式运行须预先锁定 BulkFormer、GPU、预算、重复种子、评估子集及开发目标阈值。模型选择只读取 donor-disjoint 内层开发，历史与锁定保留集保持外部。四个排行榜记录所选代谢检查点；不同组别只在完成共同评价任务时进入该排行榜。所有正式比较应同步保留训练曝光量和算力计量。
