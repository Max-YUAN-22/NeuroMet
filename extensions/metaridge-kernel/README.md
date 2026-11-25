# MetaRidge follow-up experiments

Does adding a frozen BulkFormer representation to bulk RNA improve metabolite prediction for new donors? We trained on 28 Washington left-ventricle donors and locked forecasts for 16 independent Sydney donors. Training chose zero embedding weight on both ion panels. Every Sydney forecast therefore equalled the Raw RNA Ridge forecast.

**给队友的速读**　PR #26 完成了 ProgramHub、MetaRidge 和 Ridge 的课程基准。这里补做了同等正则化下的核对照、真实队列验证，以及对结果来源的诊断。悉尼是一次外部验证，正、负离子面板使用同一批 16 位供体。

## What changed after PR #26?

The team’s positive GAZE result came from **RNA-only MetaRidge** on a donor-resolved, cohort-only comparison (Δρ +0.02269). This follow-up tests the **frozen BulkFormer** variant. We used the same Ridge penalty, matched the scale of the kernels and selected weights using training donors only. [Original course results](https://github.com/Jerrist00741/MetaCOMPASS/blob/5ebb8d65f0b9169f0d487d8845b8253d9538e507/course_benchmark/RESULTS.md)

| Experiment | What we found |
| --- | --- |
| Archived fits and simulated controls | Only 6 of 27 archived panel-by-fold fits chose a nonzero BulkFormer weight. Across five simulated seeds, an added view with a planted interaction increased median ρ by 0.636. Duplicating the RNA view gave zero gain. |
| CAMP breast cancer | With 46 training and 17 development donors, adding an RNA-only RBF kernel changed specimen-level mean ρ by +0.00137 (paired 95% CI −0.00383 to +0.00633). |
| Within Washington | For 230 positive-ion targets in 28 left-ventricle donors, fusion minus Ridge was −0.0168 with versioned gene IDs and +0.0021 with stable IDs. Both intervals included zero. |
| Washington → Sydney | With the latest checkpoint, fusion and Ridge had identical predictions for all 13 positive- and 14 negative-ion targets. Mean target-wise ρ was 0.1514 and 0.0652, respectively. |
| Post hoc checks in Sydney | The paper’s 147M checkpoint selected weight 0.25 for positive ions; Δρ versus Ridge was −0.0355 (95% CI −0.1017 to +0.0330). For the latest fit, centring ranks within age-by-sex groups reduced positive-ion ρ from 0.1514 to 0.0127 (exact two-sided permutation P = 0.892). |

Sydney tests a readout fitted in Washington. An external test of the original v1.2 fitted model still requires the original fitting matrix and scope. Membership of the latest encoder’s pretraining set remains unverified.

## Inspect the results

- **Model comparison.** See the training-weight curves, paired intervals and all 27 metabolite estimates. [Figure 1](figures/Fig_1.svg) · [Figure legend](figures/Fig_1-legend.md)
- **Age and sex diagnostic.** Compare all 13 positive-ion metabolites before and after within-group centring and inspect the exact permutation distribution. [Supplementary figure](figures/Extended_Data_Fig_1.svg) · [Figure legend](figures/Extended_Data_Fig_1-legend.md)
- **Check the numbers.** From the repository root, run `python3 extensions/metaridge-kernel/figures/summarize.py`. It reads the included CSVs and requires only Python’s standard library. [Source tables](figures/)
- **Rerun the methods.** The research code, tests and dated analysis decisions are available as 28 commits on top of PR #26. The instructions use a separate checkout. [Reproduction guide](reproduce/README.md)

The public data come from the [CAMP release](https://zenodo.org/records/7874228), [Washington RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334029), [Washington metabolomics](https://www.metabolomicsworkbench.org/rest/study/study_id/ST005210/summary), [Sydney RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263566) and [Sydney metabolomics](https://doi.org/10.21228/M8N42X).
