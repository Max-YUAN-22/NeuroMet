# GSE152506 cross-sectional stage panel: first descriptive pass

**Status:** exploratory RNA summaries from the published filtered logCPM file, not time-series forecasting, metabolite prediction, significance testing or a biological mechanism claim. Reproduce with `scripts/summarize_stage_panel.py`; the [machine-readable output](gse152506-stage-panel.json) preserves section values, source checksums and limitations. The gene panel was specified in `configs/neuromet/stage_gene_panel.json` from the prior biological hypotheses.

```bash
python3 scripts/summarize_stage_panel.py \
  --logcpm /path/to/GSE152506_logCPM_counts.txt.gz \
  --geo-soft /path/to/GSE152506_family.soft.gz \
  --output /path/to/gse152506-stage-panel.json
```

## Design and calculation

The GEO series contains 20 sections / 10,327 tissue spots. Section counts by genotype are 4 AD + 4 WT at 3 months, **1 + 1 at 6 months**, **1 + 1 at 12 months**, and 4 + 4 at 18 months. For each gene and section, the script calculates spot mean, median and fraction above zero from GEO's logCPM file. It then averages section means with equal section weight within each age/genotype cell. Values below are AD minus WT differences in those *section means on the supplied logCPM scale*; they are not log fold changes. No spot-level tests or unverified animal-level tests were run.

| Gene | 3M AD − WT | 18M AD − WT | Interpretation boundary |
| --- | ---: | ---: | --- |
| C1qa | +0.12 | +2.32 | Late complement RNA separation; the SpaTemGRN early **edge** is a different statistic from mean expression. |
| C4b | +0.00 | +2.60 | Same distinction between an inferred dependency and abundance. |
| Gfap | +0.11 | +2.58 | Consistent with a late glial RNA program, not an astrocyte count or protein assay. |
| Hexa | −0.28 | +1.72 | Late lysosomal RNA separation; ganglioside chemistry was not measured in GSE152506. |
| Hexb | +0.20 | +1.89 | Same measurement boundary. |
| Ctsa | −0.30 | +1.29 | Same measurement boundary. |
| Trem2 | +0.09 | +2.41 | Glial marker RNA, not proof of pathway direction. |
| Ugt8a | +0.74 | +0.53 | Whole-section average cannot test the reported white-matter-specific Ugt8a–GalCer effect. |
| Mbp | +0.48 | +0.21 | May reflect tissue composition; does not quantify myelin integrity. |
| Syp | −0.19 | +0.37 | **A higher whole-section Syp RNA value at 18M does not support a simple global synaptic-loss transcript claim.** Synapse number/function require direct readouts and region/cell adjustment. |

At 18M, each of the four AD section means exceeds each of the four WT section means for C1qa, C4b, Gfap, Hexa, Hexb, Ctsa and Trem2. This is a descriptive range check, not a population-level effect estimate. It does not establish that the sections correspond to eight independent animals; GEO SOFT lacks explicit animal IDs. The 6M and 12M cells have no within-cell section replication, and SpaTemGRN reports a 6M expression anomaly and applies a correction. We leave those ages in the JSON for transparency but do not interpret their between-genotype differences here.

## Decisions from this pass

1. Take complement/lysosome programs into **region-stratified, animal-resolved** follow-up, with plaque burden and cell composition controls. A global slide mean is insufficient for the spatial mechanism.
2. Keep white-matter Ugt8a/GalCer and synaptic injury as independent readouts. The present whole-slide RNA summary does not validate either.
3. Do not use age classification from these sections as a proxy for prognosis. Prospective risk needs baseline and later outcomes from the same individuals or a correctly linked longitudinal cohort.
4. Compare uncorrected and training-only corrected expressions as a sensitivity analysis once a valid biological-unit split is available. Do not use the 6M correction to create a desired trajectory.

Source: [GSE152506 GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152506); [SpaTemGRN preprint](https://doi.org/10.64898/2026.07.28.738702). The [biological prior-art ledger](biology-and-validation.md) separates these exploratory RNA patterns from published lipid and perturbation evidence.
