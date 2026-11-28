# Plaque region and independent bulk RNA pilots

## Local plaque-index contrasts

We joined GEO logCPM expression for the existing 19-gene panel to 1,944 annotated AD spots from the four SpaTemGRN representative sections. Within each section and exact anatomical label with at least 12 spots, we compared the highest and lowest plaque-index quartiles. This yielded 38 eligible section-region groups. We repeated the description with 20% and one-third tails and retained the full group-level output. Program scores report equal means of the individual gene contrasts. A positive estimate indicates higher RNA in spots with higher plaque index within the same section and region.

Selected 18-month examples from section `N04_E1` illustrate the regional spread. These examples were selected after inspecting the descriptive results.

| Region | Total spots | Complement RNA | Lysosome/ganglioside RNA |
| --- | ---: | ---: | ---: |
| Thalamus (TH) | 114 | +0.48 | +0.41 |
| Primary somatosensory area (SSp) | 18 | +0.21 | −0.29 |
| Fiber tract (FB) | 59 | +0.34 | +0.73 |

Values are high minus low mean logCPM. Thalamus shows the same direction for both programs at all three tail definitions. In SSp the lysosomal program is lower at all three definitions, with four spots in each quartile. Fiber tract lysosomal RNA remains higher at all three definitions, while the complement estimate crosses zero. One section per age, spatial autocorrelation and cell composition constrain the interpretation. The pilot uses a plaque **index** and does not estimate physical distance. Plaque-neighborhood claims require independent animals, direct spatial registration and adjustment for glial composition. RNA changes identify candidates for direct lipid measurement and do not determine concentration, cell-intrinsic activity or flux. [Original GSE152506 study](https://doi.org/10.1016/j.cell.2020.06.038) · [SpaTemGRN annotations](https://github.com/yibingjiang/SpaTemGRN/tree/596ff07603e4bed7c3759d5f8f9be0cbe02da99c/GSE152506_alzheimer_mouse_data)

## Independent 5xFAD bulk RNA comparison

The separately collected [GSE168137 series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE168137) contains 192 cortex/hippocampus libraries across 96 paired tissue IDs. We joined counts to GEO metadata using animal suffix, tissue, age and sex, then compared strain independently. Count headers and GEO SOFT disagree on strain for the hippocampal library of animals `299` and `377`. We excluded both tissues from those animals and analyzed 188 libraries across 94 paired groups. We used GENCODE M21 for the panel's symbol-to-Ensembl mapping and computed sex-stratified, age-matched differences in average log2(CPM + 1). [5xFAD phenotyping study](https://www.nature.com/articles/s41597-021-01054-y) · [GENCODE M21](https://www.gencodegenes.org/mouse/release_M21.html)

Complement and lysosome/ganglioside program contrasts are positive in both tissues and both sexes at all four sampled ages. At 18 months, sex-stratified complement differences are +1.31 to +1.73 in cortex and +1.75 to +2.06 in hippocampus. Lysosome/ganglioside differences are +0.70 to +0.78 and +0.81 to +1.02, respectively. These are descriptive cross-sectional differences with unequal sample sizes in some strata. Bulk RNA supports the cross-model direction while plaque localization and chemical validation require their own measurements.

## Implication for the experiment

Test whether local coupling between complement RNA and **measured gangliosides** differs by region and by glial composition. Compare within-region effects in held-out animals and ask whether RNA plus spatial context improves prediction of preselected measured ions or compounds over region-only, RNA Ridge and GPR baselines. The 2020 study already characterized plaque-induced genes in this series, so the pilot is a reproducible check and the region contrast is a hypothesis for independent testing. [Biology and prior art](biology-and-validation.md)

## Reproduce

```bash
python3 scripts/summarize_plaque_regions.py \
  --logcpm /path/to/GSE152506_logCPM_counts.txt.gz \
  --geo-soft /path/to/GSE152506_family.soft.gz \
  --ad-metadata /path/to/ad_pig_meta.csv \
  --output /path/to/plaque-region-pilot.json

python3 scripts/summarize_5xfad_bulk_panel.py \
  --counts /path/to/GSE168137_countList.txt.gz \
  --geo-soft /path/to/GSE168137_family.soft.gz \
  --gencode-gtf /path/to/gencode.vM21.annotation.gtf.gz \
  --output /path/to/5xfad-bulk-panel.json
```

Input checksums and all aggregated contrasts are in the [plaque RNA results](plaque-region-pilot.json) and [bulk RNA results](5xfad-bulk-panel.json).
