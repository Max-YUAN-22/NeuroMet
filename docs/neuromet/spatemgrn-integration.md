# Using Meta-COMPASS and SpaTemGRN for NeuroMet

## What can be reused now

NeuroMet contains the original Meta-COMPASS code and history. Its RNA Ridge, GPR/Human-GEM and neural components provide candidate implementations and matched baselines. They were developed/evaluated outside Alzheimer brain tissue; neither their trained parameters nor their reported performance transfer automatically. Existing `fit_predict` methods require measured metabolite targets `y` and biological donor identifiers. GSE152506 supplies no metabolite targets; the original study reports 12 mice, but GEO SOFT lacks an explicit section-to-animal field.

SpaTemGRN's [paper](https://doi.org/10.64898/2026.07.28.738702) and [MIT-licensed code](https://github.com/yibingjiang/SpaTemGRN) supply a spatial-temporal GRN reference, processed 56-gene expression and metadata for eight selected GSE152506 sections. Its two-stage conditional VAE first learns a global putative network, then estimates target-specific networks using spatial and earlier-stage weighting. Its reported edges are oriented statistical dependencies, not causal regulation. Its age series consists of different animals/sections, not longitudinal observations of the same brain.

The paper's 6-month global expression anomaly and spatially guided correction require an explicit sensitivity analysis. Any correction fitted with held-out sections or GSE174321 cannot be presented as an untouched external evaluation. The reported complement/glia edges are biological hypotheses and potential stratification variables, not metabolite ground truth.

## Verified data bridge

The GEO raw count file contains all 20 sections and 47,298 gene columns, with 958 grid rows per section, including non-tissue positions. GEO's published filtered logCPM file contains **10,327 tissue spots and 46,455 gene columns** across the same 20 sections. SpaTemGRN's eight-section processed 56-gene panel is an exact selected-spot subset of that filtered matrix (3,995 spots). Thus the filtered GEO logCPM matrix is the starting *full-gene RNA* input for a NeuroMet adapter; the 56-gene panel is for GRN comparison and plaque context only. None of these files measure metabolites.

Run the source audit after separately downloading the files at the URLs pinned in `configs/neuromet/gse152506_sources.json` and checking out the pinned SpaTemGRN commit:

```bash
python3 scripts/audit_gse152506.py \
  --spatemgrn-dir /path/to/SpaTemGRN/GSE152506_alzheimer_mouse_data \
  --geo-soft /path/to/GSE152506_family.soft.gz \
  --raw-counts /path/to/GSE152506_raw_counts.txt.gz \
  --logcpm /path/to/GSE152506_logCPM_counts.txt.gz \
  --output /path/to/gse152506_audit.json
```

The script verifies file checksums, GEO slide metadata, selected spot IDs, ages, genotypes, coordinates, gene-panel membership and matrix row coverage. It audits structure and joins, **not** every expression value or normalization formula. Keep source matrices outside Git and record any downstream filtering and transformation separately.

## Next analysis gates

1. Confirm the 12 inferred animal groups from section-name prefixes against the original study's Table S1 before defining animal-level train/test splits. The 6M/12M groups each have one animal per genotype, so even a confirmed map will not make those ages suitable for within-stage population inference. Until then, use GSE152506 for descriptive maps and preprocessing development only.
2. Build a mouse-gene to metabolic-reaction mapping with pinned identifiers and orthology rules; preserve unmapped genes and metabolites in the coverage report. Train any mapping or normalization inside folds.
3. Acquire measured brain metabolomics or lipidomics with compatible species, region/stage, sample identity, and chemical annotation. If only bulk tissue is available, compare at the matched animal/region level, not per spot.
4. Pre-register identical held-out units and measured targets for age/region-only, RNA Ridge, GPR/pathway, and adapted neural comparisons. Report calibration, target coverage, animal-level uncertainty and external replication.
5. For a *Nature Machine Intelligence* submission, show a substantive generalizable learning contribution beyond an AD application: a leakage-safe spatial/temporal biochemical model, ablations against strong methods, robustness across datasets and AD models, and measured-metabolite gains. Only claim therapeutic targets after independent biology and perturbation.

Preserve the Meta-COMPASS import provenance and collaborators' rights. SpaTemGRN code is MIT licensed, while its preprint is distributed under CC-BY-NC-ND; cite the paper and do not treat its text or figures as reusable code assets.
