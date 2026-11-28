# CosMx public-data pilot

GSE318590 and GSE263791 contribute eight and two GEO captures, respectively. The pilot used validated expression, cell metadata and FOV coordinate archives from all ten. All 32 downloaded GEO supplementary gzip archives, including two composite-image archives, passed CRC validation. The GSE318590 Seurat object also passed the author-published MD5 check (`bb652509844ea59cdec22ed3cc117aa4`).

## Biological units and scores

Each capture contains two mice according to GEO and has two tissue groups in slide coordinates. Single linkage separated those groups (largest to penultimate merge distance ratio 2.70–13.78). The anonymous A/B labels are inferred mouse sections. The GSE318590 A/B labels map one-to-one onto all 16 author animal IDs. GSE263791 animal IDs remain inferred from tissue geometry. Early data passed the 20-transcript and positive, bounded-cell-area screen for 178,353 cells. Both datasets used marker-defined glial classifications, requiring at least two detected identity markers and separation from the next score. The identity markers exclude measured members of the three outcome scores. Compare the analysis with the sensitivity that omits C1qb and C1qc from cell typing.

The frozen panel is reduced to assayed genes. The complement score uses C1qa and C3. The glial lipid-state score uses Apoe, Trem2, Gfap and Ugt8a. Hexb is the sole measured member of the predefined lysosome/ganglioside genes. RNA scores measure expression at the CosMx panel's coverage.

## Results and interpretation

- In GSE318590, the App minus WT early mouse-average microglial lipid-state score was +0.741 at 3–4 months and +1.616 at 6–8 months. Hexb was +0.483 and +1.254, respectively, on the log2(CPM + 1) scale. Each genotype by age group has four inferred mouse sections, and capture/run is confounded with genotype. Omitting C1qb and C1qc from cell typing preserved both early directions. The independently extracted author metadata joined to 178,275 cells from the GEO count tables over all 16 mice. With the author microglial labels, lipid-state differences were +0.787 and +1.525 at 3–4 and 6–8 months, and Hexb differences were +0.410 and +1.270. The main figure uses these author-labelled effects. The results are cross-sectional direction checks.
- In GSE263791, we used the released cell-level mean MOAB-2 staining intensity and local centroids. The deposited RGB images map red convincingly to GFAP and blue to DAPI, and the Aβ channel could not be identified reliably from their color composite. High-intensity seed cells must exceed the 90th percentile in the field and the 80th percentile in the capture and have three other seed cells within 32 µm. Compare the same cell class within a FOV at 2–35 µm versus 55–120 µm from the nearest seed centroid. Exclude high-intensity seed and candidate cells from both groups. These distances relate to the native MOAB-2 signal proxy. Named anatomical region joins and distances to exact plaque borders require a separate annotation. Each eligible FOV has at least two cells per side, and each animal effect includes at least three fields and 12 cells per side. The gene rate ratio sums matched counts after giving near and far the same effective exposure within each field, then uses a 0.5 pseudocount. Panel scores average gene log2 rate ratios.
- Three mice meet microglial sample thresholds and all four meet astrocytic thresholds. Microglial lipid-state contrasts are +0.063, +0.481, and +0.515. Negative probe contrasts are +0.087, +0.221 and +0.491 in the same units; Hexb directions vary. Trimming the top decile of negative-probe rate and changing the distance windows preserve positive lipid-state contrasts in those three mice. At the 95th-percentile seed threshold, 3 of 4 mice show positive microglial lipid-state contrasts. The astrocytic Hexb direction changes with the seed threshold. The alternative microglial classification omitting C1qb and C1qc leaves too few matched cells for a late animal effect. Local transcript detection, cell typing and the spatial definition constrain the pilot's interpretation. No p-values were calculated.

## Reproduce

The [Figure 1 preview](figures/NeuroMet-Figure1.png), [vector PDF](figures/NeuroMet-Figure1.pdf), [caption](figures/NeuroMet-Figure1-caption.md) and [derived tables](results/cosmx/) accompany these results. Install NumPy, pandas, SciPy, Matplotlib and Pillow. Reading the Seurat file directly also requires `rdata` and enough memory to parse the serialized object. The same option accepts an exported `meta.data` CSV.

```bash
python3 scripts/run_cosmx_neuromet_pilot.py \
  --data /path/to/geo_cosmx \
  --soft-dir /path/to/geo_family_soft_files \
  --author-annotations /path/to/GSE318590_seu_object_fin.rds \
  --output /path/to/results

python3 scripts/render_cosmx_figure1.py \
  --data /path/to/geo_cosmx \
  --results /path/to/results \
  --output /path/to/figures
```

Late sensitivity runs use `--part late --quantile .95`, `--part late --trim-negative` and `--part late --near 30 --far 65` in separate output directories. Marker sensitivity uses `--omit-complement-markers`. GEO supplements should retain the original file names. Keep the expression and image files outside Git.

Sources [GSE318590](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE318590), [early study and code](https://doi.org/10.1038/s41467-026-69866-3), [GSE263791](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263791), [late study](https://doi.org/10.1016/j.celrep.2024.114216).
