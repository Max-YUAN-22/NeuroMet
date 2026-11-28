# OpenFISH Ridge benchmark and next experiment

## Completed technical experiment

We used the two paired [OpenFISH sections](https://zenodo.org/records/17659890) verified in the [file audit](openfish-pair-audit.json). Each section has 99 targeted RNA features and 1,000 shared MALDI m/z features. The target is the natural log of one plus each ion intensity divided by its associated sampling area.

For each section we held out each of four contiguous coordinate quadrants. We excluded training-side points in a buffer of 4% of each axis span around the held quadrant and repeated the experiment at 8%. Each Ridge model used standardized features fitted on the training rows, an unpenalized intercept and fixed alpha 100. The coordinate model used the two coordinates and their degree-two terms. The reference was the training mean for each ion. For every ion we summed squared errors over the four held blocks, divided by the corresponding squared error of the reference, and reported the median relative reduction across ions.

| Model | 5xFAD, 4% | Control, 4% | 5xFAD, 8% | Control, 8% |
| --- | ---: | ---: | ---: | ---: |
| Coordinate Ridge | −5.9% | −7.1% | −12.9% | −11.3% |
| RNA Ridge | +1.9% | +6.2% | +1.4% | +5.9% |
| RNA plus coordinate Ridge | +1.8% | −1.5% | +0.3% | −3.3% |

RNA Ridge led the tested baselines in both sections at both buffer widths. The study compares within-section prediction of ion intensities, with one specimen label per genotype and a narrow targeted panel. A larger cohort paired by animal is needed to evaluate spatial model performance for chemically identified lipids.

Run the [benchmark script](../../scripts/benchmark_openfish_spatial_ridge.py) with the four files in the [file audit](openfish-pair-audit.json). Pass `--source-dir` and `--output`; set `--buffer-fraction 0.08` for the alternate buffer. [4% results](openfish-ridge-4pct.json) · [8% results](openfish-ridge-8pct.json).

## Proposed experiment with independent animals

| Component | Operational design |
| --- | --- |
| Assay and inclusion | Per animal, inventory genotype, age, section ID, run, region, plaque mask, matched RNA and MSI, compound annotation confidence and missingness. Prioritize matched thalamus and primary somatosensory cortex. Request iMIST metadata before choosing the final analysis cohort. |
| Primary chemistry | Lock the analyte list and chemical identity level before evaluation. Use GM2 and GM3 as initial candidates where supported by MS/MS or a reference standard. Treat unmatched or ambiguous species as separate exploratory signals. |
| Biological test | Estimate the region-by-RNA program interaction on measured lipids after accounting for plaque load, glial proportions, age and technical batch. Use animal-level variation for uncertainty. Test whether the interaction persists when plaque distances or registration margins vary. |
| Prediction comparison | Compare region and pathology baseline, RNA Ridge, GPR pathway features, and a spatial model on identical targets and test animals. Fit normalization, feature selection and tuning inside training animals. Use matched held-out animal MAE as the main prediction metric, then report paired animal-level uncertainty and target coverage. |
| Decision after data intake | Use plausible animal-level variance and analyte coverage to design independent validation. If the paired data permit only descriptive within-section evaluation, obtain additional animals before prioritizing a model. |

Sources: [OpenFISH](https://doi.org/10.1016/j.neuron.2026.09.007), [iMIST](https://doi.org/10.64898/2026.01.23.701345), [prior plaque neurolipidomics](https://www.nature.com/articles/s41467-025-65956-w).
