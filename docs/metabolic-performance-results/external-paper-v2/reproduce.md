# Reproduce the fitting-only work

Use the existing v1.2 open-core release, v1.2 scope, v1 pathway and MetaRidge predictions, and the Human-GEM version referenced by the published benchmark. Each command writes to a private working directory. The release and scope remain frozen.

```sh
python -m metacompass.metabolic_gpr_v2 \
  --release "$RELEASE" --scope "$SCOPE" --mapping "$MAP" --gem "$GEM" \
  --previous "$PREVIOUS_BENCHMARK" --out "$PRIVATE_OUT/gpr-v2"
python -m metacompass.metabolic_gpr_v2_scoring \
  --release "$RELEASE" --scope "$SCOPE" --mapping "$MAP" \
  --predictions "$PRIVATE_OUT/gpr-v2" --out "$PRIVATE_OUT/mapped-contrasts.json"
python -m metacompass.metabolic_paper_gpr \
  --release "$RELEASE" --scope "$SCOPE" --mapping "$MAP" --gem "$GEM" \
  --out "$PRIVATE_OUT/frozen-witness"
```

Metadata audit and upstream replay use local copies of the identified original resources. Point `GAZE_RELEASE` at the extracted `reproducibility` directory. The GAZE replay uses PyTorch, anndata, MuData and the author's graph dependencies. The UnitedMet replay uses the official repo root on PYTHONPATH alongside PyTorch, Pyro, pandas and its other dependencies. Never substitute a raw protected truth file for the dummy/rehearsal inputs.

```sh
python -m metacompass.metabolic_external_audit \
  --release "$RELEASE" --mapping "$MAP" --renal "$UNITEDMET_MATCHED" \
  --gaze "$GAZE_RELEASE" --nci "$NCI_PRIVATE_CROSSWALK" --nci-public "$NCI_MATHE_REPO" \
  --ccle "$CCLE_ACCESS_AUDIT" --nci-audit "$FUNCTIONAL_V12_AUDIT" \
  --out "$PRIVATE_OUT/exposure.json"
python -m metacompass.metabolic_external_replay gaze \
  --gaze "$GAZE_RELEASE" --out "$PRIVATE_OUT/gaze-rehearsal.json"
python -m metacompass.metabolic_external_replay unitedmet \
  --release "$RELEASE" --scope "$SCOPE" --out "$PRIVATE_OUT/unitedmet-rehearsal.json"
Rscript scripts/metabolic_corto_rehearsal.R "$PRIVATE_OUT/corto-rehearsal.json"
```

Pinned repositories and release sources

- UnitedMet `a9a5a5c3d8980eab90843d47d3e7d32948e319fc`, author data record 11286535. [Code](https://github.com/reznik-lab/UnitedMet/tree/a9a5a5c3d8980eab90843d47d3e7d32948e319fc) · [Data](https://zenodo.org/records/11286535)
- GAZE `f8e6ecfd2f220a22890ed2a7769e6f50db12a905`, release v2026.11.11, inference package v0.2.2. [Release](https://github.com/nrclaudio/gaze-reproducibility/releases/tag/v2026.11.11)
- Metab8D `5cf3ebe19cd6f1f640da6e29ec66b3a55aba1a0a`. [Code](https://github.com/sriram-lab/Metab8D/tree/5cf3ebe19cd6f1f640da6e29ec66b3a55aba1a0a) · [Author data and models](https://zenodo.org/records/20100481)
- corto R package 1.4.0 at `132dcc6cfc571301ecdd3d3af50c9bab83fc3ca4` and Mathe NCI-60 metadata. [Corto code](https://github.com/federicogiorgi/corto) · [Mathe metadata](https://github.com/Mathelab/NCI60_GeneMetabolite_Data)

## Preflight and authorized execution

```sh
python -m metacompass.metabolic_paper_evaluate preflight \
  --config configs/metabolic-paper-external-v2.json \
  --lane true_external_transfer --study RC18
python -m metacompass.metabolic_paper_evaluate preflight \
  --config configs/metabolic-paper-external-v2.json \
  --lane paper_native_retraining --study RC18
```

The final plan has phase `approved_frozen`. Its private authorization record requires `project_authorization_ref`, `frozen_config_sha256`, ordered pairs in `authorized_evaluations`, and `input_sha256`. Bind the named roles `query_rna`, `query_truth`, plus `frozen_model` for D1 or `reference_pairs` for D2. Where applicable bind `native_prior` and `author_predictions`. Leave `rank_only` true unless externally calibrated assay units are compatible and fixed by the protocol. Record verified absolute units in `verified_common_assay_units`. The final plan must provide UnitedMet `frozen_rotation_settings` with `latent_dimension`, `max_steps`, `posterior_draws`, and `seed` for each approved rotation.

Private NPZ inputs use explicit named arrays and no pickled objects. The RNA packet uses `x, genes, donor, sample, study, rna_units`. The reference packet adds `y, targets, assay_units`. The final outcome packet uses `y, targets, donor, sample, study, assay_units`. The optional author packet contains `sample, targets` and one array per method, with absent forecasts represented by NaN. Use separate approved packets for authors' release scoring and the fixed shared chemistry comparison. An authorized D2 `native_prior` JSON contains the exact ordered `gene_axis`, `target_axis`, mapped `targets`, per-target `gpr_trees`, and reaction `degree` from the fixed registry.

After authorization only, the two-stage entry point is

```sh
python -m metacompass.metabolic_paper_evaluate predict \
  --config "$APPROVED_PLAN" --authorization "$AUTHORIZATION" \
  --lane "$LANE" --study "$STUDY" --query "$QUERY_RNA" --model "$APPROVED_MODEL_OR_REFERENCE" \
  --out "$PRIVATE_PREDICTIONS"
python -m metacompass.metabolic_paper_evaluate score \
  --config "$APPROVED_PLAN" --authorization "$AUTHORIZATION" \
  --lane "$LANE" --study "$STUDY" --truth "$QUERY_TRUTH" --out "$PRIVATE_PREDICTIONS"
```

The D1 serializer reads a fit-only reference packet and the frozen chemistry plan via `metacompass.metabolic_paper_gpr.freeze`. The gzip table published with this report contains only aggregate assay-coordinate scores. The per-donor predictions, exact crosswalks and trained coefficients remain private.
