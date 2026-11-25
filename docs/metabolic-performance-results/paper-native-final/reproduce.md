# Run the paper benchmark

Use the existing RNA packets, original matched data, GPR prior, sealed GAZE forecasts and author code. The [config](../../../configs/metabolic-unitedmet-paper-native-final.json) specifies the four reference rotations, published latent dimensions, evaluation budget and eligible GAZE nodes. All paths in the example point to local/private study artifacts. The benchmark uses no additional permissions machinery.

## UnitedMet

Add the pinned UnitedMet repository to `PYTHONPATH` in a working PyTorch/Pyro environment. Use `predict` for the four rotations in each scope. The runner only loads the three reference assays for the current query. Ridge, GPR and RNA-view MetaRidge select their fit settings inside those reference samples. The final scorer waits for all eight forecasts to exist.

```sh
for scope in paper_specimen strict_donor; do
  for query in CPTAC CPTAC_val RC18 RC20; do
    python -m metacompass.metabolic_unitedmet_native predict \
      --scope "$scope" --query "$query" --plan "$PLAN" --threads 4 \
      --inputs "$PRIVATE/renal-rna-final" --prior "$PRIVATE/renal-prior.json" \
      --author-map "$AUTHOR_MAP" --assays "$MATCHED" --outputs "$PRIVATE/predictions"
  done
done
for scope in paper_specimen strict_donor; do
  python -m metacompass.metabolic_unitedmet_native score \
    --scope "$scope" --plan "$PLAN" --inputs "$PRIVATE/renal-rna-final" \
    --prior "$PRIVATE/renal-prior.json" --author-map "$AUTHOR_MAP" \
    --assays "$MATCHED" --outputs "$PRIVATE/predictions"
done
```

Use the same run directory to recover unfinished predictions. Each run saves the UnitedMet posterior mean and learning curve before the comparator fits. Completed forecasts and final score files are protected from overwrite. A changed modeling protocol belongs in a new directory and cannot serve as independent confirmation on the same outcomes.

## GAZE

```sh
python -m metacompass.metabolic_gaze_final \
  --plan "$PLAN" --release "$GAZE_RELEASE" \
  --forecasts "$PRIVATE/gaze-blinded" --out "$PRIVATE/gaze-score.json"
```

The scorer reads author assessment rows for RC18 and RC20 only. It reports the cohort-only and cohort-plus-targets checkpoints separately and keeps the latter's original held-out target scope.
