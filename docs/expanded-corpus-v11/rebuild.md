# Rebuild and verify v1.1

Both release editions use private workspaces. Retain the original v1.0 trees. The builder verifies the v1.0 fingerprint and every input artifact before it constructs a v1.1 tree, and refuses to replace an existing release directory. The published PR contains code, aggregate counts and study-level evidence. Matrices, sample crosswalks, donor splits and checkpoints live in the local artifact workspace.

## Prepare study packets

Python uses the project environment with pandas, numpy, scipy, torch, pyarrow, h5py and openpyxl. Run each CLI with `--help` for the audited input contract.

| Input | Source and preparation |
| --- | --- |
| RPPA | `metacompass.expanded_v11_rppa` takes the v1 A4 matrix, original PanCanAtlas signal, Toil author aliquot map, open GDC file index, TCPA500 ZIP and the frozen gene map. It emits separate measured common-vial and weak packets. |
| CPTAC | `metacompass.expanded_v11_cptac` uses the PDC study and GDC public STAR RNA indexes. Source MD5s and applied PDC/LinkedOmics QC are retained privately. `--download pdc` and `--download gdc` fetch the corresponding assets. |
| BeatAML2 | `metacompass.expanded_v11_beataml` verifies the author Git LFS input SHA-256 and uses a complete open GDC RNA manifest filtered to the matching project, workflow and aliquot. `--download` fetches each exact file and checks its MD5. |
| Sanger | `metacompass.expanded_v11_cell_lines` checks the original v1.0 excluded candidate packet, source policy and crosswalk. The Sanger-dependent outputs belong to the internal academic edition. |
| CD4 | `metacompass.expanded_v11_perturb cd4` uses the author's three arrayed count-matrix exports, GEO supplementary metadata, exact axis and gene-name mapping. |
| Parse | `metacompass.expanded_v11_perturb fetch-parse` downloads selected original ZIP entries and verifies CRC and expected size. The subsequent `parse` stage checks count sums, PBS controls, cell metadata and gene axes. The selection uses 12 cell types, nine cytokines and PBS. The original ZIP member manifest is retained in the private workspace. |
| GPSAdb | `metacompass.expanded_v11_gpsadb` processes original Zenodo count ZIPs and the exact release metadata JSON. Use the core candidate `registry` and pass the academic candidate with `--holdout-corpus`. Both candidate trees come from the same supervised packets as the final editions; their `prepared` checksums must be identical to the corresponding final edition. |
| Tahoe | `metacompass.v8_tahoe_matched prepare` takes the same 14 author plates, independent DMSO summaries, sample metadata and held-donor registry. Supply the matching candidate `prepared/manifest.json` as `--axis`; use `--exclude-inner --panel-held-plates 13 14`. Retain the original v1 packet alongside the output for historical comparison. |
| sci-Plex2 | `metacompass.expanded_v11_sciplex` reconciles original per-cell sparse RNA and author well hashes. Its held-only packet remains in the audit workspace. |

Private relative staging paths and evidence files are listed in [the release script](../../scripts/build_expanded_corpus_v11.sh). The official release receipts bind the exact subset of validated ZIPs and files. Prepare the two supervised candidate trees with the corresponding `expanded_v11 --packets ...` call before generating GPSAdb and Tahoe. The supervised prepared hashes depend on the packets, row order and parent release, so the fully assembled edition can reuse their matching perturbation contracts.

```bash
parent=artifacts/expanded-corpus-v1/MetaCOMPASS_Expanded_Corpus_v1
work=artifacts/expanded-corpus-v11
bash scripts/build_expanded_corpus_v11.sh core "$parent" "$work"
bash scripts/build_expanded_corpus_v11.sh academic "${parent}_Academic" "$work"
```

## Frozen comparison and local train check

For matched Ridge, run `metacompass.v8_baseline` once for each release with the same `--split inner --seed 3019 --targets 12 --max-genes 3500`. Pass `--panel-scope docs/expanded-corpus-v11/panel_scope_v1_common.json`, each edition's matching `--prepared` and `--added` paths, and a separate `--out`. The standalone model fits remain panel-local, which supplies a preprocessing and label-split regression check.

For data-scaling comparisons, set `--panel-scope` to the fixed common list for the old fit. The expanded fit can use the full core and set that same file as `--evaluation-scope`. Labels, evaluation target seed, donor partitions, metric and model allocation must be common across arms. The official 23-panel v8 performance cannot substitute for a newly run 21-panel harmonized comparison. Disable weak RPPA in a primary common-vial experiment using the training `--panel-scope`.

```bash
release="$work/MetaCOMPASS_Expanded_Corpus_v1.1"
python -m metacompass.v8_train --prepared "$release/prepared" --added "$release/assays" \
  --mode jepa --out "$work/rebuild-smoke-jepa" --device cpu --split inner \
  --width 32 --heads 4 --latents 8 --blocks 2 --max-genes 3500 --batch 4 \
  --targets 24 --updates 14 --teacher-updates 2 --eval-rows 12 --eval-targets 12 \
  --matched-sampling --separate-assays --threads 2 \
  --evaluation-scope docs/expanded-corpus-v11/panel_scope_v1_common.json \
  --optimization configs/expanded-corpus-v11-balanced.json
```

Use `--mode direct` for the corresponding Direct smoke. For the Tahoe initialization smoke, train a two-update checkpoint of the same width, head count, latent count and block count with `metacompass.v8_tahoe_matched train` on `perturbation/Tahoe_14_v11/conditions.npz`. Use the resulting checkpoint with `v8_train --initialize`. The loader checks its downstream identity contract. The original 14-plate Tahoe archive remains a historical reference.
