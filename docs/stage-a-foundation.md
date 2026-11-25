# Stage A · Metabolic RNA pretraining

The research candidate embeds 2,560 genes, aggregates annotated gene-to-enzyme and enzyme-to-pathway edges, and applies six Transformer blocks to 44 pathway tokens. The wide candidate has 10,778,569 parameters. The reduced candidate retains the registry and masking task and uses a 96-channel, three-block Transformer. Gene outputs reconstruct held-out log-TPM values in training-set units. Pathway outputs are learned RNA representations.

The registry records hashes for [Reactome release 98](https://reactome.org/download-data), [UniProtKB release 2026_04](https://www.uniprot.org/help/api_retrieve_entries) with reviewed human EC annotations, and the [COMPASS gene map](https://www.immuno-compass.com/download/). The registry constructor can be rerun with `python -m data_pipeline.metabolic_registry`. Metabolism and small-molecule transport terms, hypoxia, mTOR signaling and PPARα lipid regulation define the input panel. The registry also retains the exact Phase 1 pathways.

Fetch the public [UCSC Xena TCGA Toil tumor RNA TPM matrix](https://toil.xenahubs.net/download/tcga_RSEM_gene_tpm.gz) to `data/raw/tcga_RSEM_gene_tpm.gz`. Keep the existing CPTAC cache as described in [Phase 1](phase1.md). The loader reverses the Xena log2(TPM + 0.001) transform, retains primary solid tumors, collapses TCGA aliquots by patient, and excludes shared TCGA/CPTAC cases using available identifiers. CPTAC patient IDs and case UUIDs are also checked. PDC000439 is withheld in the first release, even for RNA pretraining. Samples with less than 85% panel coverage fail QC.

```bash
python main.py --mode pretrain_metabolic --device auto \
  --config configs/foundation.json --output artifacts/research/stage-a-integrated
python main.py --mode pretrain_metabolic --device auto \
  --config configs/foundation_small_integrated.json --output artifacts/research/stage-a-small-integrated
python main.py --mode pretrain_metabolic --device auto \
  --config configs/foundation_cptac_pilot.json --output artifacts/research/stage-a-cptac
python main.py --mode pretrain_metabolic --device auto \
  --config configs/foundation_small.json --output artifacts/research/stage-a-small
```

## Measured CPU runs

The full first pass used 8,988 TCGA and 1,803 CPTAC cases after QC. The TCGA loader removed 198 cases with CPTAC overlap. All 2,560 panel symbols mapped. The training split contained 9,711 cases, and the separate validation split contained 1,080. After one epoch the observed masked Smooth L1 loss was 0.36257 in training and 0.34380 in validation. The reduced candidate has 432,745 parameters and recorded a 0.34380 validation loss on the same partition. See the [wide](research-results/foundation-integrated.json) and [reduced](research-results/a-foundation-small-integrated.json) run manifests.

The CPTAC-only runs used a fixed 512/181 ablation split. The wide and reduced candidates recorded validation losses of 0.34388 and 0.33738, respectively. This first pass estimates reconstruction on the development registry. More epochs and independent dataset validation are separate experiments. macOS CPU execution was tested. The commands expose a Linux CUDA device option.

The two CPTAC pilot configs freeze identical development and validation patients when run on the same cache without `--rna` and without the TCGA matrix present. To replay those pilots with a populated default cache, pass `--rna` pointing to a deliberately absent path. Save the run manifest, private patient split and weights together. The checkpoint stores the training-fitted center and scale and the exposed patient keys. Keep those files local.
