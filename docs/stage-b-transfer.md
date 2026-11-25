# Stage B · Proteomic teacher–student research model

The Phase 1 pilot remains preserved. The revised model takes Stage A pathway tokens through a protein-supervised residual adapter. A denoising protein teacher uses measured-protein masks. The RNA student predicts individual gene protein-abundance values, cross-fitted cis-Ridge residuals, and declared protein abundance contrasts. Training uses separate study batches with matched-pair contrastive distillation. These contrast scores quantify differences between measured protein programs. Metabolic flux would require additional experimental evidence.

The candidate pool contains 18 studies and 1,939 case-QC-pass samples. For the forward comparison, the original PDC000125 split supplies the normalization reference, and all 136 PDC000439 cases are held out from Stage A and B. The adjacent study batches provide within-study relative targets and train-partition-only calibration. They retain their study labels and separate supervision masks. PDC000439 uses the frozen PDC000125 transform. The wider pool lacks evidence for a shared absolute scale. Independent cancer-held-out claims remain open.

```bash
python main.py --mode train_proteomic_transfer --device auto \
  --input artifacts/research/stage-a-integrated/metabolic_foundation.pt \
  --phase1-checkpoint artifacts/phase1/ucec-forward/stage_b.pt \
  --output artifacts/research/stage-b-integrated
python main.py --mode evaluate_proteomic_transfer --device auto \
  --input artifacts/research/stage-a-integrated/metabolic_foundation.pt \
  --protein-checkpoint artifacts/research/stage-b-integrated/proteomic_student.pt \
  --phase1-checkpoint artifacts/phase1/ucec-forward/stage_b.pt \
  --output artifacts/research/stage-b-replay
```

The optional Phase 1 checkpoint comparison checks exact patient partitions and assay checksums and evaluates the original 38K models against identical pathway targets. The gene-level cis-Ridge estimates gene-specific expression associations. The Phase 1 Ridge fits multigene pathway prediction. The compact contrastive VAE adapts the RNA/protein embedding and variational decoding idea from [T2Pdecoder](https://github.com/Lucienxy/T2Pdecoder). This run uses a fold-local implementation with the native project architecture, fresh parameters and CPTAC-specific input masks. The official implementation and stock weights have separate dependencies and exposure and have no result here.

Output includes the checkpoint, aggregate target metrics, fit curves and an excluded-from-Git case split. Gene-level averages are unweighted across scoreable targets. Coverage averages the per-target proportion of all test cases. The Phase 1 target projection uses training-only protein scale and membership. Use `configs/proteomic_transfer_ucec.json` for an anchor-only supervision comparison on the same holdout. The model checkpoints and patient data remain local.

## Measured UCEC holdout

The integrated Stage A checkpoint fed the multisite model. Stage B used 1,436 training cases, 367 validation cases and 136 independent PDC000439 test cases. The mean gene-level Spearman was 0.048 for the standalone Student, 0.378 for cis-Ridge and 0.394 for cis-Ridge plus the student's residual. The latter pairing had mean gene RMSE of 0.939 against 0.945 for cis-Ridge. Target/case coverage was 0.677 under the train-derived gene mask.

On the identical 20 Phase 1 pathway targets, mean Spearman was 0.173 for the standalone Student, 0.351 for the original NLL Transformer and 0.480 for the original pathway Ridge. The compact contrastive VAE reached 0.385. These single-split values describe the benchmark and do not establish improvement across studies. The CPTAC-only Stage A ablation and anchor-only supervision comparison are also available.

- [Integrated run manifest](research-results/b-integrated-run.json)
- [Integrated summary](research-results/b-integrated-summary.csv) and [pathway scores](research-results/b-integrated-pathways.csv)
- [Integrated learning curves](research-results/b-integrated-learning.csv)
- [CPTAC-only foundation, multisite transfer](research-results/b-cptac-summary.csv)
- [CPTAC-only foundation, anchor-only transfer](research-results/b-ucec-summary.csv)
