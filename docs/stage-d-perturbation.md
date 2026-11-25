# Stage D · Virtual transcript dosage pilot

Each saved outer fold receives a fixed immune representation and immune-only logit. The metabolic branch sees a single transcript TPM feature at 0.25×, 0.5×, 1×, 2× and 4× observed expression. The original expression vector is the reference. Preserve all other inputs. Cases with unmeasured targets are tracked separately.

Per target and fold, randomly draw four controls among the nearest eligible genes by training expression and coverage. Use training-only 1st to 99th percentile bounds on log-TPM to flag both the reference and perturbed value. Rank targets per dose and cohort by mean absolute probability change after that gate, with a minimum of ten evaluable patients. This support check addresses marginal input range. Multivariate expression OOD remains open.

```bash
python main.py --mode perturb_metabolic --device auto \
  --input artifacts/research/stage-c-integrated/clinical_folds.local.pt \
  --metabolic-checkpoint artifacts/research/stage-a-integrated/metabolic_foundation.pt \
  --protein-checkpoint artifacts/research/stage-b-integrated/proteomic_student.pt \
  --output artifacts/research/stage-d-integrated
```

The analysis writes private patient-level logit and probability changes, aggregate dose response and target rankings, and a cohort vulnerability map. These values describe model sensitivity and generate follow-up hypotheses. Clinical or pharmacologic effects require independent evidence.

## Measured sensitivity

In Gide and Rose, the largest mean absolute target probability change was 0.000031 across in-domain patients, at 4× NT5E input in Rose. Matched random control means reached 0.000113 in other target/dose comparisons. The upper-dose NT5E control mean came from one eligible control after the range and sample-size gates. The 1× reference stayed at zero. The small effects and control coverage leave no robust priority target in this run.

- [Target ranking](research-results/d-integrated-ranking.csv)
- [Dose and control results](research-results/d-integrated-dose.csv)
- [Cohort vulnerability map](research-results/d-integrated-map.png)
- [Run manifest](research-results/d-integrated-run.json)
