# HSCI4012 presentation and report outline

## Presentation

1. **Question and benchmark.** Can a neural model or an RNA-derived kernel improve the ranking of metabolite and lipid abundance with limited paired data? Explain the frozen v1.2 donor-disjoint outer folds, common observation masks, and separate metabolite and lipid endpoints.
2. **Three core methods.** Introduce ProgramHub Direct as the deep-learning model, MetaRidge-BulkFormer as the project-developed hybrid, and Raw RNA Ridge as the strong statistical baseline. Show the program-token/readout diagram and describe MetaRidge as `K_RNA + w K_BulkFormer`, with a frozen encoder and an inner-episode weight. Keep the GPR extension for the biological-prior slide. [ProgramHub architecture](figures/01_programhub_architecture.pdf)
3. **v1.2 results and diagnosis.** Present the highlighted core rows and their paired comparisons. MetaRidge-BulkFormer has a modest positive metabolite estimate and a negative lipid estimate. ProgramHub Direct trails Ridge. Use the matched train/monitor comparison and the RNA-skip ablation to explain what the learned predictor relies on. Discuss auxiliary supervision and residuals as ablations. [Held-donor results](figures/03_matched_models.pdf) · [ProgramHub diagnosis](../programhub_diagnosis/programhub_diagnosis.md)
4. **Cross-cohort comparison.** Introduce MetaRidge-RNA as the RNA log/rank/RBF implementation used for both the renal rotations and the GAZE common-target rescoring. Present specimen, resolved-specimen and strict-donor results next to each other. Highlight GAZE cohort-only donor-resolved **+0.02269 [+0.00451, +0.04746]**, then show the negative strict-donor and joint-holdout estimates and the cross-study variation. [Paired results figure](figures/05_metaridge_cross_protocol.pdf) · [Renal study figure](figures/04_renal_study_and_targets.pdf)
5. **Biological-prior extension and conclusion.** Show GPR v1/v2 as a targeted biological test with small, study-dependent effects. Conclude that MetaRidge is a competitive method with a protocol-specific gain, Ridge provides the most dependable predictive reference, and ProgramHub provides the main deep-learning experiment. Discuss limited donor support, assay heterogeneity, and historical cohort reuse.

## Written report

- **Methods.** Use distinct subsections for ProgramHub, MetaRidge-BulkFormer, MetaRidge-RNA, and Ridge. Document how each uses the fit data and keep the v1.2 donor-disjoint and historical paper protocols separate. Note shared masks, unit of scoring, study-macro Spearman, and paired donor bootstrap. Place GPR in a biological-prior subsection.
- **Results.** Start with the three core methods on both v1.2 endpoints. Follow with the complete MetaRidge paired table, retaining the negative comparisons and the unavailable intervals on all-specimen rows. Place the remaining methods and ablations after the primary comparison.
- **Discussion.** Separate representation augmentation in v1.2 from RNA-kernel fusion in the renal/GAZE analysis. Discuss where ranking changed after restricting donors or targets. The GAZE cohort-only interval supports a positive difference within that historical subset, and the RC18/RC20 split qualifies transfer claims. Use the ProgramHub failure diagnosis to connect training behavior with lower generalization. Close with the limited biological-prior evidence.

Suggested closing sentence for both formats

> MetaRidge produced a positive paired difference on the donor-resolved GAZE cohort-only task, with mixed results across v1.2 endpoints and renal protocols. Raw RNA Ridge remains the most dependable predictor across the settings examined, and ProgramHub provides a controlled deep-learning comparison.

[Unified results and evidence](RESULTS.md) · [Evaluation protocol](PROTOCOL.md)
