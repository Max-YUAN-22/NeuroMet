# MetaCOMPASS v3 metabolic encoder specification

The encoder will learn a transferable representation from transcriptomics and the Human-GEM biochemical graph. Measured metabolite abundance is the primary supervised endpoint. Protein, drug-response and ICI heads belong to later application studies. This specification is the only v3 encoder deliverable in the benchmark PR.

```mermaid
flowchart LR
  X["RNA + observation mask"] --> G["Gene tokens"]
  G --> Q["Nested GPR evaluation"]
  Q --> R["Directed reaction states"]
  R -->|"substrate / product edges + coefficients"| M["Compartment-specific metabolite states"]
  M --> A["Assay-specific chemical readout"]
  A --> Y["Measured abundance or relative rank"]
```

## Encoder and training interface

| Layer | Implementation specification |
| --- | --- |
| Gene | Index Ensembl IDs from the fixed graph. Encode the measured RNA value, presence mask and stable gene embedding with a shared numeric encoder. Fit expression normalization on pretraining rows or, for a freshly trained supervised control, on the current fitting studies. Keep unmapped measured genes available to the generic comparator and record graph coverage. |
| Gene–protein–reaction | Traverse recorded AND/OR trees bottom-up in level-batched sparse groups. Use monotonic soft minimum for required subunits and monotonic maximum for alternative isoenzymes, with separate learned residual channels for continuous expression. Preserve the exact tree as the source of routing. Propagate missing or unmeasured evidence as an explicit state and preserve reactions without GPR as unobserved in this channel. |
| Reaction | Create a token per real reaction with its GPR support, bounds/reversibility annotation and a learned identity. Transfer separate substrate and product messages. Weight messages using a learned function of the audited log coefficient and retain its sign and reaction role. For reversible reactions use separate forward and reverse message roles with shared base parameters. |
| Metabolite | Keep the source species and compartment distinct. Apply sparse relation-specific message passing over reaction–species edges. Preserve transports across compartments. Use a small hierarchy of metabolite/reaction groups for global context. Avoid dense all-gene and all-reaction attention. |
| Assay head | Route mapped analytes to the chemical-parent state and aggregate permissible compartments with a small supervised readout. Export unmapped and ambiguous analytes as coverage statistics and evaluate them with a generic head in a separate whole-panel comparison. Use individual target masks and study-relative ranks for the current panels. Native-unit likelihoods require compatible quantitative assays and independent calibration. |

The initial engineering candidate will use width 128 and four alternating reaction/species blocks. Width 96 and two blocks supply a lower-cost pilot for gradient and memory checks. Export sparse incidence, GPR traversal levels and signed stoichiometry with immutable axes and SHA-256. Validate forward and backward behavior on both MPS and CUDA before the capacity comparison. This repository already exports 12,748 reactions and 8,374 compartment-specific species from the pinned Human-GEM release. [Human-GEM v2.1.1](https://github.com/SysBioChalmers/Human-GEM/releases/tag/v2.1.1)

A reaction token is a representation of expression and biochemical context. Metabolite concentration and steady-state flux are distinct experimental quantities. A flux endpoint would require experimentally measured isotope tracing or independently justified constraints and a separately validated model.

## Locked comparisons and next training sequence

1. **Freeze the population and split.** Form a patient/specimen manifest for all pretraining and evaluation sources. Exclude held studies, known aliases, exact RNA profile duplicates and all verified CAMP–UnitedMet overlaps from training and selection as appropriate. Hold out an unused cancer or platform where independently eligible samples exist. Report chemical mappings by confidence and determine the common mapped analyte panel before fitting.
2. **Validate graph ingestion and masks.** Test nested AND/OR, missing subunits, transport, reversibility, coefficients and gradient routes. Confirm that degree-preserving rewiring produces valid random graphs without copying held observations or real label-group annotations. Run a single short development-only job to measure memory and wall time.
3. **Pretrain under matched budgets.** Use the same declared RNA inputs, patient partitions and optimization schedule for real-graph, randomized-graph and generic RNA encoders. Use observed-only RNA reconstruction with 20% and 40% masks in a prespecified development grid. An additional reaction-neighborhood RNA masking objective can evaluate network context. It uses measured RNA targets and the same masks across controls. Select checkpoints from held-development-study reconstruction and frozen development metabolite probes. Record results after 10 and 30 epochs before allocating any longer run.
4. **Adapt to measured metabolites.** Start with a frozen, matched-capacity masked readout and a light adapter. Compare both with supervised training from scratch. Fit study-relative target transforms, model selection and stopping solely on development samples. Use three seeds and retain each checkpoint, split hash, full per-metabolite outputs and paired intervals.
5. **Isolate structural value.** Keep encoders and heads within a declared parameter and update budget. The randomized baseline rewires within substrate/product, compartment and reversibility strata with degree-preserving swaps. Preserve per-role degree, coefficient distributions and GPR tree shapes. A generic RNA encoder has the same genes, comparable capacity and an assay head of the same dimension. Also report GPR-only and metabolite-edge-only ablations if the real-graph model shows a development gain.
6. **Unlock independent evaluation.** Compare against the v3 Ridge and pathway anchors, fixed assay coverage and the separately reported transductive UnitedMet lane. Report study-level evidence conditional on training seeds and across studies, mapped and all-analyte coverage, and failure modes. A claim that correct biology adds value requires a positive comparison with both randomized edges and generic RNA baseline on untouched cohorts.
