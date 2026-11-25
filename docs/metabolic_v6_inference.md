# Predict metabolite scores from RNA

Run these commands from the MetaCOMPASS repository root in the v6 Python environment. A supervised training checkpoint contains optimizer state and training progress. Export a trusted local checkpoint once to obtain a smaller, weights-only bundle that includes gene symbols, target identities, target support, fitted expression scaling, and learned parameters. Inference requires the repository modules and Python environment. It can run on CPU without the training corpus or a GPU.

## Export the selected model

The selection manifest identifies the standalone model and its three seeds. After final fitting, this example exports each member using its recorded input representation.

```python
import json
from pathlib import Path
from metacompass.v6_predict import export

selection = json.loads(Path("docs/metabolic-v6-results/selection.json").read_text())
mode = selection["primary_model"]
view = selection["models"][mode]["view"]
root = Path("artifacts/metabolic-v6")
destination = root / "inference"
destination.mkdir(exist_ok=True)
for seed in selection["seeds"]:
    source = root / "final" / f"{mode}-{view}-all-{seed}.pt"
    export(source, destination / f"model-{seed}.pt")
```

To export a single development checkpoint, use the CLI.

```bash
python -m metacompass.v6_predict export \
  artifacts/metabolic-v6/full-screen/joint-gem-rank-PRAD-3019.pt joint-prad.pt
```

## Supply expression

Write a NumPy archive with a numeric, two-dimensional `expression` array in samples-by-genes order and a one-dimensional string `genes` array of unique human gene symbols. An optional `sample_ids` array of strings preserves row identity in the saved predictions. For sequencing TPM, supply `log2(1 + TPM)`. CAMP microarray inputs use the released normalized expression scale. Raw counts require library normalization upstream. The model applies its fitted rank or robust view internally. Encode an unmeasured gene as NaN or omit its column. A measured zero remains a valid zero, and extra symbols are ignored. Input coverage affects inference, so compare your measured symbols with the bundle's `genes` axis before interpreting results.

```python
import numpy as np

# expression_frame has samples in rows and unique gene symbols in columns.
np.savez_compressed(
    "rna.npz",
    expression=expression_frame.to_numpy(dtype=np.float32),
    genes=expression_frame.columns.to_numpy(dtype=str),
    sample_ids=expression_frame.index.to_numpy(dtype=str),
)
```

## Run and read predictions

```bash
python -m metacompass.v6_predict predict \
  artifacts/metabolic-v6/inference/model-3019.pt rna.npz predictions.npz \
  --ensemble-with artifacts/metabolic-v6/inference/model-7133.pt \
                  artifacts/metabolic-v6/inference/model-9419.pt
```

The `scores` array has shape (samples, targets). Each entry scores relative abundance for one analyte. Compare donors for a given target on a comparable assay. Scores have no calibrated concentration or flux unit. The primary neural forecast averages corresponding scores across the three fitted seeds. Use `target_keys` and the Boolean `support` vector to select training-supported outcomes in the registered order. Cohort-local identities preserve assay specificity. Held-out evaluation additionally requires enough variable measurements for the target in that study.

The ensemble archive preserves each seed’s latent representation in `embeddings_by_model` with shape (seeds, samples, latent dimensions) and stores seed order in `model_seeds`. Use a single fitted coordinate system consistently for downstream analyses. The single-model CLI produces `embeddings` of shape (samples, latent dimensions). Both paths preserve input row order. Internal forward batches default to 64 samples.

```python
import numpy as np
from metacompass.v6_predict import Predictor

predictor = Predictor("joint-prad.pt")
with np.load("rna.npz", allow_pickle=False) as data:
    scores, embeddings = predictor.predict(data["expression"], data["genes"])
supported_scores = scores[:, predictor.support]
```

## Development replay

We reloaded PRAD RNA for the 91 eligible development donors and replayed the final stored epoch of five checkpoints using CPU inference in batches of 64. The 3019 joint-GEM checkpoint at epoch 48 and the 7133 and 9419 joint-GEM checkpoints at epoch 32 matched their saved float32 predictions exactly across 2,328 target columns. All three shared 429 fitting-supported targets. A 32-epoch MPS-trained pretrained joint-GEM fit reproduced on CPU to a maximum absolute difference of 0.00000281. An earlier 48-epoch source-expert fit reproduced exactly across 1,257 target columns. All five models returned one 256-dimensional embedding per sample. The replay compares forecasts directly and requires only RNA from the held-out development fold.
