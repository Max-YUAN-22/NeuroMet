"""Export supervised v6 models and predict metabolic scores from RNA."""
import argparse
from pathlib import Path

import numpy as np
import torch

from metacompass.v6_experiment import apply_scale, view
from metacompass.v6_pretrain import MetabolicEncoder, transform
from models.metabolic_v6 import MetabolicPredictor


def export(checkpoint, destination):
    """Convert a trusted local training checkpoint to a weights-only inference bundle."""
    if Path(checkpoint).resolve() == Path(destination).resolve():
        raise ValueError("Choose a destination distinct from the training checkpoint")
    fit = torch.load(checkpoint, weights_only=False, map_location="cpu")
    state = fit["model"]
    spec = fit["spec"]
    encoder = None
    if spec["pretrained"]:
        encoder = {
            "genes": state["pretrained.missing"].numel(),
            "hidden": state["pretrained.stem.0.weight"].shape[0],
            "width": state["pretrained.stem.3.weight"].shape[0],
        }

    def tensors(scale):
        return [torch.as_tensor(element) for element in scale]

    bundle = {
        "version": 1,
        "state": state,
        "mode": spec["mode"],
        "width": spec["width"],
        "seed": spec["seed"],
        "view": spec["view"],
        "scale": tensors(fit["scale"]),
        "encoder": encoder,
        "source_scales": [tensors(scale) for scale in fit.get("source_scales", [])],
        "availability": torch.as_tensor(fit["availability"]),
        "genes": list(map(str, fit["genes"])),
        "keys": list(map(str, fit["target_keys"])),
        "support": torch.as_tensor(fit["forecasts"]["support"]),
    }
    torch.save(bundle, destination)


class Predictor:
    """Apply a single fitted model, preserving its ordered gene, target and embedding axes."""

    def __init__(self, path):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if bundle["version"] != 1:
            raise ValueError("Unsupported bundle format")
        self.genes = bundle["genes"]
        self.keys = bundle["keys"]
        self.support = bundle["support"].numpy()
        self.seed = bundle.get("seed")
        self.view = bundle["view"]
        self.scales = [
            tuple(item.numpy() for item in scale)
            for scale in (bundle["source_scales"] or [bundle["scale"]])
        ]
        self.available = bundle["availability"].numpy() if bundle["source_scales"] else None
        encoder = MetabolicEncoder(**bundle["encoder"]) if bundle["encoder"] else None
        self.pre_genes = bundle["encoder"]["genes"] if encoder else 0
        state = bundle["state"]
        local = "port" in state
        ports = tuple(state[key] for key in ("port", "gene", "norm")) if local else ()
        self.model = MetabolicPredictor(
            len(self.genes), len(self.keys), ports, bundle["width"], encoder,
            local=local, joint="joint" in bundle["mode"], sources=len(bundle["source_scales"]),
        )
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def _predict_batch(self, raw):
        if not np.isfinite(raw).any(axis=1).all():
            raise ValueError("Sample has no measured model genes")
        px, pm = None, None
        if self.pre_genes:
            px, pm = map(torch.from_numpy, transform(raw[:, :self.pre_genes]))
        inputs = view(raw, self.view)
        scores, states = [], []
        for expert, scale in enumerate(self.scales):
            x = torch.from_numpy(apply_scale(inputs, scale))
            pred, state = self.model(x, px, pm, return_state=True, expert=expert)
            scores.append(pred.numpy())
            states.append(state.numpy())
        if self.available is None:
            return scores[0], states[0]
        weights = self.available[:, None, :]
        output = (np.asarray(scores) * weights).sum(0) / weights.sum(0).clip(1)
        return output.astype(np.float32), np.mean(states, axis=0)

    def predict(self, expression, genes, batch_size=64):
        """Return (scores, embeddings) for a samples-by-genes matrix in input row order."""
        genes = np.asarray(genes)
        expression = np.asarray(expression, dtype=np.float32)
        if genes.ndim != 1 or genes.dtype.kind not in "USO":
            raise ValueError("Expected a one-dimensional vector of gene symbols")
        genes = genes.astype(str).tolist()
        if len(set(genes)) != len(genes) or expression.ndim != 2 or expression.shape[1] != len(genes):
            raise ValueError("Expected unique gene symbols aligned to expression columns")
        if batch_size <= 0 or not len(expression):
            raise ValueError("Expected a positive batch size and at least one sample")
        index = {gene: i for i, gene in enumerate(genes)}
        target_columns = [i for i, gene in enumerate(self.genes) if gene in index]
        input_columns = [index[self.genes[i]] for i in target_columns]
        predictions, embeddings = [], []
        for start in range(0, len(expression), batch_size):
            batch = expression[start:start + batch_size, :]
            raw = np.full((len(batch), len(self.genes)), np.nan, dtype=np.float32)
            raw[:, target_columns] = batch[:, input_columns]
            if np.isinf(raw).any():
                raise ValueError("Use NaN for missing measurements, or provide finite values")
            prediction, embedding = self._predict_batch(raw)
            predictions.append(prediction)
            embeddings.append(embedding)
        return np.concatenate(predictions), np.concatenate(embeddings)


def predict_archive(weight_files, input_path, output_path, batch_size=64):
    """Save single-model or ensemble scores, with each seed's own embedding coordinates."""
    if Path(output_path).resolve() in {Path(p).resolve() for p in [input_path, *weight_files]}:
        raise ValueError("Choose an output distinct from the inputs")
    with np.load(input_path, allow_pickle=False) as inputs:
        expression, genes = inputs["expression"], inputs["genes"]
        sample_ids = inputs["sample_ids"] if "sample_ids" in inputs else None
    if sample_ids is not None and sample_ids.shape != (len(expression),):
        raise ValueError("Expected a sample ID for each expression row")
    scores, embeddings, seeds = [], [], []
    keys, support = None, None
    for path in weight_files:
        predictor = Predictor(path)
        if keys is None:
            keys, support = predictor.keys, predictor.support
        elif keys != predictor.keys or not np.array_equal(support, predictor.support):
            raise ValueError("Ensemble members require identical target axes and support")
        output, state = predictor.predict(expression, genes, batch_size=batch_size)
        scores.append(output)
        embeddings.append(state)
        seeds.append(predictor.seed)
    values = {"target_keys": np.asarray(keys), "support": support}
    if len(scores) == 1:
        values.update(scores=scores[0], embeddings=embeddings[0])
    else:
        values.update(scores=np.mean(scores, axis=0), embeddings_by_model=np.stack(embeddings))
    if all(seed is not None for seed in seeds):
        values["model_seeds"] = np.array(seeds, dtype=np.int64)
    if sample_ids is not None:
        values["sample_ids"] = sample_ids
    np.savez_compressed(output_path, **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    dump = commands.add_parser("export")
    dump.add_argument("checkpoint", type=Path)
    dump.add_argument("output", type=Path)
    predict = commands.add_parser("predict")
    predict.add_argument("weights", type=Path)
    predict.add_argument("inputs", type=Path, help="NPZ containing expression, genes and optional sample_ids")
    predict.add_argument("output", type=Path)
    predict.add_argument("--ensemble-with", type=Path, nargs="+", default=[], metavar="BUNDLE")
    predict.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.cmd == "export":
        export(args.checkpoint, args.output)
    else:
        predict_archive([args.weights, *args.ensemble_with], args.inputs, args.output, args.batch_size)


if __name__ == "__main__":
    main()
