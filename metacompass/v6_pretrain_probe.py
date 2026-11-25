"""Evaluate frozen pretrained or initialization-matched encoders on development studies."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline.download import file_digest
from metacompass.v5_data import CAMP_DEVELOPMENT, V5Data
from metacompass.v5_experiment import _support
from metacompass.v6_baselines import expert_predict, stable_correlations, training_hash
from metacompass.v6_experiment import aligned, cohorts, historical_queries
from metacompass.v6_pretrain import MetabolicEncoder, load_encoder, transform


@torch.inference_mode()
def embed(encoder, cohort):
    values, mask = transform(cohort.x)
    z = encoder.encode(torch.from_numpy(values), torch.from_numpy(mask))
    return replace(cohort, x=z.numpy())


def lock(args, data, train, keys):
    selection = json.loads((args.lock_from / "probe_manifest.json").read_text())
    if selection["training"] != {c.name: training_hash(c) for c in train}:
        raise ValueError("Development cohort or target changes after probe selection")
    macro = pd.read_csv(args.lock_from / "probe_macro.csv")
    pick = macro[macro.kind.eq("pretrained")].sort_values(["full", "width", "strength"],
                   ascending=[False,True,True]).iloc[0]
    if len(args.checkpoints) != 1:
        raise ValueError("Specify the selected single checkpoint")
    checkpoint = args.checkpoints[0]
    encoder = load_encoder(checkpoint, data.axis).eval()
    if encoder.width != int(pick.width) or file_digest(checkpoint) not in selection["checkpoints"].values():
        raise ValueError("Checkpoint axes or bytes differ from development selection")
    strength = float(pick.strength)
    spec = torch.load(checkpoint,map_location="cpu",weights_only=True)["architecture"]
    torch.manual_seed(3019)
    init = MetabolicEncoder(**spec).eval()
    queries = historical_queries(data)
    if any(c.y is not None for c in queries):
        raise ValueError("Forecast queries must not contain outcomes")
    support = _support(np.concatenate([aligned(c, keys) for c in train]),
                       np.concatenate([np.repeat(c.name,len(c.x)) for c in train]))[0]
    arrays = {"keys": np.array(keys), "support": support}
    for name, model in (("frozen_pathway",encoder), ("frozen_init",init)):
        fit = [embed(model, c) for c in train]
        embedded = [embed(model, c) for c in queries]
        predictions, _ = expert_predict(fit, embedded, keys, "native", support, (strength,))
        for c, values in zip(queries, np.split(predictions[strength], np.cumsum([len(c.x) for c in queries])[:-1]), strict=True):
            arrays["ids__"+c.name] = np.array(c.sample_ids, dtype=str)
            arrays[name+"__"+c.name] = values
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output / "forecasts.npz"
    np.savez_compressed(path, **arrays)
    record = dict(selection=pick.to_dict(), development_sha256=file_digest(args.lock_from/"probe_macro.csv"),
                  checkpoint_sha256=file_digest(checkpoint), forecasts_sha256=file_digest(path),
                  manifest_sha256=file_digest(args.lock_from/"probe_manifest.json"),
                  script_sha256=file_digest(Path(__file__)), query_metadata={c.name:c.input_sha256 for c in queries})
    (args.output/"probe_forecast_manifest.json").write_text(json.dumps(record,indent=2)+"\n")


def run(args):
    data = V5Data("data/v3")
    training = cohorts(data, True)
    if args.exclude:
        training = [cohort for cohort in training if cohort.name not in args.exclude]
    keys = sorted({k for c in training for k in c.target_keys})
    mapping = data.graph_mapping()
    mapped = np.array([bool(mapping.get(k)) for k in keys])
    if args.lock_from:
        torch.set_num_threads(2)
        return lock(args, data, training, keys)
    rows, targets = [], []
    checkpoints = {}
    torch.set_num_threads(2)
    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        checksum = file_digest(path)
        checkpoints[str(path)] = checksum
        for kind in ("pretrained", "initialized"):
            torch.manual_seed(3019)
            net = (load_encoder(path, data.axis) if kind == "pretrained" else
                   MetabolicEncoder(**checkpoint["architecture"])).eval()
            projected = [embed(net, c) for c in training]
            for held in CAMP_DEVELOPMENT:
                fit = [c for c in projected if c.name != held]
                query = next(c for c in projected if c.name == held)
                y = np.concatenate([aligned(c, keys) for c in fit])
                source = np.concatenate([np.repeat(c.name, len(c.x)) for c in fit])
                support = _support(y, source)[0]
                pred, _ = expert_predict(fit, [query], keys, "native", support, (.05, 1., 8.))
                truth = aligned(query, keys)
                for reg, p in pred.items():
                    values = stable_correlations(truth, p)
                    selected = support & np.isfinite(values)
                    label = dict(kind=kind, width=net.width, seed=3019, strength=reg, study=held)
                    rows.append(dict(**label, full=np.median(values[selected]),
                                     mapped=np.median(values[selected & mapped]), scored=selected.sum(),
                                     source_checkpoint_sha256=checksum))
                    targets.extend(dict(**label, target=keys[i], rho=values[i])
                                   for i in np.flatnonzero(selected))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "probe_folds.csv", index=False)
    pd.DataFrame(targets).to_csv(output / "probe_targets.csv.gz", index=False,
                                 compression={"method":"gzip","mtime":0})
    macro = table.groupby(["kind", "width", "strength"])[["full", "mapped"]].mean()
    macro.to_csv(output / "probe_macro.csv")
    (output / "probe_manifest.json").write_text(json.dumps(dict(checkpoints=checkpoints,
        training={c.name: training_hash(c) for c in training}, folds=list(CAMP_DEVELOPMENT)), indent=2) + "\n")
    print(macro)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--lock-from", type=Path)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
