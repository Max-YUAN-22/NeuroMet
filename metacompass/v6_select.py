"""Select a standalone model on leave-study-out forecasts and fit its secondary blend."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metacompass.v5_data import CAMP_DEVELOPMENT, V5Data
from metacompass.v6_experiment import aligned, digest, hash_axis, save_json, scored_targets

ROOT = Path("artifacts/metabolic-v6")
DOC = Path("docs/metabolic-v6-results")
SEEDS = [3019, 7133, 9419]


def confirmation(mode, folders, oof, studies, truth, encoder_digest):
    scores, predictions, hashes = [], {}, {}
    for study, cohort in studies.items():
        with ExitStack() as files:
            pack = []
            for seed in SEEDS:
                filename = f"{mode}-rank-{study}-{seed}.npz"
                hits = [folder / filename for folder in folders if (folder / filename).is_file()]
                if len(hits) != 1:
                    raise ValueError(f"Expected one forecast for {filename}, found {hits}")
                path = hits[0]
                audit = json.loads(path.with_suffix(".json").read_text())
                config = audit["configuration"]
                hashes[str(path)] = digest(path)
                if (hashes[str(path)] != audit["forecasts_sha256"]
                        or config["mode"] != mode or config["seed"] != seed
                        or config["view"] != "rank" or not config["balance"]
                        or config["pretrained"] != encoder_digest
                        or study in config["fit"]
                        or config["query"] != {study: hash_axis(cohort.sample_ids)}):
                    raise ValueError(f"Development provenance differs for {path}")
                archive = files.enter_context(np.load(path, allow_pickle=False))
                for key, expected in (("keys", oof["keys"]), ("ids__" + study, cohort.sample_ids),
                                      ("support", oof["support__" + study])):
                    if not np.array_equal(archive[key], expected):
                        raise ValueError(f"{path}: incompatible {key}")
                pack.append(archive)
            predictions[study] = {}
            panel = oof["support__" + study]
            for key in sorted(set.intersection(*(set(a.files) for a in pack))):
                if not key.startswith("e") or not key.endswith("__" + study):
                    continue
                epoch = int(key.split("__")[0][1:])
                seed_predictions = [a[key] for a in pack]
                ensemble = np.mean(seed_predictions, axis=0)
                predictions[study][epoch] = ensemble
                for label, forecast in zip([*SEEDS, "ensemble"], [*seed_predictions, ensemble]):
                    value = np.nanmedian(scored_targets(truth[study], forecast)[panel])
                    scores.append((mode, study, epoch, str(label), float(value)))
    return scores, predictions, hashes


def select(args):
    if (DOC / "lock.json").exists():
        raise FileExistsError("The external forecast lock has already closed development")
    stats_path = ROOT / "baselines" / "selection.json"
    oof_path = ROOT / "baselines" / "dev_forecasts.npz"
    families = json.loads(stats_path.read_text())["selection"]
    best = max(families, key=lambda name: families[name]["development_full"])
    modes = args.candidates or [args.primary]
    pretrained_digest = digest(args.pretrained) if args.pretrained else None
    if any(mode.startswith("pre-") for mode in modes) and not pretrained_digest:
        raise ValueError("Confirming a pretrained candidate requires its encoder file")
    data = V5Data("data/v3")
    studies = {s: data.camp(s, load_labels=True) for s in CAMP_DEVELOPMENT}
    with np.load(oof_path) as oof:
        truth = {s: aligned(c, oof["keys"]) for s, c in studies.items()}
        if (oof["model"].item() != best
                or any(not np.array_equal(c.sample_ids, oof["ids__" + s]) for s, c in studies.items())):
            raise ValueError("Development comparator or donors differ")
        scores, predictions, inputs = [], {}, {}
        for mode in modes:
            records, predictions[mode], inputs[mode] = confirmation(
                mode, args.folders, oof, studies, truth,
                pretrained_digest if mode.startswith("pre-") else None)
            scores.extend(records)
        frame = pd.DataFrame(scores, columns=["mode", "study", "epoch", "seed", "full"])
        means = (frame[frame.seed.eq("ensemble")].groupby(["mode", "epoch"]).full
                 .agg(["mean", "count"]).reset_index())
        eligible = means[means["count"].eq(len(studies))]
        winner = eligible.sort_values(["mean", "epoch", "mode"], ascending=[False, True, True]).iloc[0]
        primary, epoch = winner["mode"], int(winner["epoch"])
        forecast = {s: predictions[primary][s][epoch] for s in studies}
        scales = []
        for study in studies:
            observed = oof["support__" + study] & np.isfinite(scored_targets(truth[study], oof[study]))
            base_sd = oof[study].std(0)
            model_sd = forecast[study].std(0)
            valid = observed & (base_sd > 1e-5) & (model_sd > 1e-5)
            scales.append(float(np.median(base_sd[valid] / model_sd[valid])))
        amplitude = float(np.median(scales))
        mixtures = {}
        for weight in (.25, .50, .75):
            values = []
            for study in studies:
                pred = (1 - weight) * oof[study] + weight * amplitude * forecast[study]
                values.append(np.nanmedian(scored_targets(truth[study], pred)[oof["support__" + study]]))
            mixtures[weight] = float(np.mean(values))
    controls = args.controls or [primary.removesuffix("gem") + tail for tail in ("mlp", "shuffled")]
    if not args.controls and not primary.endswith("gem"):
        raise ValueError(f"Declare matched controls for {primary}")
    selection = dict(primary_model=primary, primary_baseline=best, seeds=SEEDS,
                     models={m: dict(view="rank", epoch=epoch, balance=True) for m in [primary, *controls]},
                     full_development_ensemble=float(winner["mean"]),
                     primary_baseline_development=families[best]["development_full"],
                     seed_files=inputs[primary], baseline_selection_sha256=digest(stats_path),
                     candidates=modes, confirmation_sha256=None,
                     blend=dict(weight=max(mixtures, key=mixtures.get), scale=amplitude,
                                development={str(k): v for k, v in mixtures.items()}, oof_sha256=digest(oof_path)))
    if primary.startswith("pre-"):
        selection.update(pretrained=str(args.pretrained), encoder_sha256=pretrained_digest)
    frame.to_csv(DOC / "confirmation.csv", index=False)
    selection["confirmation_sha256"] = digest(DOC / "confirmation.csv")
    save_json(DOC / "selection.json", selection)
    print(f"Selected {primary} at epoch {epoch}, ensemble {winner['mean']:.5f}; comparator {best}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    candidates = p.add_mutually_exclusive_group(required=True)
    candidates.add_argument("--primary")
    candidates.add_argument("--candidates", nargs="+")
    p.add_argument("--controls", nargs="+")
    p.add_argument("--folders", nargs="+", type=Path, required=True)
    p.add_argument("--pretrained", type=Path)
    select(p.parse_args())
