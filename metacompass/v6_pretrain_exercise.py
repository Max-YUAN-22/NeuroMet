"""Donor-held transfer to measured post-exercise plasma metabolite changes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from data_pipeline.download import file_digest
from metacompass.v6_corpus import acquire_ipop, align_ensembl, MET, RNA, VISITS
from metacompass.v6_pretrain import load_encoder, MetabolicEncoder, transform


def data(raw, axis):
    acquire_ipop(raw, False)
    expression = pd.read_csv(raw / RNA, index_col=0)
    metabolites = pd.read_csv(raw / MET, index_col=0)
    visits = pd.read_csv(raw / VISITS)
    visits = visits.loc[visits.Event == "Exercise"].copy()
    visits["time"] = visits.VisitID.str.extract(r"-(E1[1-5])$", expand=False)
    visits = visits.dropna(subset=["time"])
    visits["canonical"] = visits.SubjectID + "-" + visits.time
    if visits.canonical.duplicated().any():
        raise ValueError("Duplicate donor-time records")
    ids = sorted(set(visits.canonical) & set(expression.index) & set(metabolites.index))
    pos = {key: i for i, key in enumerate(ids)}
    visits = visits.set_index("canonical").loc[ids]
    base = visits.SubjectID + "-E11"
    post = (visits.time != "E11") & base.isin(pos)
    y = metabolites.loc[ids].to_numpy(dtype=float)
    if not np.isfinite(y).all() or y.min() <= 0:
        raise ValueError("The pinned released intensity matrix must be positive and complete")
    xi, seen = transform(align_ensembl(expression.loc[ids], axis))
    left = np.flatnonzero(post)
    right = base[post].map(pos).to_numpy(dtype=int)
    delta = np.log2(y[left] / y[right])
    return xi, seen, left, right, delta, visits[post], metabolites.columns.tolist()


def predictions(embedding, changes, times, train, query, alpha):
    # Remove the mean training response at each time, including the common RNA shift.
    x, y = embedding.copy(), changes.copy()
    for time in np.unique(times):
        sub = train & (times == time)
        if not sub.any():
            raise ValueError("Time missing in fitting donors")
        x[times == time] -= x[sub].mean(0)
        y[times == time] -= y[sub].mean(0)
    scale = x[train].std(axis=0)
    keep = scale > 1e-5
    x = (x[:,keep] / scale[keep]).clip(-8,8)
    xt = x[train]
    gram = xt @ xt.T / xt.shape[1]
    gram.flat[::len(gram) + 1] += alpha
    return (x[query] @ xt.T / xt.shape[1]) @ np.linalg.solve(gram, y[train])


def correlations(truth, pred):
    yr, pr = rankdata(truth, axis=0), rankdata(pred, axis=0)
    yr -= yr.mean(0)
    pr -= pr.mean(0)
    spread = np.sqrt((yr*yr).sum(0) * (pr*pr).sum(0))
    corr = np.divide((yr*pr).sum(0), spread, out=np.zeros_like(spread), where=spread>0)
    corr[~yr.any(axis=0)] = np.nan
    return corr


def run(args):
    axis = json.loads(args.axis.read_text())
    xi, seen, left, right, y, visits, analytes = data(args.raw, axis)
    donors, times = visits.SubjectID.to_numpy(), visits.time.to_numpy()
    fold_members = np.array_split(np.random.default_rng(3019).permutation(sorted(set(donors))), 4)
    views = {"RNA": xi}
    torch.set_num_threads(2)
    for path in args.encoders:
        spec = torch.load(path, weights_only=True, map_location="cpu")["architecture"]
        torch.manual_seed(3019)
        for label, net in [("pretrained", load_encoder(path,axis)), ("initialized", MetabolicEncoder(**spec))]:
            with torch.inference_mode():
                views[f"{label}_{net.width}"] = net.eval().encode(torch.from_numpy(xi), torch.from_numpy(seen)).numpy()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows, details, forecasts = [], [], {}
    for model, v in views.items():
        diff = v[left] - v[right]
        forecasts[model] = np.zeros_like(y)
        for fold, members in enumerate(fold_members):
            held = np.isin(donors, members)
            p = predictions(diff, y, times, ~held, held, 1.)
            forecasts[model][held] = p
            for time in sorted(set(times)):
                same_time = times[held] == time
                values = correlations(y[held][same_time], p[same_time])
                rows.append(dict(model=model, fold=fold, time=time, held_donors=len(members),
                                 scored_donors=int(same_time.sum()), analytes=int(np.isfinite(values).sum()),
                                 median_spearman=float(np.nanmedian(values))))
                details.extend(dict(model=model, fold=fold, time=time, analyte=key, rho=score)
                               for key,score in zip(analytes,values,strict=True))
    # Resample held donors within the original CV fold, keeping their observed timepoints together.
    # The interval conditions on the fitted models and on the original donor partition.
    rng = np.random.default_rng(9419)
    resampled = {name: [] for name in forecasts}
    row_of = {(donor,time): i for i,(donor,time) in enumerate(zip(donors,times,strict=True))}
    for _ in range(300):
        draw = {name: [] for name in forecasts}
        for members in fold_members:
            block = rng.choice(members, size=len(members), replace=True)
            for time in sorted(set(times)):
                rows_at_time = [row_of[key] for d in block if (key := (d,time)) in row_of]
                if len(set(rows_at_time)) < 3:
                    continue
                truth = y[rows_at_time]
                for name, pred in forecasts.items():
                    draw[name].append(np.nanmedian(correlations(truth, pred[rows_at_time])))
        for name, values in draw.items():
            resampled[name].append(float(np.nanmean(values)))
    contrasts = []
    for name, values in resampled.items():
        for reference in ["RNA"] + ([name.replace("pretrained", "initialized")] if name.startswith("pretrained") else []):
            delta = np.asarray(values) - resampled[reference]
            contrasts.append(dict(model=name, reference=reference,
                lower=float(np.quantile(delta,.025)), upper=float(np.quantile(delta,.975)),
                bootstrap_replicates=len(delta)))
    pd.DataFrame(contrasts).to_csv(output / "exercise_bootstrap.csv", index=False)
    np.savez_compressed(output / "exercise_forecasts.npz", **forecasts, visits=np.array(visits.index, dtype=str),
                        analytes=np.array(analytes, dtype=str))
    table = pd.DataFrame(rows)
    table.to_csv(output / "exercise_folds.csv", index=False)
    pd.DataFrame(details).to_csv(output / "exercise_targets.csv.gz", index=False,
                                 compression={"method":"gzip","mtime":0})
    (output / "exercise_manifest.json").write_text(json.dumps(dict(
        held_donors_by_fold=[x.tolist() for x in fold_members], profile_count=len(xi), delta_pairs=len(y),
        time_observations=visits.time.value_counts().to_dict(), source_sha256={name:file_digest(args.raw/name) for name in (MET,RNA,VISITS)},
        encoder_sha256={str(p):file_digest(p) for p in args.encoders}, alpha=1., axis_sha256=file_digest(args.axis),
        estimand="equal mean over fold and postexercise time of median across all 728 analyte correlations",
    ),indent=2) + "\n")
    print(table.groupby("model").median_spearman.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoders", type=Path, nargs="+")
    parser.add_argument("--axis", type=Path, default=Path("data/v6/pretrain/axis.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/v6/source/ipop"))
    parser.add_argument("--output", type=Path, default=Path("docs/metabolic-v6-results/pretraining/exercise"))
    run(parser.parse_args())
