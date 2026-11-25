"""Fit a separate donor-disjoint extracellular exchange baseline."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from data_pipeline.download import file_digest
from metacompass.expanded_registry import key
from metacompass.v71_data import json_write


def fit_predict(x, y, train, query, alpha):
    keep = np.isfinite(x[train]).all(0) & (np.nanstd(x[train], axis=0) > 0)
    reference = x[train][:, keep]
    mean, std = reference.mean(0), reference.std(0)
    a = (reference - mean) / std
    b = (x[query][:, keep] - mean) / std
    b = np.nan_to_num(b, nan=0)
    return Ridge(alpha=alpha).fit(a, y[train]).predict(b)


def run(packet, output, seed):
    with np.load(packet, allow_pickle=False) as p:
        x, y, donors, names = (p[n] for n in ("rna", "targets", "donors", "features"))
    if len(set(donors)) < 8 or not np.isfinite(y).all():
        raise ValueError("Exchange development probe requires observed labels and independent donor support")
    query_donors = set(sorted(set(donors), key=lambda d: key(f"exchange-v1.2/{seed}/{d}"))[:max(4,len(set(donors))//4)])
    fitting = np.flatnonzero(~np.isin(donors, sorted(query_donors)))
    query = np.flatnonzero(np.isin(donors, sorted(query_donors)))
    folds = list(GroupKFold(4).split(x[fitting], groups=donors[fitting]))
    # Scale penalty to the frozen gene-axis size for small-sample ridge.
    penalty = {}
    for param in (.01, .1, 1., 10.):
        alpha = param*x.shape[1]
        values = []
        for first, second in folds:
            train, dev = fitting[first], fitting[second]
            pred = fit_predict(x,y,train,dev,alpha)
            spread = np.std(y[train],axis=0).clip(1e-9)
            values.append(np.square((pred-y[dev])/spread).mean())
        penalty[alpha] = float(np.mean(values))
    alpha = min(penalty, key=penalty.get)
    pred = fit_predict(x,y,fitting,query,alpha)
    baseline = np.broadcast_to(y[fitting].mean(0), pred.shape)
    scores = {}
    for j, name in enumerate(names):
        target = y[query,j]
        scores[str(name)] = {"ridge_rmse":float(np.sqrt(np.square(target-pred[:,j]).mean())),
                             "fit_mean_rmse":float(np.sqrt(np.square(target-baseline[:,j]).mean())),
                             "ridge_spearman": float(spearmanr(target,pred[:,j]).statistic)}
    json_write(output, {"role":"orthogonal donor-disjoint development", "seed":seed,
                        "fitting_donors":len(set(donors[fitting])), "development_donors":len(query_donors),
                        "fit_and_development_overlap":0, "alpha":alpha, "scores":scores,
                        "packet_sha256":file_digest(packet)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=3019, type=int)
    run(**vars(parser.parse_args()))
