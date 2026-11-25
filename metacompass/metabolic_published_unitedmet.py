"""Run the pinned UnitedMet likelihood with RNA-visible, metabolite-masked outer folds."""
import argparse
from contextlib import redirect_stderr
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from data_pipeline.download import file_digest
from metacompass.metabolic_published_protocol import protocol, save_predictions
from metacompass.v71_data import json_write
from metacompass.v71_train import correlation


def fit(x, q, y, genes, steps, seed, log):
    import pyro
    from UnitedMet.impute_met import pyro_model as official

    visible = np.isfinite(x).all(0) & np.isfinite(q).all(0)
    available = np.flatnonzero(visible)
    selected = available[np.argsort(-x[:, available].var(0), kind="stable")[:genes]]
    if not len(selected):
        raise ValueError("No jointly measured RNA predictors")
    yy = y - min(0., float(np.nanmin(y))) + 1.
    data = np.column_stack((np.r_[np.full((len(q), y.shape[1]), np.nan), yy],
                            np.r_[q[:, selected], x[:, selected]]))
    start = np.array([0, len(q)])
    stop = np.array([len(q), len(data)])
    n, j, k, observed, order, _, _ = official.generate_pyro_data(data, 30, 2, np.repeat([0, 1], stop-start))
    if np.any(observed[0, :y.shape[1]]):
        raise ValueError("Query metabolite labels crossed the publication protocol")
    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    with redirect_stderr(log):
        loc_w, scale_w, loc_h, scale_h, history = official.run_pyro_svi(
            n, j, k, 2, start, stop, observed, order, n_steps=steps, lr=.001)
        with tempfile.TemporaryDirectory() as directory:
            _, ranks, _ = official.pyro_posterior(loc_w, scale_w, loc_h, scale_h, 2, start, stop, False,
                                                  list(range(y.shape[1])), directory, seed, num_samples=1000)
    if not np.isfinite(history).all():
        raise ValueError("UnitedMet returned nonfinite loss")
    return -ranks[:len(q)].astype(np.float32), {
        "source_sha256": file_digest(Path(official.__file__)), "steps": len(history),
        "loss_every_100": [float(v) for v in history[::100]], "selected_genes": len(selected),
        "query_assay_labels": 0,
    }


def run(release, scope, ridge, out, genes, steps, panel_names):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    _, panels, folds = protocol(release, scope)
    for p in panels:
        if panel_names and p.name not in panel_names:
            continue
        model = np.full(p.y_fit.shape, np.nan, np.float32)
        with np.load(ridge / f"{p.name}.npz", allow_pickle=False) as old:
            if not (np.array_equal(old["rows"], p.fit_rows) and np.array_equal(old["targets"], p.targets)):
                raise ValueError("UnitedMet and Ridge target/row mismatch")
            control = old["ridge"].copy()
        logs = []
        for i, fold in enumerate(folds):
            start = time.monotonic()
            held = fold[p.fit_rows]
            train = ~held
            if set(p.fit_donors[train]) & set(p.fit_donors[held]):
                raise ValueError("UnitedMet outer donor overlap")
            with (out/f"{p.name}-fold{i}.log").open("w") as log:
                values, metadata = fit(p.x_fit[train], p.x_fit[held], p.y_fit[train], genes, steps, 3019+i, log)
            shared = (np.isfinite(p.y_fit[train]).sum(0) >= 8) & np.isfinite(control[held]).all(0)
            model[held] = np.where(shared, values, np.nan)
            a = correlation(p.y_fit[held], model[held])
            b = correlation(p.y_fit[held], np.where(shared, control[held], np.nan))
            logs.append({"fold": i, "fit_donors": len(set(p.fit_donors[train])),
                         "query_donors": len(set(p.fit_donors[held])), "model": a, "ridge": b,
                         "seconds": time.monotonic()-start, **metadata})
            print(p.name, i, a["rho"], b["rho"], flush=True)
        save_predictions(out, p, {"unitedmet": model, "ridge": control}, folds)
        json_write(out/f"{p.name}.json", {"protocol": "transductive outer-fold rank imputation",
                                         "adapter_sha256": file_digest(Path(__file__)), "folds": logs})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("release", "scope", "ridge", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--genes", type=int, default=256)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--panel-names", nargs="+")
    with threadpool_limits(2):
        run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
