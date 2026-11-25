"""Fold-local reconstruction baselines and a masked pathway expression probe."""

import warnings

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from metacompass.foundation import masked_reconstruction, random_mask


@torch.no_grad()
def simple_baselines(model, values, observed, train, validation, cfg, device):
    model.eval()
    train_values = values[train].numpy().copy()
    train_values[~observed[train].numpy()] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = torch.from_numpy(np.nan_to_num(np.nanmean(train_values, axis=0))).to(device)
        median = torch.from_numpy(np.nan_to_num(np.nanmedian(train_values, axis=0))).to(device)
    rng = torch.Generator().manual_seed(cfg["seed"] + 1)
    totals = dict.fromkeys(("gene_mean", "gene_median", "random_model"), 0.)
    weight = 0
    for begin in range(0, len(validation), cfg["batch_size"]):
        ix = validation[begin:begin + cfg["batch_size"]]
        mask = random_mask(observed[ix], cfg["mask_fraction"], rng)
        n = int(mask.sum())
        if not n:
            continue
        x, observed_batch, mask = [t.to(device) for t in (values[ix], observed[ix], mask)]
        pred, _ = model(x, observed_batch, mask)
        for name, out in (("gene_mean", mean.expand_as(x)), ("gene_median", median.expand_as(x)), ("random_model", pred)):
            totals[name] += n * float(masked_reconstruction(out, x, mask))
        weight += n
    return [{"method": key, "masked_smooth_l1": val / weight, "masked_values": weight} for key, val in totals.items()]


@torch.no_grad()
def representation_probe(trained, random, registry, values, observed, train, validation, cfg, device):
    rng = np.random.default_rng(cfg["seed"])
    train = rng.choice(train, min(1200, len(train)), replace=False)
    ids = np.concatenate((train, validation))
    x, present = values[ids], observed[ids]
    hidden_features = torch.from_numpy(rng.random(x.shape[1]) < .25)
    representations = {}
    for name, model in (("trained", trained), ("random", random)):
        model.eval()
        outputs = []
        for a, b in zip(x.split(cfg["batch_size"]), present.split(cfg["batch_size"]), strict=True):
            c = b & hidden_features
            outputs.append(model.encode(a.to(device), b.to(device), c.to(device)).cpu())
        representations[name] = torch.cat(outputs).numpy()
    rows = []
    for j, pathway in enumerate(registry["pathways"]):
        members = trained.path_gene[j].cpu() > 0
        outcome_mask = members & hidden_features
        input_mask = members & ~hidden_features
        mask = present[:, outcome_mask]
        n = mask.sum(1).numpy()
        if outcome_mask.sum() < 3 or not input_mask.any():
            continue
        target = (x[:, outcome_mask] * mask).sum(1).numpy() / np.maximum(n, 1)
        n_visible = present[:, input_mask].sum(1).numpy()
        observed_mean = (x[:, input_mask] * present[:, input_mask]).sum(1).numpy() / np.maximum(n_visible, 1)
        tr = (np.arange(len(ids)) < len(train)) & (n >= 3)
        val = (np.arange(len(ids)) >= len(train)) & (n >= 3)
        if tr.sum() < 10 or val.sum() < 10:
            continue
        for name, features in {**{key: value[:, j, :] for key, value in representations.items()},
                               "observed_pathway_mean": observed_mean[:, None]}.items():
            scale = StandardScaler().fit(features[tr])
            pred = Ridge(alpha=10).fit(scale.transform(features[tr]), target[tr]).predict(scale.transform(features[val]))
            rows.append({"pathway": pathway["id"], "method": name, "n_validation": int(val.sum()),
                         "spearman": float(spearmanr(pred, target[val]).statistic),
                         "rmse": float(np.sqrt(np.mean((pred - target[val]) ** 2)))})
    return rows
