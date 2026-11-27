"""Donor-block analytic kernel Ridge with target-adaptive empirical shrinkage."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, get_lapack_funcs
from scipy.special import ndtri
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from metacompass.nextgen_data import (
    MIN_DONORS, available_mean, disjoint, inner_splits, read_packet, seal, source_sha,
    support, target_rhos, validate_labels,
)
from metacompass.v5_data import rank_expression
from metacompass.v6_baselines import features, kernels, mask_groups

GAMMAS = (0., .25, .5, .75)
PENALTIES = (.05, .25, 1., 4., 16.)
WEIGHTS = (0., .2, .4, .6, .8, 1.)
VIEWS = ("rank", "rbf", "metabolic", "bulkformer")
EXTRA_VIEWS = ("ranknet", "flux")


def _system(gram, alpha, weights, y):
    if alpha <= 0 or gram.shape != (len(y), len(y)) or len(weights) != len(y) or np.any(weights <= 0):
        raise ValueError("Ridge requires a square Gram, positive weights and positive penalty")
    regularized = np.array(gram, dtype=float, copy=True)
    regularized.flat[::len(y) + 1] += alpha / weights
    factor = cho_factor(regularized, check_finite=False)
    rhs = np.column_stack([y, np.ones(len(y))])
    dual = cho_solve(factor, rhs, check_finite=False)
    one = dual[:, -1]
    intercept = dual[:, :-1].sum(0) / one.sum()
    return factor, one, intercept, dual[:, :-1] - one[:, None] * intercept


def analytical_donor_loo(gram, y, donors, alpha, weights=None):
    """Delete every specimen of a donor from a fixed kernel and fixed weight objective."""
    y = np.asarray(y, dtype=float)
    one_target = y.ndim == 1
    if one_target:
        y = y[:, None]
    donors = np.asarray(donors)
    if len(np.unique(donors)) < 2 or len(donors) != len(y) or not np.isfinite(y).all():
        raise ValueError("Analytic deletion needs at least two observed donor blocks")
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    factor, one, _, dual = _system(gram, alpha, weights, y)
    triangle, lower = factor
    potri = get_lapack_funcs("potri", (triangle,))
    half, status = potri(triangle, lower=lower, overwrite_c=True)
    if status:
        raise np.linalg.LinAlgError("Failed to invert the Ridge system")
    inverse = np.tril(half) if lower else np.triu(half)
    inverse = inverse + inverse.T - np.diag(inverse.diagonal())
    projected = inverse - np.outer(one, one) / one.sum()
    _, indexes, counts = np.unique(donors, return_inverse=True, return_counts=True)
    pred = np.empty_like(y)
    singleton = counts[indexes] == 1
    pred[singleton] = y[singleton] - dual[singleton] / projected.diagonal()[singleton, None]
    if not singleton.all():
        order = np.argsort(indexes, kind="stable")
        groups = np.split(order, np.cumsum(counts)[:-1])
        for size in np.unique(counts[counts > 1]):
            rows = np.stack([groups[i] for i in np.flatnonzero(counts == size)])
            systems = projected[rows[:, :, None], rows[:, None, :]]
            pred[rows] = y[rows] - np.linalg.solve(systems, dual[rows])
    return pred[:, 0] if one_target else pred


def quantile_match(train, query, study):
    """Match each unlabeled query cohort's marginal ranks to reference RNA."""
    result = np.array(query, dtype=np.float32, copy=True)
    finite_train = np.isfinite(train).all(0)
    for cohort in np.unique(study):
        take = np.flatnonzero(study == cohort)
        if len(take) < 2:
            continue
        dense = finite_train & np.isfinite(query[take]).all(0)
        dense = dense if len(train) >= 2 else np.zeros_like(dense)
        if dense.any():
            ranks = rankdata(query[np.ix_(take, dense)], axis=0)
            positions = (ranks - .5) / len(take) * (len(train) - 1)
            lower = positions.astype(np.intp)
            sorted_fit = np.sort(train[:, dense], axis=0)
            columns = np.arange(sorted_fit.shape[1])
            left = sorted_fit[lower, columns]
            right = sorted_fit[np.minimum(lower + 1, len(train) - 1), columns]
            result[np.ix_(take, dense)] = left + (right - left) * (positions - lower)
        for j in np.flatnonzero(~dense):
            fit = train[np.isfinite(train[:, j]), j]
            observed = np.isfinite(query[take, j])
            if len(fit) >= 2 and observed.sum() >= 2:
                ranks = rankdata(query[take[observed], j])
                result[take[observed], j] = np.quantile(fit, (ranks - .5) / len(ranks))
    return result


def kernel_bank(fit, query, metabolic, views, alignment, auxiliary=None):
    if alignment not in ("inductive", "quantile"):
        raise ValueError("Unknown alignment track")
    x, q = fit.x, query.x
    # Inductive collection is unchanged by adding an unrelated query sample.
    if alignment == "quantile":
        q = quantile_match(x, q, query.study)
    log = features(x, q, "log")[:2]
    if log[0].shape[1] == 0:
        raise ValueError("No variable fitting RNA genes remain")
    # Keep single-profile and batched inductive queries equivalent even when
    # BLAS uses different accumulation paths for vectors and matrices.
    log = tuple(array.astype(np.float64) for array in log)
    bank = {"raw": kernels(*log, "linear")}
    for view in views:
        if view == "rank":
            pair = features(ndtri(rank_expression(x)[0]), ndtri(rank_expression(q)[0]), "log")[:2]
        elif view == "rbf":
            pair = log
        elif view == "metabolic":
            pair = features(x[:, metabolic], q[:, metabolic], "log")[:2]
        elif view == "flux":
            pair = features(*auxiliary["flux"], "log")[:2]
        else:
            pair = features(fit.tokens, query.tokens, "log")[:2]
        if not pair[0].shape[1]:
            bank[view] = bank["raw"]
        else:
            left, right = (array.astype(np.float64, copy=False) for array in pair)
            bank[view] = kernels(left, right, "rbf" if view == "rbf" else "linear")
    return bank


def option_grid(views, penalties, weights):
    candidates = [((), 0., alpha) for alpha in penalties]
    auxiliary = [(view,) for view in views]
    if len(views) > 1:
        auxiliary.append(tuple(views))
    candidates += [(group, w, alpha) for group in auxiliary for w in weights if w > 0 for alpha in penalties]
    return candidates


def mixed_kernel(bank, option, component=0):
    views, weight, _ = option
    raw = bank["raw"][component]
    if not weight:
        return raw
    if not 0 < weight <= 1 or not views:
        raise ValueError("Positive convex weights require an auxiliary kernel")
    auxiliary = bank[views[0]][component] if len(views) == 1 else np.mean(
        [bank[view][component] for view in views], axis=0
    )
    return auxiliary if weight == 1 else (1 - weight) * raw + weight * auxiliary


def donor_weights(donors):
    _, inverse, counts = np.unique(donors, return_inverse=True, return_counts=True)
    return 1. / counts[inverse]


def loo_scores(bank, options, fit, y, minimum):
    valid = support(y, fit.donor, minimum)
    masks = list(mask_groups(y, valid, minimum))
    scores = np.full((len(options), len(fit.targets)), np.nan)
    duplicates = {key for key, pair in bank.items()
                  if key != "raw" and np.allclose(pair[0], bank["raw"][0], rtol=1e-7, atol=1e-8)}
    raw_index = {option[2]: i for i, option in enumerate(options) if option[1] == 0}
    for i, opt in enumerate(options):
        views, weight, alpha = opt
        if weight and set(views) <= duplicates:
            scores[i] = scores[raw_index[alpha]]
            continue
        gram = mixed_kernel(bank, opt)
        predicted = np.full_like(y, np.nan)
        for rows, cols in masks:
            donors = fit.donor[rows]
            if len(np.unique(donors)) < 2:
                continue
            predicted[np.ix_(rows, cols)] = analytical_donor_loo(
                gram[np.ix_(rows, rows)], y[np.ix_(rows, cols)], donors, alpha, donor_weights(donors)
            )
        scores[i] = target_rhos(y, predicted, fit.donor, fit.study, minimum)
        if i == 0 and not np.isfinite(scores[i]).any():
            # A panel can have no study with eight inner-fold donors. Keep the
            # three fitting folds usable with the same preregistered lower bound.
            if minimum > 4:
                return loo_scores(bank, options, fit, y, 4)
    return scores


def choose(scores, gamma):
    global_score = available_mean(scores, axis=1)
    if not np.isfinite(global_score).any():
        return np.zeros(scores.shape[1], dtype=int)
    valid_global = np.where(np.isfinite(global_score), global_score, -np.inf)
    if gamma == 0:
        return np.full(scores.shape[1], np.argmax(valid_global))
    local = np.where(np.isfinite(scores), scores, global_score[:, None])
    utility = (1 - gamma) * valid_global[:, None] + gamma * local
    return np.argmax(np.where(np.isfinite(utility), np.round(utility, 12), -np.inf), axis=0)


def forecast(bank, options, picks, y, donors, minimum=MIN_DONORS):
    predicted = np.full((len(bank["raw"][1]), y.shape[1]), np.nan)
    valid = support(y, donors, minimum)
    for option_id in np.unique(picks[valid]):
        option = options[option_id]
        gram = mixed_kernel(bank, option)
        cross = mixed_kernel(bank, option, 1)
        for rows, cols in mask_groups(y, valid & (picks == option_id), minimum):
            _, _, intercept, dual = _system(gram[np.ix_(rows, rows)], option[2],
                                             donor_weights(donors[rows]), y[np.ix_(rows, cols)])
            predicted[:, cols] = cross[:, rows] @ dual + intercept
    return predicted


class AdaptiveMetaRidge:
    def __init__(self, *, metabolic_genes=(), views=VIEWS, penalties=PENALTIES, weights=WEIGHTS,
                 gammas=GAMMAS, alignment="inductive", minimum=MIN_DONORS):
        self.metabolic_genes = np.asarray(metabolic_genes, dtype=str)
        self.views, self.penalties, self.weights = tuple(views), tuple(penalties), tuple(weights)
        self.gammas, self.alignment, self.minimum = tuple(gammas), alignment, minimum
        if (not set(views) <= set(VIEWS + EXTRA_VIEWS) or not self.penalties or any(a <= 0 for a in penalties)
                or any(not 0 <= w <= 1 for w in weights) or not self.gammas or any(not 0 <= g <= 1 for g in gammas)
                or minimum < 2):
            raise ValueError("Invalid AdaptiveMetaRidge grid")
        if alignment not in ("inductive", "quantile"):
            raise ValueError("Unknown alignment track")

    def fit_predict(self, fit, y, query, *, strategy, flux=None):
        disjoint(fit, query)
        y = validate_labels(fit, y)
        if not support(y, fit.donor, self.minimum).any():
            raise ValueError("No target has enough fitting donors")
        metabolic = np.isin(fit.genes, self.metabolic_genes)
        views = tuple(v for v in self.views if (v != "metabolic" or metabolic.any())
                      and (v not in ("bulkformer", "ranknet") or fit.tokens is not None))
        if "flux" in views and flux is None:
            raise ValueError("The flux kernel requires a fold-local feature builder")

        def bank_for(a, b):
            auxiliary = {"flux": flux(a, b)} if "flux" in views else None
            return kernel_bank(a, b, metabolic, views, self.alignment, auxiliary)
        options = option_grid(views, self.penalties, self.weights)
        scores = {g: [] for g in self.gammas}
        if len(self.gammas) > 1:
            for train, val in inner_splits(fit, strategy):
                a, b = fit.take(train), fit.take(val)
                disjoint(a, b)
                bank = bank_for(a, b)
                ref_score = loo_scores(bank, options, a, y[train], self.minimum)
                for g in self.gammas:
                    pred = forecast(bank, options, choose(ref_score, g), y[train], a.donor, self.minimum)
                    rho = target_rhos(y[val], pred, b.donor, b.study, minimum=4)
                    scores[g].append(float(available_mean(rho)) if np.isfinite(rho).any() else None)
        valid = {g: np.mean(s) for g, s in scores.items() if s and None not in s}
        gamma = max(valid, key=lambda g: (round(valid[g], 12), -g)) if valid else min(self.gammas)
        bank = bank_for(fit, query)
        ref_score = loo_scores(bank, options, fit, y, self.minimum)
        picked = choose(ref_score, gamma)
        global_pick = choose(ref_score, 0.)
        raw = [i for i, opt in enumerate(options) if not opt[1]]
        ridge_pick = np.asarray(raw)[choose(ref_score[raw], 0.)]
        predictions = {
            "predictions": forecast(bank, options, picked, y, fit.donor, self.minimum),
            "global_kernel": forecast(bank, options, global_pick, y, fit.donor, self.minimum),
            "raw_kernel_ridge": forecast(bank, options, ridge_pick, y, fit.donor, self.minimum),
        }

        def record(i):
            v, w, a = options[i]
            return {"views": list(v), "weight": w, "alpha": a}
        info = {
            "inner_cv_scores": {str(g): v for g, v in scores.items()},
            "selected_hyperparams": {"gamma": gamma, "alignment": self.alignment,
                                     "global": record(global_pick[0]), "raw": record(ridge_pick[0]),
                                     "by_target": {t: record(i) for t, i in zip(fit.targets, picked, strict=True)}},
            "trainable_params": 0,
        }
        return predictions, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "query", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--metabolic-genes", type=Path, help="JSON array on the input gene axis")
    parser.add_argument("--alignment", choices=("inductive", "quantile"), default="inductive")
    parser.add_argument("--strategy", choices=("study", "donor"), required=True)
    args = parser.parse_args()
    start = perf_counter()
    a, y = read_packet(args.fit, fitting=True)
    b = read_packet(args.query, fitting=False)
    genes = json.loads(args.metabolic_genes.read_text()) if args.metabolic_genes else ()
    model = AdaptiveMetaRidge(metabolic_genes=genes, alignment=args.alignment)
    with threadpool_limits(4):
        predictions, info = model.fit_predict(a, y, b, strategy=args.strategy)
    seal(args.out, b, predictions, info | {
        "seed": 3019, "git_sha": source_sha(), "gpu_model": "CPU", "query_outcomes_read": 0,
        "wall_seconds": perf_counter() - start,
    })


if __name__ == "__main__":
    main()
