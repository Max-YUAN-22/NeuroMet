"""Published TIDE reference and train/development-only linear selection."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from data_pipeline.download import file_digest


TIDE_REF = "898f609af1f5130e8491173bce3a21cfbdd882d1"


def select_linear(x, y, fit, development, cohorts, candidates, seed, elastic=False, l1_ratio=.5):
    candidates = list(dict.fromkeys(candidates))
    if not candidates or (len(candidates) > 1 and not development.any()):
        raise ValueError("Linear model selection requires declared candidates and a development set")
    models = []
    for c in candidates:
        if elastic:
            kwargs = {"solver": "saga", "max_iter": 5000, "l1_ratio": l1_ratio}
        else:
            kwargs = {}
        model = LogisticRegression(C=c, random_state=seed, **kwargs).fit(x[fit], y[fit])
        losses = [log_loss(y[ix], model.predict_proba(x[ix])[:, 1], labels=[0, 1])
                  for name in sorted(set(cohorts[development]))
                  for ix in [development & (cohorts == name)]]
        models.append((float(np.mean(losses)) if losses else 0., c, model))
    score, c, model = min(models, key=lambda item: (item[0], item[1]))
    return model, {"selected_c": c, "development_bce": score if development.any() else None}


class TideReference:
    """Apply the authors' signature core with an externally provided baseline."""

    def __init__(self):
        from tidepy import GENE_REF_PATH, MODEL_DB_PATH, model

        expected = {
            GENE_REF_PATH: "84bbe059c0112d8504f49a2a35f8a58b8ec891c16db66eae5b282f57eca4ade6",
            MODEL_DB_PATH: "d03134d78333f19c8c7cbdfe67e1bcb651fcd4654d66f1016beef14be44b2a0c",
        }
        if any(file_digest(Path(path)) != digest for path, digest in expected.items()):
            raise ValueError("TIDE signature data fail pinned SHA-256 checks")
        self.mapping = pd.read_pickle(GENE_REF_PATH)["Symbol"]
        if not self.mapping.index.is_unique:
            raise ValueError("Expected a unique official TIDE symbol map")
        self.weights = pd.read_pickle(MODEL_DB_PATH)["tide"]
        self.predict = model.tide_pred

    def prepare(self, expression):
        raw = expression.T
        mapped = self.mapping.reindex(raw.index.str.upper())
        raw = raw.loc[mapped.notna().to_numpy()].copy()
        raw.index = mapped.dropna().astype(int).to_numpy()
        grouped = raw.groupby(level=0).mean()
        return np.log2(1 + grouped)

    def score(self, train, test, cancer, pretreat=None):
        # Averages from fit patients only, with equal weighting of development cohorts.
        reference = pd.concat([data.mean(axis=1) for data in train], axis=1, join="inner").mean(axis=1)
        centered = test.reindex(index=test.index.intersection(reference.index)).sub(reference, axis=0)
        centered = centered.loc[centered.notna().all(axis=1)]
        if len(centered) < 1000 or not {925, 926, 3001, 3002, 5551} <= set(centered.index):
            raise ValueError("Too few common TIDE genes or missing CTL markers")
        if pretreat is None:
            pretreat = np.zeros(len(test.columns), dtype=bool)
        scores = pd.concat([
            self.predict(centered.loc[:, np.asarray(pretreat) == flag], cancer=cancer,
                         tide_model=self.weights, pretreat=flag)["TIDE"]
            for flag in (False, True) if (np.asarray(pretreat) == flag).any()
        ]).loc[test.columns].to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite TIDE score")
        return -scores, len(centered)
