"""V1 baseline: MFCC mean/std + LightGBM, all labels treated as correct.

    python -m src.v1_baseline
"""
from __future__ import annotations

import numpy as np
import lightgbm as lgb

from src.cv import run_cv, write_submission
from src.data import ROOT, baseline_cols, load_meta, load_stats

PARAMS = dict(
    objective="multiclass",
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=1.0,
    n_jobs=14,
    verbose=-1,
)


def main():
    train, test, classes = load_meta()
    Xtr, Xte = load_stats(train, test)
    cols = baseline_cols(Xtr.columns)
    X, Xt = Xtr[cols].values, Xte[cols].values
    y = np.searchsorted(classes, train["label"].values)
    print(f"V1: {len(cols)} features, {len(classes)} classes")

    def fit_predict(tr, va):
        m = lgb.LGBMClassifier(**PARAMS, random_state=0)
        m.fit(X[tr], y[tr])
        return m.predict_proba(X[va])

    res = run_cv(fit_predict, train, classes, n_splits=5, seeds=(0, 1, 2))

    m = lgb.LGBMClassifier(**PARAMS, random_state=0).fit(X, y)
    out = ROOT / "submissions" / "v1_baseline.csv"
    write_submission(test["id"], m.predict_proba(Xt), classes, out)
    print("wrote", out)
    return res


if __name__ == "__main__":
    main()
