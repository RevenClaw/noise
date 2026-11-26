"""V3: ensemble of diverse base models, all trained with the V2 confidence weights.

Step 1 (per base model, cached in features/v3_<name>.npz):
    out-of-fold probabilities on checked clips (same folds/seeds for every model)
    + test probabilities from a model fitted on all training rows.
Step 2: blend weights tuned on the OOF predictions (prior-weighted MAP@3).

    python -m src.v3_ensemble base svm lgbm xgb logreg svm_boaw
    python -m src.v3_ensemble blend
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy.optimize import minimize

from src import models as M
from src.cv import map3_proba, prior_weights, run_cv, write_submission
from src.data import FEAT, ROOT
from src.v2_noise import BEST, make_train_set, setup, unchecked_oof

SEEDS = (0, 1)

CFG = dict(BEST)


def feature_sets(X, Xt):
    import pandas as pd
    from src.data import load_meta
    train, test, _ = load_meta()
    E = np.nan_to_num(pd.read_pickle(FEAT / "train_extra.pkl").loc[train["id"]].values.astype(np.float32))
    Et = np.nan_to_num(pd.read_pickle(FEAT / "test_extra.pkl").loc[test["id"]].values.astype(np.float32))
    sets = {"stats": (X, Xt), "statsx": (np.hstack([X, E]), np.hstack([Xt, Et]))}
    if (FEAT / "boaw512_train.npy").exists():  # bag-of-audio-words experiment (src/vocab.py), not in the final model
        sets["boaw"] = (np.load(FEAT / "boaw512_train.npy"), np.load(FEAT / "boaw512_test.npy"))
    if (FEAT / "train_harm.pkl").exists():  # pitch / harmonic block (src/features_harm.py)
        H = np.nan_to_num(pd.read_pickle(FEAT / "train_harm.pkl").loc[train["id"]].values.astype(np.float32))
        Ht = np.nan_to_num(pd.read_pickle(FEAT / "test_harm.pkl").loc[test["id"]].values.astype(np.float32))
        sets["statsxh"] = (np.hstack([X, E, H]), np.hstack([Xt, Et, Ht]))
    return sets


BASE = {
    #  name       (feature set, model factory, n_jobs for CV folds, extra cfg)
    "svm":      ("stats", lambda: M.svm(), 5, {}),
    "logreg":   ("stats", lambda: M.logreg(C=0.05), 5, {}),
    "lgbm":     ("stats", lambda: M.lgbm(n_estimators=400, learning_rate=0.05, colsample_bytree=0.2,
                                         max_bin=63, num_leaves=15, min_child_samples=8), 1, {"w_chk": 3, "mode": None}),
    "xgb":      ("stats", lambda: M.xgbc(n_estimators=400, learning_rate=0.08, max_depth=5,
                                         colsample_bytree=0.2, max_bin=64), 1, {"w_chk": 3, "mode": None}),
    "svm_boaw": ("boaw", lambda: M.svm(C=10.0), 5, {}),
    # extended features (stats + temporal extras), added after the extra-feature experiment
    "lgbm_x":   ("statsx", lambda: M.lgbm(n_estimators=400, learning_rate=0.05, colsample_bytree=0.2,
                                         max_bin=63, num_leaves=15, min_child_samples=8), 1, {"w_chk": 3, "mode": None}),
    "xgb_x":    ("statsx", lambda: M.xgbc(n_estimators=400, learning_rate=0.08, max_depth=5,
                                         colsample_bytree=0.2, max_bin=64), 1, {"w_chk": 3, "mode": None}),
    "svm_x":    ("statsx", lambda: M.svm(), 5, {}),
    "logreg_x": ("statsx", lambda: M.logreg(C=0.05), 5, {}),
    # + pitch / harmonic features
    "lgbm_xh":  ("statsxh", lambda: M.lgbm(n_estimators=400, learning_rate=0.05, colsample_bytree=0.2,
                                          max_bin=63, num_leaves=15, min_child_samples=8), 1, {"w_chk": 3, "mode": None}),
    "xgb_xh":   ("statsxh", lambda: M.xgbc(n_estimators=400, learning_rate=0.08, max_depth=5,
                                          colsample_bytree=0.2, max_bin=64), 1, {"w_chk": 3, "mode": None}),
    "svm_xh":   ("statsxh", lambda: M.svm(), 5, {}),
    "logreg_xh": ("statsxh", lambda: M.logreg(C=0.05), 5, {}),
}


def run_base(name, do_cv=True):
    """CV (optional) + final fit for one member; caches OOF (if CV ran) and test probabilities."""
    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    P = unchecked_oof(X, y, chk, C)
    fs, make, jobs, extra = BASE[name]
    F, Ft = feature_sets(X, Xt)[fs]
    cfg = {**CFG, **extra}

    def fp(tr, va):
        rows, labs, w = make_train_set(tr, y, chk, P, cfg)
        return M.full_proba(M.fit(make(), F[rows], labs, w), F[va], C)

    t = time.time()
    r = run_cv(fp, train, classes, seeds=SEEDS, verbose=False, n_jobs=jobs) if do_cv else None
    rows, labs, w = make_train_set(np.arange(len(y)), y, chk, P, cfg)
    test_p = M.full_proba(M.fit(make(), F[rows], labs, w), Ft, C)
    if r is None:
        np.savez(FEAT / f"v3_{name}.npz", test=test_p)
        print(f"{name:9s} fitted (no CV)  {time.time()-t:.0f}s", flush=True)
    else:
        np.savez(FEAT / f"v3_{name}.npz", oof=r["oof"], mask=r["oof_mask"], test=test_p)
        print(f"{name:9s} wMAP {r['mean']:.4f} ± {r['std']:.4f} unw {r['unweighted']:.4f}  {time.time()-t:.0f}s", flush=True)
    return r


def blend(names=None):
    train, test, classes, X, Xt, y, chk = setup()
    names = names or sorted(p.stem[3:] for p in FEAT.glob("v3_*.npz"))
    Z = {n: np.load(FEAT / f"v3_{n}.npz") for n in names}
    m = Z[names[0]]["mask"]
    yl = np.asarray(train["label"])[m]
    pw = prior_weights(train)[m]
    O = np.stack([Z[n]["oof"][m] for n in names])      # (M, n, C)
    T = np.stack([Z[n]["test"] for n in names])
    for n, o in zip(names, O):
        print(f"  {n:9s} pooled OOF wMAP {map3_proba(yl, o, classes, pw):.4f}")

    def score(w, geo=False):
        w = np.abs(w) / np.abs(w).sum()
        if geo:
            p = np.exp(np.tensordot(w, np.log(O + 1e-6), 1))
        else:
            p = np.tensordot(w, O, 1)
        return map3_proba(yl, p, classes, pw)

    eq = np.ones(len(names)) / len(names)
    print(f"equal-weight mean: {score(eq):.4f} | geometric: {score(eq, True):.4f}")
    # MAP is piecewise constant -> optimise a smooth surrogate (prior-weighted log loss), then report MAP
    idx = np.searchsorted(classes, yl)

    def nll(w):
        w = np.abs(w) / np.abs(w).sum()
        p = np.tensordot(w, O, 1)
        return -np.average(np.log(p[np.arange(len(idx)), idx] + 1e-9), weights=pw)

    res = minimize(nll, eq, method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-4, fatol=1e-6))
    wopt = np.abs(res.x) / np.abs(res.x).sum()
    print("log-loss-optimal weights:", dict(zip(names, wopt.round(3))), f"-> wMAP {score(wopt):.4f}")
    return names, wopt, eq, T, test, classes


def write(names, w, T, test, classes, tag):
    p = np.tensordot(w, T, 1)
    out = ROOT / "submissions" / f"{tag}.csv"
    write_submission(test["id"], p, classes, out)
    np.save(FEAT / f"{tag}_test_proba.npy", p)
    print("wrote", out)


if __name__ == "__main__":
    if sys.argv[1] == "base":
        for n in sys.argv[2:]:
            run_base(n)
    elif sys.argv[1] == "blend":
        blend(sys.argv[2:] or None)


# final V3: every member on the extended (base + temporal extras) features
V3_MEMBERS = ["lgbm_x", "xgb_x", "svm_x", "logreg_x", "win3_lgbm_x", "win3_xgb_x"]


def submit_v3(names=V3_MEMBERS, tag="v3_final_geo6x_em", use_em=True, beta=1.0):
    """Equal-weight geometric mean (log-probability average) of the cached members,
    optionally followed by EM test-prior adaptation."""
    from src.prior_em import adjust, em_prior
    train, test, classes, X, Xt, y, chk = setup()
    T = np.stack([np.load(FEAT / f"v3_{n}.npz")["test"] for n in names])
    p = np.exp(np.log(T + 1e-6).mean(0))
    p /= p.sum(1, keepdims=True)
    if use_em:
        n = np.bincount(y, minlength=len(classes))
        pin = n / n.sum()
        p = adjust(p, pin, em_prior(p, pin), beta)
    np.save(FEAT / f"{tag}_test_proba.npy", p)
    out = ROOT / "submissions" / f"{tag}.csv"
    write_submission(test["id"], p, classes, out)
    print("wrote", out)


if __name__ == "__main__" and sys.argv[1] == "submit":
    submit_v3()
