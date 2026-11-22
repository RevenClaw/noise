"""V2 experiments: full features + noise-aware training (SVM base model).

Leakage-free cleaning: the label-noise detector is trained on *unchecked rows
only*, so its out-of-fold probabilities P_u never see a checked label and can be
shared by every outer CV fold.

    python -m src.v2_noise
"""
from __future__ import annotations

import json
import time

import numpy as np

from src import models as M
from src import noise as N
from src.cv import run_cv, write_submission
from src.data import FEAT, ROOT, load_meta, load_stats


def setup():
    train, test, classes = load_meta()
    Xtr, Xte = load_stats(train, test)
    X = np.nan_to_num(Xtr.values.astype(np.float32))
    Xt = np.nan_to_num(Xte.values.astype(np.float32))
    y = np.searchsorted(classes, np.asarray(train["label"]))
    chk = train["checked"].values == 1
    return train, test, classes, X, Xt, y, chk


def unchecked_oof(X, y, chk, C, seed=0, cache=True):
    """OOF probabilities for unchecked rows from SVMs trained on unchecked rows only."""
    path = FEAT / f"P_unchecked_svm_s{seed}.npy"
    if cache and path.exists():
        return np.load(path)
    u = np.flatnonzero(~chk)
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(5, shuffle=True, random_state=seed)

    def one(tr, va):
        m = M.fit(M.svm(), X[u[tr]], y[u[tr]])
        return va, M.full_proba(m, X[u[va]], C)

    P = np.zeros((len(y), C))
    for va, p in Parallel(n_jobs=5)(delayed(one)(tr, va) for tr, va in skf.split(u, y[u])):
        P[u[va]] = p
    np.save(path, P)
    return P


def make_train_set(tr, y, chk, P, cfg):
    """Apply a cleaning config to training rows ``tr``. Returns (rows, labels, weights)."""
    w = np.where(chk[tr], cfg.get("w_chk", 1.0), 1.0)
    ytr = y[tr].copy()
    mode = cfg.get("mode")
    if mode is None:
        return tr, ytr, w
    flag, sugg = N.confident_flags(P[tr], ytr, chk[tr], P.shape[1], use_checked_thresholds=False,
                                   thr_scale=cfg.get("thr_scale", 1.0))
    if mode == "conf":
        # continuous trust: w_i = clip((P[i, y_i] / t_{y_i}) ** gamma, floor, 1) for unchecked rows
        t = N.class_thresholds(P[tr], ytr, P.shape[1]) * cfg.get("thr_scale", 1.0)
        r = P[tr][np.arange(len(tr)), ytr] / t[ytr]
        wt = np.clip(r ** cfg.get("gamma", 1.0), cfg.get("floor", 0.1), 1.0)
        w = np.where(chk[tr], w, wt)
        return tr, ytr, w
    if mode == "soft":
        T = N.soft_targets(P[tr], ytr, chk[tr], cfg.get("alpha", 0.7))
        rows, labs, wts = N.soft_expand(T, w, top_k=cfg.get("top_k", 2), min_mass=cfg.get("min_mass", 0.15))
        return tr[rows], labs, wts
    keep, ynew, wnew = N.clean(ytr, w, flag, sugg, P[tr], mode=mode,
                               relabel_conf=cfg.get("relabel_conf", 0.5), flag_weight=cfg.get("flag_weight", 0.2))
    return tr[keep], ynew, wnew


def evaluate(cfg, train, classes, X, y, chk, P, seeds=(0, 1), model=lambda: M.svm()):
    C = len(classes)
    target = np.bincount(y, minlength=C)  # test prior ~ overall (noisy) class sizes

    def fp(tr, va):
        rows, labs, w = make_train_set(tr, y, chk, P, cfg)
        m = M.fit(model(), X[rows], labs, w)
        p = M.full_proba(m, X[va], C)
        if cfg.get("beta"):
            p = N.prior_correct(p, np.bincount(labs, weights=w, minlength=C), target, cfg["beta"])
        return p

    return run_cv(fp, train, classes, seeds=seeds, verbose=False, n_jobs=5)


CONFIGS_OLD = [
    dict(name="svm_plain"),
    dict(name="w_chk3", w_chk=3),
    dict(name="w_chk10", w_chk=10),
    dict(name="drop", mode="drop", w_chk=3),
    dict(name="relabel0.5", mode="relabel", relabel_conf=0.5, w_chk=3),
    dict(name="relabel0.7", mode="relabel", relabel_conf=0.7, w_chk=3),
    dict(name="downweight0.2", mode="weight", flag_weight=0.2, w_chk=3),
    dict(name="soft0.7", mode="soft", alpha=0.7, w_chk=3),
    dict(name="soft0.5", mode="soft", alpha=0.5, w_chk=3),
]


CONFIGS_PRIOR = [
    dict(name="downweight0.2", mode="weight", flag_weight=0.2),
    dict(name="dw0.2+prior1", mode="weight", flag_weight=0.2, beta=1.0),
    dict(name="dw0.1+prior1", mode="weight", flag_weight=0.1, beta=1.0),
    dict(name="drop+prior1", mode="drop", beta=1.0),
    dict(name="drop+prior0.5", mode="drop", beta=0.5),
    dict(name="relabel.5+prior1", mode="relabel", relabel_conf=0.5, beta=1.0),
    dict(name="drop_t.5+prior1", mode="drop", thr_scale=0.5, beta=1.0),
    dict(name="dw0.2_t.5+prior1", mode="weight", flag_weight=0.2, thr_scale=0.5, beta=1.0),
    dict(name="dw0.05+prior1", mode="weight", flag_weight=0.05, beta=1.0),
]


CONFIGS = [
    dict(name="conf_g1_f0.1", mode="conf", gamma=1.0, floor=0.1),
    dict(name="conf_g2_f0.1", mode="conf", gamma=2.0, floor=0.1),
    dict(name="conf_g1_f0.2", mode="conf", gamma=1.0, floor=0.2),
    dict(name="conf_g0.5_f0.1", mode="conf", gamma=0.5, floor=0.1),
    dict(name="dw0.3", mode="weight", flag_weight=0.3),
    dict(name="dw0.2_t1.5", mode="weight", flag_weight=0.2, thr_scale=1.5),
]


def main():
    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    t = time.time()
    P = unchecked_oof(X, y, chk, C)
    flag, sugg = N.confident_flags(P, y, chk, C, use_checked_thresholds=False)
    rates = N.estimate_noise_rates(flag, y, chk, C)
    print(f"thr_scale 0.5 flags {N.confident_flags(P, y, chk, C, False, 0.5)[0].sum()}")
    print(f"noise detector ready in {time.time()-t:.0f}s; flagged {flag.sum()} / {(~chk).sum()} unchecked rows")
    print("estimated noise rate per class:", {str(c): float(r) for c, r in zip(classes, rates.round(2))})
    results = {}
    for cfg in CONFIGS:
        t = time.time()
        r = evaluate(cfg, train, classes, X, y, chk, P)
        results[cfg["name"]] = dict(wmap=r["mean"], std=r["std"], unweighted=r["unweighted"])
        print(f"{cfg['name']:14s} wMAP {r['mean']:.4f} ± {r['std']:.4f}  unw {r['unweighted']:.4f}  {time.time()-t:.0f}s", flush=True)
    (ROOT / "features" / "v2_results.json").write_text(json.dumps(results, indent=1))



BEST = dict(name="v2_conf_g1_f0.2", mode="conf", gamma=1.0, floor=0.2)


def submit(cfg=BEST):
    """Fit the V2 model on all training rows and write the test submission."""
    train, test, classes, X, Xt, y, chk = setup()
    P = unchecked_oof(X, y, chk, len(classes))
    rows, labs, w = make_train_set(np.arange(len(y)), y, chk, P, cfg)
    m = M.fit(M.svm(), X[rows], labs, w)
    proba = M.full_proba(m, Xt, len(classes))
    np.save(FEAT / "v2_test_proba.npy", proba)
    out = ROOT / "submissions" / "v2_svm_confweight.csv"
    write_submission(test["id"], proba, classes, out)
    print("wrote", out)


if __name__ == "__main__":
    import sys
    submit() if "--submit" in sys.argv else main()
