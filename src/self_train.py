"""Self-training with pseudo-labelled test clips (leakage-free CV).

In each outer fold:
  1. fit model on the fold's training rows
  2. predict test, (optionally) EM-adapt to the test prior
  3. add test clips with max prob >= tau as pseudo-labelled rows (weight w_pl * conf)
  4. refit and predict the held-out checked clips

    python -m src.self_train --tau 0.5 0.7 --w_pl 1.0
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from src import models as M
from src.cv import run_cv
from src.prior_em import adjust, em_prior
from src.v2_noise import make_train_set, setup, unchecked_oof


def lgbm_model(n_jobs=3):
    return M.lgbm(n_estimators=400, learning_rate=0.05, colsample_bytree=0.2, max_bin=63,
                  num_leaves=15, min_child_samples=8, n_jobs=n_jobs)


def pseudo_rows(pt, tau, w_pl, train_prior, use_em=True):
    if use_em:
        pt = adjust(pt, train_prior, em_prior(pt, train_prior))
    conf = pt.max(1)
    sel = np.flatnonzero(conf >= tau)
    return sel, pt[sel].argmax(1), w_pl * conf[sel]


def fit_with_pseudo(X, y, w, Xt, sel, lab, wpl, make):
    Xa = np.vstack([X, Xt[sel]])
    ya = np.concatenate([y, lab])
    wa = np.concatenate([w, wpl])
    return M.fit(make(), Xa, ya, wa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, nargs="+", default=[0.5])
    ap.add_argument("--w_pl", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=1)
    a = ap.parse_args()

    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    P = unchecked_oof(X, y, chk, C)
    cfg = dict(w_chk=3)
    n = np.bincount(y, minlength=C)
    pin = n / n.sum()

    for tau in a.tau:
        t = time.time()
        stats = []

        def fp(tr, va):
            rows, labs, w = make_train_set(tr, y, chk, P, cfg)
            m = M.fit(lgbm_model(), X[rows], labs, w)
            for _ in range(a.rounds):
                pt = M.full_proba(m, Xt, C)
                sel, lab, wpl = pseudo_rows(pt, tau, a.w_pl, pin)
                m = fit_with_pseudo(X[rows], labs, w, Xt, sel, lab, wpl, lgbm_model)
            return M.full_proba(m, X[va], C)

        r = run_cv(fp, train, classes, seeds=(0, 1), verbose=False, n_jobs=5)
        print(f"self-train tau={tau} w_pl={a.w_pl} rounds={a.rounds}: wMAP {r['mean']:.4f} ± {r['std']:.4f} "
              f"unw {r['unweighted']:.4f}  {time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
