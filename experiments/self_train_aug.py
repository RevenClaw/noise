"""Self-training on top of an augmented clip-level member (leakage-free CV).

Per outer fold (same checked-only folds/seeds as every other member):
  1. fit the member on the fold's training rows (+ augmented copies of its checked clips)
  2. predict the test clips, adapt to the test prior with EM (beta), keep clips whose
     top probability >= tau as pseudo-labelled rows with weight w_pl * confidence
  3. refit on training rows + pseudo rows and predict the held-out checked clips
The final model repeats 1-3 on all training rows. Self-training on unlabelled
recordings is listed as allowed in PS4 ("methods for ... partly labelled data").

    python -m experiments.self_train_aug lgbm_xha2 --tau 0.7 --w_pl 1.0 --beta 0.5
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from src import models as M
from src.aug_train import CLIP, _save, load_aug_clip
from src.cv import run_cv
from src.prior_em import adjust, em_prior
from src.v2_noise import make_train_set, setup, unchecked_oof
from src.v3_ensemble import feature_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("member")
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--w_pl", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--jobs", type=int, default=1, help="CV folds in parallel")
    a = ap.parse_args()

    make, cfg, augs, w_aug, *pre = CLIP[a.member]
    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    P = unchecked_oof(X, y, chk, C)
    F, Ft = feature_sets(X, Xt)["statsxh"]
    asrc, FA = load_aug_clip(train, test, augs, *pre)
    n = np.bincount(y, minlength=C)
    pin = n / n.sum()

    def train_set(tr):
        rows, labs, w = make_train_set(tr, y, chk, P, cfg)
        idx = np.flatnonzero(np.isin(asrc, tr))
        wsrc = np.zeros(len(y))
        wsrc[rows] = w
        return (np.vstack([F[rows], FA[idx]]), np.concatenate([labs, y[asrc[idx]]]),
                np.concatenate([w, wsrc[asrc[idx]] * w_aug]))

    def two_stage(tr):
        Xf, yf, wf = train_set(tr)
        m = M.fit(make(), Xf, yf, wf)
        pt = M.full_proba(m, Ft, C)
        pt = adjust(pt, pin, em_prior(pt, pin), a.beta)
        conf = pt.max(1)
        sel = np.flatnonzero(conf >= a.tau)
        m2 = M.fit(make(), np.vstack([Xf, Ft[sel]]), np.concatenate([yf, pt[sel].argmax(1)]),
                   np.concatenate([wf, a.w_pl * conf[sel]]))
        return m2, len(sel)

    def fp(tr, va):
        m2, _ = two_stage(tr)
        return M.full_proba(m2, F[va], C)

    name = f"{a.member}_st{a.tau:g}"
    t = time.time()
    r = run_cv(fp, train, classes, seeds=(0, 1), verbose=False, n_jobs=a.jobs)
    np.savez(f"features/oof_{name}.npz", oof=r["oof"], mask=r["oof_mask"])
    print(f"{name} CV wMAP {r['mean']:.4f} ± {r['std']:.4f} unw {r['unweighted']:.4f}", flush=True)
    m2, k = two_stage(np.arange(len(y)))
    print(f"{name} final model used {k} pseudo-labelled test clips", flush=True)
    _save(name, r, M.full_proba(m2, Ft, C), t)


if __name__ == "__main__":
    main()
