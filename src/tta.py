"""Test-time augmentation check for a clip-level member.

Each held-out checked clip is predicted as itself and as its augmented copies
(which already exist for every checked clip); the copies' log-probabilities are
averaged with the original's. Training is unchanged (augmented copies of the
training-fold clips only), so the comparison plain vs TTA is paired and leak-free.

    python -m src.tta lgbm_xha2
"""
from __future__ import annotations

import sys

import numpy as np

from src import models as M
from src.aug_train import CLIP, load_aug_clip
from src.cv import checked_folds, map3_proba, prior_weights
from src.data import FEAT
from src.v2_noise import make_train_set, setup, unchecked_oof
from src.v3_ensemble import feature_sets

TTA_SETS = {
    "r1": ["ps+2", "ps-2", "ts0.85n", "ts1.2n", "ps+1n", "ps-1n"],
    "mild": ["ps+1n", "ps-1n", "ts0.85n", "ts1.2n"],
    "mild2": ["ps+1n", "ps-1n"],
}


def main(name):
    make, cfg, augs, w_aug, *pre = CLIP[name]
    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    P = unchecked_oof(X, y, chk, C)
    F, _ = feature_sets(X, Xt)["statsxh"]
    asrc, FA = load_aug_clip(train, test, augs, *pre)
    import pandas as pd
    meta1 = pd.read_csv(FEAT / "aug_meta.csv")                     # round-1 copies used for TTA
    _, FA1 = load_aug_clip(train, test, None, ("aug",))
    oof = {k: np.zeros((len(y), C)) for k in ["plain", *TTA_SETS]}
    cnt = np.zeros(len(y))
    for seed in (0, 1):
        for tr, va in checked_folds(train, 5, seed):
            rows, labs, w = make_train_set(tr, y, chk, P, cfg)
            a = np.flatnonzero(np.isin(asrc, tr))
            wsrc = np.zeros(len(y))
            wsrc[rows] = w
            m = M.fit(make(), np.vstack([F[rows], FA[a]]), np.concatenate([labs, y[asrc[a]]]),
                      np.concatenate([w, wsrc[asrc[a]] * w_aug]))
            lp = np.log(M.full_proba(m, F[va], C) + 1e-6)
            oof["plain"][va] += np.exp(lp)
            sel = np.flatnonzero(np.isin(meta1["src"].values, va))
            la = np.log(M.full_proba(m, FA1[sel], C) + 1e-6)
            pos = pd.Series(np.arange(len(va)), index=va)
            for k, names in TTA_SETS.items():
                s2 = meta1["aug"].values[sel]
                acc, n = lp.copy(), np.ones(len(va))
                for j in np.flatnonzero(np.isin(s2, names)):
                    i = pos[meta1["src"].values[sel[j]]]
                    acc[i] += la[j]
                    n[i] += 1
                g = np.exp(acc / n[:, None])
                oof[k][va] += g / g.sum(1, keepdims=True)
            cnt[va] += 1
            print(".", end="", flush=True)
    msk = cnt > 0
    yl = np.asarray(train["label"])[msk]
    pw = prior_weights(train)[msk]
    print()
    for k, o in oof.items():
        o = o[msk] / cnt[msk, None]
        print(f"{name} {k:6s} wMAP {map3_proba(yl, o, classes, pw):.4f}  unw {map3_proba(yl, o, classes):.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
