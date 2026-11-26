"""Clip- and window-level members trained with the augmented checked clips.

Same CV protocol as every other member (checked-only folds, seeds 0 and 1); an
augmented copy joins a fold's training set only when its source clip does.

    python -m src.aug_train clip lgbm_xha            # clip-level member (see CLIP)
    python -m src.aug_train win  win3_xgb_xha        # window-level member (see WIN)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src import models as M
from src.cv import run_cv
from src.data import FEAT, load_stats
from src.v2_noise import BEST, make_train_set, setup, unchecked_oof
from src.v3_ensemble import feature_sets
from sklearn.ensemble import ExtraTreesClassifier

from src.extra_members import LdaKnn
from src.win_model import clip_mean, load_windows, make_model, window_set

SEEDS = (0, 1)
TREE = {"w_chk": 3, "mode": None}

# name: (model factory, noise cfg, augmentations (None = all), weight of one augmented copy[, file prefixes])
_LGBM = lambda: M.lgbm(n_estimators=400, learning_rate=0.05, colsample_bytree=0.2, max_bin=63,  # noqa: E731
                       num_leaves=15, min_child_samples=8)
R12 = ("aug", "aug2")  # both augmentation rounds (6 + 8 copies per checked clip)
R1U = ("aug", "augu")  # round 1 + 6 copies of each unchecked clip of the small classes
R123 = ("aug", "aug2", "aug3")  # all three rounds: 24 copies per checked clip
R1234 = ("aug", "aug2", "aug3", "aug4")  # four rounds: 36 copies per checked clip
CLIP = {
    "lgbm_xha": (lambda: M.lgbm(n_estimators=400, learning_rate=0.05, colsample_bytree=0.2, max_bin=63,
                                num_leaves=15, min_child_samples=8), TREE, None, 1.0),
    "xgb_xha": (lambda: M.xgbc(n_estimators=400, learning_rate=0.08, max_depth=5, colsample_bytree=0.2,
                               max_bin=64), TREE, None, 1.0),
    "svm_xha": (lambda: M.svm(), dict(BEST), None, 1.0),
    "logreg_xha": (lambda: M.logreg(C=0.05), dict(BEST), None, 1.0),
    "lgbm_xha2": (_LGBM, TREE, None, 1.0, R12),
    "lgbm_xha2h": (_LGBM, TREE, None, 0.5, R12),
    "lgbm_xhau": (_LGBM, TREE, None, 1.0, R1U),
    "lgbm_xha3": (_LGBM, TREE, None, 1.0, R123),
    "xgb_xha3": (lambda: M.xgbc(n_estimators=400, learning_rate=0.08, max_depth=5, colsample_bytree=0.2,
                                max_bin=64), TREE, None, 1.0, R123),
    "svm_xha3": (lambda: M.svm(), dict(BEST), None, 1.0, R123),
    "logreg_xha3": (lambda: M.logreg(C=0.05), dict(BEST), None, 1.0, R123),
    "lgbm_xha4": (_LGBM, TREE, None, 1.0, R1234),
    "xgb_xha4": (lambda: M.xgbc(n_estimators=400, learning_rate=0.08, max_depth=5, colsample_bytree=0.2,
                                max_bin=64), TREE, None, 1.0, R1234),
    "logreg_xha4": (lambda: M.logreg(C=0.05), dict(BEST), None, 1.0, R1234),
    # other model families for ensemble diversity (src/extra_members.py)
    "et_xha3": (lambda: ExtraTreesClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1,
                                             n_jobs=10, random_state=0), TREE, None, 1.0, R123),
    "ldaknn_xha3": (lambda: LdaKnn(n_components=40, k=10), TREE, None, 1.0, R123),
    "xgb_xha2": (lambda: M.xgbc(n_estimators=400, learning_rate=0.08, max_depth=5, colsample_bytree=0.2,
                                max_bin=64), TREE, None, 1.0, R12),
}
# name: (model kind, param overrides, augmentations, weight of one augmented copy)
WIN = {
    "win3_lgbm_xha": ("lgbm", {}, None, 1.0),
    "win3_xgb_xha": ("xgb", {}, None, 1.0),
    "win3_lgbm_xha2": ("lgbm", {}, None, 1.0, R12),
    "win3_xgb_xha2": ("xgb", {}, None, 1.0, R12),
    "win3_xgb_xhau": ("xgb", {}, None, 1.0, R1U),
    "win3_lgbm_xha3": ("lgbm", {}, None, 1.0, R123),
    "win3_xgb_xha3": ("xgb", {}, None, 1.0, R123),
    "win3_xgb_xha4": ("xgb", {}, None, 1.0, R1234),
    "win3_xgb_xha3b": ("xgb", {"random_state": 1, "colsample_bytree": 0.3}, None, 1.0, R123),
}


def load_aug_clip(train, test, augs=None, prefixes=("aug",)):
    if len(prefixes) > 1:
        parts = [load_aug_clip(train, test, augs, (p,)) for p in prefixes]
        return np.concatenate([a for a, _ in parts]), np.vstack([x for _, x in parts])
    pre = prefixes[0]
    meta = pd.read_csv(FEAT / f"{pre}_meta.csv")
    Xtr, _ = load_stats(train, test)
    S = pd.read_pickle(FEAT / f"{pre}_stats.pkl").reindex(columns=Xtr.columns)
    E = pd.read_pickle(FEAT / f"{pre}_extra.pkl").reindex(columns=pd.read_pickle(FEAT / "test_extra.pkl").columns)
    H = pd.read_pickle(FEAT / f"{pre}_harm.pkl").reindex(columns=pd.read_pickle(FEAT / "test_harm.pkl").columns)
    XA = np.nan_to_num(np.hstack([S.loc[meta["id"]].values, E.loc[meta["id"]].values,
                                  H.loc[meta["id"]].values]).astype(np.float32))
    keep = np.ones(len(meta), bool) if augs is None else meta["aug"].isin(augs).values
    return meta["src"].values[keep], XA[keep]


def load_aug_win(augs=None, prefixes=("aug",)):
    if len(prefixes) > 1:
        parts = [load_aug_win(augs, (p,)) for p in prefixes]
        return tuple(np.concatenate([q[i] for q in parts]) for i in range(3))
    pre = prefixes[0]
    meta = pd.read_csv(FEAT / f"{pre}_meta.csv")
    W = pd.read_pickle(FEAT / f"{pre}_win3xh.pkl")
    src_of = dict(zip(meta["id"], meta["src"]))
    aug_of = dict(zip(meta["id"], meta["aug"]))
    cols = [c for c in W.columns if c not in ("id", "failed")]
    XW = np.nan_to_num(W[cols].values.astype(np.float32))
    src = W["id"].map(src_of).values
    keep = np.ones(len(W), bool) if augs is None else W["id"].map(aug_of).isin(augs).values
    return src[keep], W["n_win"].values[keep], XW[keep]


def _save_oof(name, r):
    """Keep the CV predictions even if the final fit dies (e.g. out of memory)."""
    if r is not None:
        np.savez(FEAT / f"oof_{name}.npz", oof=r["oof"], mask=r["oof_mask"])
        print(f"{name:14s} CV wMAP {r['mean']:.4f} ± {r['std']:.4f} unw {r['unweighted']:.4f}", flush=True)


def _save(name, r, test_p, t):
    if r is None:
        np.savez(FEAT / f"v3_{name}.npz", test=test_p)
        print(f"{name:14s} fitted (no CV)  {time.time()-t:.0f}s", flush=True)
    else:
        np.savez(FEAT / f"v3_{name}.npz", oof=r["oof"], mask=r["oof_mask"], test=test_p)
        print(f"{name:14s} wMAP {r['mean']:.4f} ± {r['std']:.4f} unw {r['unweighted']:.4f}  {time.time()-t:.0f}s",
              flush=True)


def run_clip(name, do_cv=True):
    make, cfg, augs, w_aug, *pre = CLIP[name]
    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    P = unchecked_oof(X, y, chk, C)
    F, Ft = feature_sets(X, Xt)["statsxh"]
    asrc, FA = load_aug_clip(train, test, augs, *pre)

    def train_set(tr):
        rows, labs, w = make_train_set(tr, y, chk, P, cfg)
        a = np.flatnonzero(np.isin(asrc, tr))
        wsrc = np.zeros(len(y))
        wsrc[rows] = w  # a copy inherits its source clip's training weight
        return (np.vstack([F[rows], FA[a]]), np.concatenate([labs, y[asrc[a]]]),
                np.concatenate([w, wsrc[asrc[a]] * w_aug]))

    def fp(tr, va):
        Xf, yf, wf = train_set(tr)
        return M.full_proba(M.fit(make(), Xf, yf, wf), F[va], C)

    t = time.time()
    jobs = 3 if name.startswith(("svm", "logreg")) else 1
    r = run_cv(fp, train, classes, seeds=SEEDS, verbose=False, n_jobs=jobs) if do_cv else None
    _save_oof(name, r)
    Xf, yf, wf = train_set(np.arange(len(y)))
    _save(name, r, M.full_proba(M.fit(make(), Xf, yf, wf), Ft, C), t)
    return r


def run_win(name, do_cv=True, wpow=1.0, w_chk=3.0):
    kind, over, augs, w_aug, *pre = WIN[name]
    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    P = unchecked_oof(X, y, chk, C)
    Xw, gtr, nwin, Xwt, gte = load_windows("3xh", train, test)
    asrc, anw, XA = load_aug_win(augs, *pre)
    cfg = dict(w_chk=w_chk)

    def train_set(tr):
        wi, wl, ww = window_set(tr, cfg, y, chk, P, gtr, nwin, wpow)
        a = np.flatnonzero(np.isin(asrc, tr))
        return (np.vstack([Xw[wi], XA[a]]), np.concatenate([wl, y[asrc[a]]]),
                np.concatenate([ww, np.where(chk[asrc[a]], w_chk, 1.0) * w_aug / anw[a] ** wpow]))

    def fp(tr, va):
        Xf, yf, wf = train_set(tr)
        m = M.fit(make_model(kind, **over), Xf, yf, wf)
        vmask = np.isin(gtr, va)
        return clip_mean(M.full_proba(m, Xw[vmask], C), gtr[vmask], len(y))[va]

    t = time.time()
    r = run_cv(fp, train, classes, seeds=SEEDS, verbose=False, n_jobs=3 if kind == "lgbm" else 1) if do_cv else None
    _save_oof(name, r)
    Xf, yf, wf = train_set(np.arange(len(y)))
    m = M.fit(make_model(kind, **over), Xf, yf, wf)
    _save(name, r, clip_mean(M.full_proba(m, Xwt, C), gte, len(test)), t)
    return r


if __name__ == "__main__":
    mode, names = sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("--")]
    for n in names:
        (run_clip if mode == "clip" else run_win)(n, do_cv="--no-cv" not in sys.argv)
