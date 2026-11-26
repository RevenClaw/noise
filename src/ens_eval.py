"""Score geometric-mean ensembles of cached members on the checked out-of-fold predictions.

    python -m src.ens_eval lgbm_xha3,xgb_xha3,svm_xha,logreg_xha3,win3_xgb_xha3 [another,comma,list ...]

Columns: prior-weighted MAP@3 (test prior = training class sizes), unweighted MAP@3
(balanced checked set), and unweighted after EM prior adaptation with beta 1 and 0.5
(a simulated train -> balanced prior shift).
"""
from __future__ import annotations

import sys

import numpy as np

from src.cv import map3_proba, prior_weights
from src.data import FEAT
from src.prior_em import adjust, em_prior
from src.v2_noise import setup


def load_oof(name):
    f = FEAT / f"v3_{name}.npz"
    z = np.load(f if f.exists() and "oof" in np.load(f) else FEAT / f"oof_{name}.npz")
    return z["oof"], z["mask"]


def geo(arrs, w=None):
    w = np.ones(len(arrs)) if w is None else np.asarray(w, float)
    p = np.exp(np.tensordot(w / w.sum(), np.log(np.stack(arrs) + 1e-6), 1))
    return p / p.sum(1, keepdims=True)


def score(names, train, classes, y):
    C = len(classes)
    n = np.bincount(y, minlength=C)
    pin = n / n.sum()
    pw = prior_weights(train)
    oofs = [load_oof(k) for k in names]
    m = oofs[0][1]
    yl = np.asarray(train["label"])[m]
    p = geo([o[m] for o, _ in oofs])
    q1 = adjust(p, pin, em_prior(p, pin), 1.0)
    q5 = adjust(p, pin, em_prior(p, pin), 0.5)
    return (map3_proba(yl, p, classes, pw[m]), map3_proba(yl, p, classes),
            map3_proba(yl, q1, classes), map3_proba(yl, q5, classes))


if __name__ == "__main__":
    train, test, classes, X, Xt, y, chk = setup()
    for arg in sys.argv[1:]:
        s = score(arg.split(","), train, classes, y)
        print(f"{arg:75s} w {s[0]:.4f} unw {s[1]:.4f} unw+EM {s[2]:.4f} unw+EM.5 {s[3]:.4f}", flush=True)
