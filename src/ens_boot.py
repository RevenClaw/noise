"""Paired bootstrap of the difference between two ensembles on the checked OOF predictions.

    python -m src.ens_boot base,members candidate,members

Prints the mean difference and the share of bootstrap resamples (over clips) in which the candidate wins,
for prior-weighted MAP@3 (no EM) and unweighted MAP@3 after EM with beta 0.5.
"""
from __future__ import annotations

import sys

import numpy as np

from src.cv import prior_weights, top3
from src.ens_eval import geo, load_oof
from src.prior_em import adjust, em_prior
from src.v2_noise import setup


def hits(names, train, classes, y):
    O = [load_oof(n) for n in names]
    m = O[0][1]
    yl = np.asarray(train["label"])[m]
    p = geo([o[m] for o, _ in O])
    n = np.bincount(y, minlength=len(classes))
    pin = n / n.sum()
    q = adjust(p, pin, em_prior(p, pin), 0.5)
    h = lambda r: ((top3(r, classes) == yl[:, None]) * np.array([1, 1 / 2, 1 / 3])).sum(1)  # noqa: E731
    return h(p), h(q), prior_weights(train)[m]


if __name__ == "__main__":
    train, test, classes, X, Xt, y, chk = setup()
    a, b = (s.split(",") for s in sys.argv[1:3])
    ha, qa, pw = hits(a, train, classes, y)
    hb, qb, _ = hits(b, train, classes, y)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ha), (5000, len(ha)))
    dw = (np.average(hb[idx] - ha[idx], axis=1, weights=pw[idx]))
    de = (qb[idx] - qa[idx]).mean(1)
    print(f"wMAP diff {np.average(hb - ha, weights=pw):+.4f} (SE {dw.std():.4f}, P(cand better) {(dw > 0).mean():.2f}) | "
          f"unw+EM.5 diff {(qb - qa).mean():+.4f} (SE {de.std():.4f}, P {(de > 0).mean():.2f}) | "
          f"clips changed {(hb != ha).sum()} / {(qb != qa).sum()}")
