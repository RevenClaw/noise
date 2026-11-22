"""Noisy-label handling built from classical models.

Pieces (all used *inside* an outer CV fold, so the held-out checked clips never
influence cleaning):
  * oof_proba        : K-fold out-of-fold probabilities for every training row
  * confident_flags  : confident-learning style detection of suspicious unchecked labels
  * clean            : drop / relabel / down-weight suspicious rows
  * soft_expand      : turn soft labels into weighted duplicated rows (for models
                       that only accept hard labels)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.model_selection import StratifiedKFold


def oof_proba(make_fit_predict: Callable, X, y, w, n_classes, n_splits=5, seed=0) -> np.ndarray:
    """``make_fit_predict(Xtr, ytr, wtr, Xva) -> proba (n_va, C)``."""
    P = np.zeros((len(y), n_classes))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        P[va] = make_fit_predict(X[tr], y[tr], None if w is None else w[tr], X[va])
    return P


def class_thresholds(P, y, n_classes, checked=None) -> np.ndarray:
    """t_c = mean predicted prob of class c over rows labelled c.

    If ``checked`` is given and a class has checked rows, only those are used
    (cleaner estimate of what a correct label looks like).
    """
    t = np.zeros(n_classes)
    for c in range(n_classes):
        m = y == c
        if checked is not None and np.any(m & checked):
            m = m & checked
        t[c] = P[m, c].mean() if m.any() else 0.5
    return t


def confident_flags(P, y, checked, n_classes, use_checked_thresholds=True, thr_scale=1.0):
    """Return (flag, suggested) for each row.

    A row is flagged when it is unchecked, its given label's probability is
    below that class's threshold, and some other class j has P[i, j] >= t_j
    (the most confident such j is the suggested relabel).
    """
    t = class_thresholds(P, y, n_classes, checked if use_checked_thresholds else None) * thr_scale
    above = P >= t[None, :]
    above[np.arange(len(y)), y] = False
    cand = np.where(above, P, -1.0)
    suggested = cand.argmax(1)
    has_alt = cand.max(1) > 0
    low_given = P[np.arange(len(y)), y] < t[y]
    flag = (~checked) & low_given & has_alt
    return flag, suggested


def estimate_noise_rates(flag, y, checked, n_classes) -> np.ndarray:
    """Fraction of unchecked rows per class that are flagged."""
    r = np.zeros(n_classes)
    for c in range(n_classes):
        m = (y == c) & ~checked
        r[c] = flag[m].mean() if m.any() else 0.0
    return r


def clean(y, w, flag, suggested, P, mode="drop", relabel_conf=0.5, flag_weight=0.2):
    """Return (X-row index, y_new, w_new) after cleaning.

    mode:
      drop     : remove flagged rows
      relabel  : relabel flagged rows with confident suggestion, drop the rest
      weight   : keep flagged rows but multiply weight by ``flag_weight``
    """
    idx = np.arange(len(y))
    y_new = y.copy()
    w_new = np.ones(len(y)) if w is None else w.astype(float).copy()
    if mode == "drop":
        keep = ~flag
    elif mode == "relabel":
        conf = P[idx, suggested] >= relabel_conf
        y_new[flag & conf] = suggested[flag & conf]
        keep = ~flag | conf
    elif mode == "weight":
        w_new[flag] *= flag_weight
        keep = np.ones(len(y), bool)
    else:
        raise ValueError(mode)
    return idx[keep], y_new[keep], w_new[keep]


def soft_targets(P, y, checked, alpha):
    """alpha * onehot(given) + (1 - alpha) * P for unchecked rows; checked rows stay one-hot.

    ``alpha`` may be a scalar or a per-class array (trust in each class's labels).
    """
    n, C = P.shape
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    a = np.asarray(alpha, float)
    a = a[y] if a.ndim else np.full(n, float(a))
    T = a[:, None] * Y + (1 - a[:, None]) * P
    T[checked] = Y[checked]
    return T


def soft_expand(T, w=None, top_k=3, min_mass=0.05):
    """Expand soft targets into (row_index, label, weight) triples."""
    n, C = T.shape
    base = np.ones(n) if w is None else w
    order = np.argsort(-T, 1)[:, :top_k]
    rows, labs, wts = [], [], []
    for k in range(top_k):
        c = order[:, k]
        m = T[np.arange(n), c]
        keep = m >= min_mass
        rows.append(np.flatnonzero(keep))
        labs.append(c[keep])
        wts.append((m * base)[keep])
    return np.concatenate(rows), np.concatenate(labs), np.concatenate(wts)


def prior_correct(proba, train_counts, target_counts, beta=1.0):
    """Re-weight posteriors from the training-set class prior to a target prior.

    p'(c|x) ∝ p(c|x) * (pi_target_c / pi_train_c) ** beta
    """
    pt = np.asarray(target_counts, float) + 1e-9
    pr = np.asarray(train_counts, float) + 1e-9
    r = ((pt / pt.sum()) / (pr / pr.sum())) ** beta
    q = proba * r[None, :]
    return q / q.sum(1, keepdims=True)
