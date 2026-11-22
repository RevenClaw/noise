"""Checked-only cross-validation and MAP@3.

Test labels are all checked (clean), so validation must use only checked
training clips. Each fold:
    train = every unchecked clip + checked clips of the other folds
    valid = held-out checked clips
"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def top3(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """(n, C) probabilities -> (n, 3) array of class labels, best first."""
    idx = np.argsort(-proba, axis=1)[:, :3]
    return np.asarray(classes)[idx]


def map3(y_true, pred3, w=None) -> float:
    """MAP@3, optionally sample-weighted."""
    y_true = np.asarray(y_true)
    pred3 = np.asarray(pred3)
    hits = ((pred3 == y_true[:, None]) * np.array([1.0, 1 / 2, 1 / 3])).sum(1)
    return float(np.average(hits, weights=w))


def map3_proba(y_true, proba: np.ndarray, classes: np.ndarray, w=None) -> float:
    return map3(y_true, top3(proba, classes), w)


def prior_weights(train: pd.DataFrame) -> np.ndarray:
    """Per-row weight n_c / checked_c so that the checked set mimics the test class prior.

    The checked clips are (nearly) class-balanced while the test set follows the
    overall class sizes (verified: weighted CV 0.734 vs public LB 0.737 for V1).
    """
    lab = np.asarray(train["label"])
    n = pd.Series(lab).value_counts()
    c = pd.Series(lab[train["checked"].values == 1]).value_counts()
    return (n / c).reindex(lab).values


def checked_folds(train: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, valid_idx) positional indices into ``train``."""
    checked = np.flatnonzero(train["checked"].values == 1)
    unchecked = np.flatnonzero(train["checked"].values == 0)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in skf.split(checked, train["label"].values[checked]):
        yield np.concatenate([unchecked, checked[tr]]), checked[va]


def run_cv(
    fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
    train: pd.DataFrame,
    classes: np.ndarray,
    n_splits: int = 5,
    seeds: tuple[int, ...] = (0,),
    verbose: bool = True,
    n_jobs: int = 1,
) -> dict:
    """Primary score: prior-weighted MAP@3 on held-out checked clips.

    ``fit_predict(tr_idx, va_idx) -> (len(va_idx), C) proba`` (columns ordered as ``classes``).

    Returns per-seed scores and out-of-fold probabilities for the checked clips
    (averaged over seeds).
    """
    y = np.asarray(train["label"])
    pw = prior_weights(train)
    oof = np.zeros((len(train), len(classes)))
    counts = np.zeros(len(train))
    scores, uscores = [], []
    for seed in seeds:
        fold_scores, ufold = [], []
        folds = list(checked_folds(train, n_splits, seed))
        if n_jobs != 1:
            from joblib import Parallel, delayed
            preds = Parallel(n_jobs=n_jobs)(delayed(fit_predict)(tr, va) for tr, va in folds)
        else:
            preds = [fit_predict(tr, va) for tr, va in folds]
        for k, ((tr, va), p) in enumerate(zip(folds, preds)):
            oof[va] += p
            counts[va] += 1
            s = map3_proba(y[va], p, classes, pw[va])
            fold_scores.append(s)
            ufold.append(map3_proba(y[va], p, classes))
            if verbose:
                print(f"  seed {seed} fold {k}: wMAP@3 = {s:.4f}  (unweighted {ufold[-1]:.4f})")
        scores.append(np.mean(fold_scores))
        uscores.append(np.mean(ufold))
    m = counts > 0
    oof[m] /= counts[m, None]
    out = {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "seed_scores": scores,
        "oof": oof,
        "oof_mask": m,
        "oof_map3": map3_proba(y[m], oof[m], classes, pw[m]),
        "unweighted": float(np.mean(uscores)),
    }
    if verbose:
        print(f"CV wMAP@3 = {out['mean']:.4f} ± {out['std']:.4f} | pooled OOF = {out['oof_map3']:.4f} | unweighted = {out['unweighted']:.4f}")
    return out


def write_submission(ids, proba: np.ndarray, classes: np.ndarray, path: str) -> pd.DataFrame:
    p3 = top3(proba, classes)
    sub = pd.DataFrame({"id": list(ids), "label": [" ".join(r) for r in p3]})
    sub.to_csv(path, index=False)
    return sub
