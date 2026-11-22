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


def map3(y_true, pred3) -> float:
    y_true = np.asarray(y_true)
    pred3 = np.asarray(pred3)
    hits = pred3 == y_true[:, None]
    return float((hits * np.array([1.0, 1 / 2, 1 / 3])).sum(1).mean())


def map3_proba(y_true, proba: np.ndarray, classes: np.ndarray) -> float:
    return map3(y_true, top3(proba, classes))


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
) -> dict:
    """``fit_predict(tr_idx, va_idx) -> (len(va_idx), C) proba`` (columns ordered as ``classes``).

    Returns per-seed scores and out-of-fold probabilities for the checked clips
    (averaged over seeds).
    """
    y = train["label"].values
    oof = np.zeros((len(train), len(classes)))
    counts = np.zeros(len(train))
    scores = []
    for seed in seeds:
        fold_scores = []
        for k, (tr, va) in enumerate(checked_folds(train, n_splits, seed)):
            p = fit_predict(tr, va)
            oof[va] += p
            counts[va] += 1
            s = map3_proba(y[va], p, classes)
            fold_scores.append(s)
            if verbose:
                print(f"  seed {seed} fold {k}: MAP@3 = {s:.4f}")
        scores.append(np.mean(fold_scores))
    m = counts > 0
    oof[m] /= counts[m, None]
    out = {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "seed_scores": scores,
        "oof": oof,
        "oof_mask": m,
        "oof_map3": map3_proba(y[m], oof[m], classes),
    }
    if verbose:
        print(f"CV MAP@3 = {out['mean']:.4f} ± {out['std']:.4f} | pooled OOF = {out['oof_map3']:.4f}")
    return out


def write_submission(ids, proba: np.ndarray, classes: np.ndarray, path: str) -> pd.DataFrame:
    p3 = top3(proba, classes)
    sub = pd.DataFrame({"id": list(ids), "label": [" ".join(r) for r in p3]})
    sub.to_csv(path, index=False)
    return sub
