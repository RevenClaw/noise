"""Model factories. Every model exposes fit(X, y, sample_weight) / predict_proba(X)
with classes encoded 0..C-1."""
from __future__ import annotations

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.svm import SVC
import os
import shutil

import subprocess


def _has_cuda() -> bool:
    """True only if nvidia-smi actually lists a GPU (the binary can exist with no usable device)."""
    if not shutil.which("nvidia-smi"):
        return False
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and "GPU" in out.stdout
    except Exception:
        return False


# use the GPU for XGBoost when one is usable (laptop RTX 4060 / Kaggle GPU), else CPU
XGB_DEVICE = "cuda" if _has_cuda() else "cpu"


def lgbm(seed=0, **kw):
    p = dict(objective="multiclass", n_estimators=500, learning_rate=0.05, num_leaves=31,
             min_child_samples=10, subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
             reg_lambda=1.0, n_jobs=min(14, os.cpu_count() or 4), verbose=-1, random_state=seed)
    p.update(kw)
    return lgb.LGBMClassifier(**p)


def xgbc(seed=0, **kw):
    p = dict(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
             colsample_bytree=0.3, min_child_weight=1, reg_lambda=1.0, tree_method="hist",
             device=XGB_DEVICE, n_jobs=-1, random_state=seed, eval_metric="mlogloss")
    p.update(kw)
    return xgb.XGBClassifier(**p)


def catb(seed=0, **kw):
    """CatBoost (symmetric/oblivious trees, ordered boosting): a third boosting family for diversity."""
    from catboost import CatBoostClassifier
    p = dict(loss_function="MultiClass", iterations=1500, learning_rate=0.08, depth=6, border_count=64,
             l2_leaf_reg=3.0, random_seed=seed, verbose=0, allow_writing_files=False,
             task_type="GPU" if XGB_DEVICE == "cuda" else "CPU", thread_count=min(14, os.cpu_count() or 4))
    if p["task_type"] == "CPU":
        p["rsm"] = 0.2  # column subsampling (CPU only for multiclass)
    p.update(kw)
    return CatBoostClassifier(**p)


def logreg(C=0.05, seed=0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=seed))


def svm(C=10.0, gamma="scale", seed=0):
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, probability=True, random_state=seed))


def knn(k=15):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance", metric="cosine"))


def fit(model, X, y, w=None):
    """fit with sample weights routed correctly through sklearn pipelines."""
    if w is None:
        return model.fit(X, y)
    if hasattr(model, "steps"):
        last = model.steps[-1][0]
        try:
            return model.fit(X, y, **{f"{last}__sample_weight": w})
        except TypeError:  # e.g. kNN has no sample_weight
            return model.fit(X, y)
    return model.fit(X, y, sample_weight=w)


def full_proba(model, X, n_classes):
    """predict_proba padded to all classes (a fold may miss a class)."""
    p = model.predict_proba(X)
    cls = getattr(model, "classes_", None)
    if cls is None and hasattr(model, "steps"):
        cls = model.steps[-1][1].classes_
    out = np.zeros((len(X), n_classes))
    out[:, np.asarray(cls, dtype=int)] = p
    return out
