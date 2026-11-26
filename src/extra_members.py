"""Extra model families for ensemble diversity (tested for the final V3).

* ``LdaKnn``: LDA (shrinkage) learns a discriminative projection from *all*
  training rows (noisy labels are fine for estimating class means/covariance),
  then a distance-weighted kNN votes using only the *trusted* rows (checked clips
  and their augmented copies, recognised by their training weight). A
  nearest-neighbour model makes very different errors from boosted trees.
* ExtraTrees comes from scikit-learn directly (see ``src/aug_train.py``).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


class LdaKnn(ClassifierMixin, BaseEstimator):
    def __init__(self, n_components=40, k=10, trusted_weight=1.5, clip=6.0):
        self.n_components = n_components
        self.k = k
        self.trusted_weight = trusted_weight
        self.clip = clip

    def _z(self, X):
        return np.clip(self.scaler_.transform(X), -self.clip, self.clip)

    def fit(self, X, y, sample_weight=None):
        self.scaler_ = StandardScaler().fit(X)
        Z = self._z(X)
        self.lda_ = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto",
                                               n_components=self.n_components).fit(Z, y)
        trusted = np.ones(len(y), bool) if sample_weight is None else sample_weight >= self.trusted_weight
        self.knn_ = KNeighborsClassifier(n_neighbors=self.k, weights="distance").fit(
            self.lda_.transform(Z[trusted]), y[trusted])
        self.classes_ = self.knn_.classes_
        return self

    def predict_proba(self, X):
        p = self.knn_.predict_proba(self.lda_.transform(self._z(X)))
        return (p + 1e-3) / (p + 1e-3).sum(1, keepdims=True)  # keep log-probabilities finite for the geo mean
