"""EM estimation of the test-set class prior and posterior adjustment
(Saerens, Latinne & Decaestecker, 2002).

Classifiers trained on the (noisy) training labels implicitly use the training
class prior. If the test prior differs, EM finds the prior pi that is
self-consistent with the adjusted posteriors on the unlabelled test set:
    q_i(c) ∝ p_i(c) * pi_c / pi_train_c,   pi_c = mean_i q_i(c)

Validated offline: from training prior -> (balanced) checked prior, EM lifts the
V3 ensemble's MAP@3 from 0.800 to 0.825 (oracle prior: 0.864).
"""
from __future__ import annotations

import numpy as np


def em_prior(p: np.ndarray, train_prior: np.ndarray, iters: int = 100, tol: float = 1e-8) -> np.ndarray:
    pi = train_prior.copy()
    for _ in range(iters):
        q = p * (pi / train_prior)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - pi).max() < tol:
            break
        pi = new
    return new


def adjust(p: np.ndarray, train_prior: np.ndarray, pi: np.ndarray, beta: float = 1.0) -> np.ndarray:
    q = p * (pi / train_prior) ** beta
    return q / q.sum(1, keepdims=True)
