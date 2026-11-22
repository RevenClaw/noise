"""Bag-of-audio-words features (unsupervised, fitted on train + test frames).

Each frame (MFCC + delta, 60-d) is assigned to its nearest of K k-means
codewords; a clip becomes a normalised histogram of codewords. This captures
the *distribution* of sound textures in a clip, which mean/std statistics blur.

    python -m src.vocab --k 256 512
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src.data import FEAT, load_frames, load_meta


def fit_codebook(frames: list[np.ndarray], k: int, n_sample: int = 300_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    allf = np.concatenate(frames).astype(np.float32)
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    idx = rng.choice(len(allf), size=min(n_sample, len(allf)), replace=False)
    km = MiniBatchKMeans(k, batch_size=8192, n_init=3, max_iter=200, random_state=seed)
    km.fit((allf[idx] - mu) / sd)
    return km, mu, sd


def histograms(frames, km, mu, sd) -> np.ndarray:
    k = km.n_clusters
    H = np.zeros((len(frames), k), np.float32)
    for i, f in enumerate(frames):
        a = km.predict((f.astype(np.float32) - mu) / sd)
        H[i] = np.bincount(a, minlength=k)
    H /= H.sum(1, keepdims=True) + 1e-9
    return np.sqrt(H)  # Hellinger mapping: makes Euclidean/RBF kernels behave like Bhattacharyya


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[256])
    args = ap.parse_args()
    train, test, _ = load_meta()
    ftr = load_frames("train", train["id"])
    fte = load_frames("test", test["id"])
    for k in args.k:
        km, mu, sd = fit_codebook(ftr + fte, k)
        np.save(FEAT / f"boaw{k}_train.npy", histograms(ftr, km, mu, sd))
        np.save(FEAT / f"boaw{k}_test.npy", histograms(fte, km, mu, sd))
        print("saved boaw", k)


if __name__ == "__main__":
    main()
