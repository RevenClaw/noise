"""Window-level features: cut each clip into fixed-length overlapping windows.

Clips shorter than ``WIN`` seconds give a single window (the whole clip). Every
window gets the same feature vector as a clip (``features_from_array``), with
``duration`` set to the *clip's* duration so the model still knows it.

    python -m src.windows --win 3.0 --hop 1.5
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data import FEAT, N_JOBS, audio_dir, load_meta
from src.features import SR, features_from_array, load
from src.features_extra import extra_from_array

warnings.filterwarnings("ignore")


def segments(y, win: float, hop: float, max_windows: int = 10):
    """Cut a signal into the fixed-length windows used everywhere (same rule for every feature block)."""
    W, H = int(win * SR), int(hop * SR)
    if len(y) <= W * 1.25:
        return [y]
    starts = list(range(0, len(y) - W + 1, H))
    if len(starts) > max_windows:  # cap very long clips, spread evenly
        starts = list(np.linspace(0, len(y) - W, max_windows).astype(int))
    return [y[s : s + W] for s in starts]


def clip_windows(path, win: float, hop: float, max_windows: int = 10):
    y, _, dur = load(path)
    segs = segments(y, win, hop, max_windows)
    rows = []
    for k, seg in enumerate(segs):
        f, _ = features_from_array(seg, dur)
        f.update(extra_from_array(seg))
        f["win_idx"] = k
        f["n_win"] = len(segs)
        rows.append(f)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=float, default=3.0)
    ap.add_argument("--hop", type=float, default=1.5)
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    a = ap.parse_args()
    train, test, _ = load_meta()
    for split, df in [("train", train), ("test", test)]:
        res = Parallel(n_jobs=a.jobs, verbose=2)(
            delayed(clip_windows)(audio_dir(split) / f"{i}.wav", a.win, a.hop) for i in df["id"]
        )
        recs = []
        for i, rows in zip(df["id"], res):
            for r in rows:
                r["id"] = i
                recs.append(r)
        W = pd.DataFrame(recs)
        W.to_pickle(FEAT / f"{split}_win{a.win:g}x.pkl")
        print(split, W.shape, "windows per clip", round(len(W) / len(df), 2))


if __name__ == "__main__":
    main()
