"""Load metadata and cached features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEAT = ROOT / "features"


def load_meta() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    train = pd.read_csv(DATA / "train.csv", dtype={"id": str, "label": str})
    test = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    train["checked"] = train["checked"].astype(int)
    classes = np.array(sorted(train["label"].unique()))
    return train, test, classes


def load_stats(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xtr = pd.read_pickle(FEAT / "train_stats.pkl").loc[train["id"]]
    Xte = pd.read_pickle(FEAT / "test_stats.pkl").loc[test["id"]]
    drop = [c for c in ["orig_sr", "failed"] if c in Xtr.columns]
    return Xtr.drop(columns=drop), Xte.drop(columns=drop, errors="ignore")


def load_frames(split: str, ids) -> list[np.ndarray]:
    z = np.load(FEAT / f"{split}_frames.npz")
    return [z[i] for i in ids]


def baseline_cols(cols) -> list[str]:
    """V1 features: MFCC mean and std only."""
    return [c for c in cols if c.startswith("mfcc") and (c.endswith("_mean") or c.endswith("_std"))]
