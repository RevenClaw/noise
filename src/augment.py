"""Augmented copies of the *checked* (clean) training clips.

The rarest classes (C03, C39, ...) have almost no data beyond their ~40 checked
clips, so each checked clip gets label-preserving transforms: pitch shift, time
stretch and added white noise. Features are computed with exactly the same
functions as for the originals:
  * clip level   : base stats + temporal extras + harmonic block
  * 3 s windows  : the same three blocks per window (``src.windows.segments``)

Augmented rows are only ever used for training. In CV a copy is used only when its
source clip is in the training fold, so no augmented version of a held-out clip
leaks into training.

    python -m src.augment                                   # round 1 -> features/aug_*
    python -m src.augment --prefix aug2 --augs <ROUND2>     # round 2 -> features/aug2_*
"""
from __future__ import annotations

import argparse
import warnings

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data import FEAT, N_JOBS, audio_dir, load_meta
from src.features import SR, features_from_array, load
from src.features_extra import extra_from_array
from src.features_harm import harm_from_array
from src.windows import segments

warnings.filterwarnings("ignore")


def _noise(y, rng, snr_db):
    p = np.mean(y ** 2) + 1e-12
    return y + rng.standard_normal(len(y)).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))


def _filt(y, kind, hz):
    from scipy.signal import butter, sosfilt
    sos = butter(4, hz, btype=kind, fs=SR, output="sos")
    return sosfilt(sos, y).astype(np.float32)


def _reverb(y, rng, rt60=0.35, wet=0.3):
    n = int(rt60 * SR)
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    r = np.convolve(y, ir)[: len(y) + n // 2]
    r = r / (np.abs(r).max() + 1e-9) * (np.abs(y).max() + 1e-9)
    return np.pad(y, (0, len(r) - len(y))) * (1 - wet) + wet * r


def _crop(y, rng):
    """Random 1-4 s excerpt of a longer clip (test clips are short); short clips get a mild pitch shift."""
    if len(y) < 2.5 * SR:
        return _noise(librosa.effects.pitch_shift(y, sr=SR, n_steps=0.5), rng, 30)
    L = int(rng.uniform(1.0, min(4.0, len(y) / SR - 0.5)) * SR)
    s = rng.integers(0, len(y) - L)
    return y[s : s + L]


AUGS = {
    "ps+2": lambda y, rng: librosa.effects.pitch_shift(y, sr=SR, n_steps=2),
    "ps-2": lambda y, rng: librosa.effects.pitch_shift(y, sr=SR, n_steps=-2),
    "ts0.85n": lambda y, rng: _noise(librosa.effects.time_stretch(y, rate=0.85), rng, 25),
    "ts1.2n": lambda y, rng: _noise(librosa.effects.time_stretch(y, rate=1.2), rng, 25),
    "ps+1n": lambda y, rng: _noise(librosa.effects.pitch_shift(y, sr=SR, n_steps=1), rng, 30),
    "ps-1n": lambda y, rng: _noise(librosa.effects.pitch_shift(y, sr=SR, n_steps=-1), rng, 30),
    # second round
    "ps+3": lambda y, rng: librosa.effects.pitch_shift(y, sr=SR, n_steps=3),
    "ps-3": lambda y, rng: librosa.effects.pitch_shift(y, sr=SR, n_steps=-3),
    "ts0.75": lambda y, rng: librosa.effects.time_stretch(y, rate=0.75),
    "ts1.4n": lambda y, rng: _noise(librosa.effects.time_stretch(y, rate=1.4), rng, 20),
    "lp4k": lambda y, rng: _filt(y, "lowpass", 4000),
    "hp300n": lambda y, rng: _noise(_filt(y, "highpass", 300), rng, 25),
    "rev": lambda y, rng: _reverb(y, rng),
    "crop": lambda y, rng: _crop(y, rng),
}
ROUND1 = ["ps+2", "ps-2", "ts0.85n", "ts1.2n", "ps+1n", "ps-1n"]
ROUND2 = ["ps+3", "ps-3", "ts0.75", "ts1.4n", "lp4k", "hp300n", "rev", "crop"]


def one(path, src, names, seed=0):
    y0, _, _ = load(path)
    out = []
    for k, name in enumerate(names):
        rng = np.random.default_rng(seed * 100003 + src * 17 + k)
        y = AUGS[name](y0, rng).astype(np.float32)
        dur = len(y) / SR
        base, _ = features_from_array(y, dur)
        clip = dict(base=base, extra=extra_from_array(y), harm=harm_from_array(y))
        wins = []
        segs = segments(y, 3.0, 1.5, 10)
        for w, seg in enumerate(segs):
            f, _ = features_from_array(seg, dur)
            f.update(extra_from_array(seg))
            f["win_idx"] = w
            f["n_win"] = len(segs)
            f.update({f"h_{c}": v for c, v in harm_from_array(seg).items()})
            wins.append(f)
        out.append((src, name, clip, wins))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--augs", nargs="+", default=ROUND1)
    ap.add_argument("--prefix", default="aug", help="output file prefix (aug = round 1, aug2 = round 2)")
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    a = ap.parse_args()
    train, _, _ = load_meta()
    src = np.flatnonzero(train["checked"].values == 1)
    res = Parallel(n_jobs=a.jobs, verbose=2)(
        delayed(one)(audio_dir("train") / f"{train['id'].iat[i]}.wav", int(i), a.augs) for i in src)
    res = [r for rr in res for r in rr]
    ids = [f"{train['id'].iat[s]}__{n}" for s, n, _, _ in res]
    meta = pd.DataFrame({"id": ids, "src": [s for s, *_ in res], "aug": [n for _, n, _, _ in res]})
    meta.to_csv(FEAT / f"{a.prefix}_meta.csv", index=False)
    for block in ("base", "extra", "harm"):
        df = pd.DataFrame([c[block] for _, _, c, _ in res], index=pd.Index(ids, name="id"))
        df.to_pickle(FEAT / f"{a.prefix}_{'stats' if block == 'base' else block}.pkl")
    W = pd.DataFrame([dict(w, id=i) for i, (_, _, _, ws) in zip(ids, res) for w in ws])
    ref = pd.read_pickle(FEAT / "train_win3xh.pkl").columns
    W = W.reindex(columns=ref)
    W.to_pickle(FEAT / f"{a.prefix}_win3xh.pkl")
    print("augmented clips", len(meta), "windows", len(W), flush=True)


if __name__ == "__main__":
    main()
