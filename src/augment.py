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
    python -m src.augment --prefix augu --unchecked-small 130   # unchecked clips of small classes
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
AUGS.update({
    # third round: finer pitch steps, combined stretch + shift, other EQ / room settings, a second crop
    "ps+0.5n": lambda y, rng: _noise(librosa.effects.pitch_shift(y, sr=SR, n_steps=0.5), rng, 30),
    "ps-0.5n": lambda y, rng: _noise(librosa.effects.pitch_shift(y, sr=SR, n_steps=-0.5), rng, 30),
    "ps+1.5": lambda y, rng: librosa.effects.pitch_shift(y, sr=SR, n_steps=1.5),
    "ps-1.5": lambda y, rng: librosa.effects.pitch_shift(y, sr=SR, n_steps=-1.5),
    "ts0.9ps+1": lambda y, rng: librosa.effects.pitch_shift(librosa.effects.time_stretch(y, rate=0.9), sr=SR, n_steps=1),
    "ts1.1ps-1": lambda y, rng: librosa.effects.pitch_shift(librosa.effects.time_stretch(y, rate=1.1), sr=SR, n_steps=-1),
    "lp2kn": lambda y, rng: _noise(_filt(y, "lowpass", 2000), rng, 30),
    "bprev": lambda y, rng: _reverb(_filt(_filt(y, "highpass", 150), "lowpass", 6000), rng, rt60=0.6, wet=0.25),
    "crop2": lambda y, rng: _crop(y, rng),
    "ts1.3": lambda y, rng: librosa.effects.time_stretch(y, rate=1.3),
})
AUGS.update({
    # fourth round
    "ps+2.5n": lambda y, rng: _noise(librosa.effects.pitch_shift(y, sr=SR, n_steps=2.5), rng, 30),
    "ps-2.5n": lambda y, rng: _noise(librosa.effects.pitch_shift(y, sr=SR, n_steps=-2.5), rng, 30),
    "ps+0.75": lambda y, rng: librosa.effects.pitch_shift(y, sr=SR, n_steps=0.75),
    "ps-0.75": lambda y, rng: librosa.effects.pitch_shift(y, sr=SR, n_steps=-0.75),
    "ts0.8n": lambda y, rng: _noise(librosa.effects.time_stretch(y, rate=0.8), rng, 25),
    "ts1.15": lambda y, rng: librosa.effects.time_stretch(y, rate=1.15),
    "lp3k": lambda y, rng: _filt(y, "lowpass", 3000),
    "hp500n": lambda y, rng: _noise(_filt(y, "highpass", 500), rng, 30),
    "rev2": lambda y, rng: _reverb(y, rng, rt60=0.2, wet=0.4),
    "ps+1rev": lambda y, rng: _reverb(librosa.effects.pitch_shift(y, sr=SR, n_steps=1), rng, rt60=0.4, wet=0.25),
    "crop3": lambda y, rng: _crop(y, rng),
    "ts0.9n": lambda y, rng: _noise(librosa.effects.time_stretch(y, rate=0.9), rng, 20),
})
ROUND1 = ["ps+2", "ps-2", "ts0.85n", "ts1.2n", "ps+1n", "ps-1n"]
ROUND2 = ["ps+3", "ps-3", "ts0.75", "ts1.4n", "lp4k", "hp300n", "rev", "crop"]
ROUND4 = ["ps+2.5n", "ps-2.5n", "ps+0.75", "ps-0.75", "ts0.8n", "ts1.15", "lp3k", "hp500n", "rev2", "ps+1rev",
          "crop3", "ts0.9n"]
ROUND3 = ["ps+0.5n", "ps-0.5n", "ps+1.5", "ps-1.5", "ts0.9ps+1", "ts1.1ps-1", "lp2kn", "bprev", "crop2", "ts1.3"]


def one(path, src, names, seed=0):
    y0, _, _ = load(path)
    out = []
    for k, name in enumerate(names):
        rng = np.random.default_rng(seed * 100003 + src * 17 + k + 31 * (name in ("crop2",)) + 57 * (name in ("crop3",)))
        y = AUGS[name](y0, rng).astype(np.float32)
        dur = len(y) / SR
        base, _ = features_from_array(y, dur)
        # (feature names, float32 values) per block - far smaller than dicts when sent back to the parent
        clip = {b: (tuple(d), np.fromiter(d.values(), np.float32, len(d)))
                for b, d in (("base", base), ("extra", extra_from_array(y)), ("harm", harm_from_array(y)))}
        wins = []
        segs = segments(y, 3.0, 1.5, 10)
        for w, seg in enumerate(segs):
            f, _ = features_from_array(seg, dur)
            f.update(extra_from_array(seg))
            f["win_idx"] = w
            f["n_win"] = len(segs)
            f.update({f"h_{c}": v for c, v in harm_from_array(seg).items()})
            wins.append(f)
        # compact float32 table per augmented clip: python dicts of ~1,500 floats per window
        # would need ~10x more memory in the parent process
        out.append((src, name, clip, pd.DataFrame(wins).astype(np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--augs", nargs="+", default=ROUND1, help="transform names, or round1..round4")
    ap.add_argument("--prefix", default="aug", help="output file prefix (aug = round 1, aug2 = round 2)")
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    ap.add_argument("--unchecked-small", type=int, default=0,
                    help="instead of checked clips, augment the unchecked clips of classes with < N clips in total")
    a = ap.parse_args()
    rounds = {"round1": ROUND1, "round2": ROUND2, "round3": ROUND3, "round4": ROUND4}
    a.augs = [t for n in a.augs for t in rounds.get(n, [n])]
    train, _, _ = load_meta()
    src = np.flatnonzero(train["checked"].values == 1)
    if a.unchecked_small:
        size = train["label"].map(train["label"].value_counts()).values
        src = np.flatnonzero((train["checked"].values == 0) & (size < a.unchecked_small))
        print("unchecked clips to augment:", len(src), flush=True)
    res = Parallel(n_jobs=a.jobs, verbose=2)(
        delayed(one)(audio_dir("train") / f"{train['id'].iat[i]}.wav", int(i), a.augs) for i in src)
    res = [r for rr in res for r in rr]
    ids = [f"{train['id'].iat[s]}__{n}" for s, n, _, _ in res]
    meta = pd.DataFrame({"id": ids, "src": [s for s, *_ in res], "aug": [n for _, n, _, _ in res]})
    meta.to_csv(FEAT / f"{a.prefix}_meta.csv", index=False)
    for block in ("base", "extra", "harm"):
        keys = res[0][2][block][0]
        rows = [v if k == keys else pd.Series(v, index=k).reindex(keys).values
                for k, v in (c[block] for _, _, c, _ in res)]
        df = pd.DataFrame(np.vstack(rows), index=pd.Index(ids, name="id"), columns=list(keys))
        df.to_pickle(FEAT / f"{a.prefix}_{'stats' if block == 'base' else block}.pkl")
    W = pd.concat([ws.assign(id=i) for i, (_, _, _, ws) in zip(ids, res)], ignore_index=True)
    ref = pd.read_pickle(FEAT / "train_win3xh.pkl").columns
    W = W.reindex(columns=ref)
    W.to_pickle(FEAT / f"{a.prefix}_win3xh.pkl")
    print("augmented clips", len(meta), "windows", len(W), flush=True)


if __name__ == "__main__":
    main()
