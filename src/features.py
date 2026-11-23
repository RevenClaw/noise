"""Hand-crafted audio features with librosa.

For each clip we compute
  * a fixed-length vector of clip-level statistics (``extract_clip``), and
  * a frame-level matrix of MFCC + deltas (float16), kept for bag-of-audio-words
    / GMM features later.

Run as a script to cache everything under ``features/``:
    python -m src.features --data data --out features --jobs 14
"""
from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from joblib import Parallel, delayed
from scipy.stats import kurtosis, skew

warnings.filterwarnings("ignore")

SR = 22050          # resample everything to a common rate
N_FFT = 1024
HOP = 512
N_MELS = 64
N_MFCC = 30
MIN_LEN = N_FFT     # pad clips shorter than one FFT window


def load(path: str | os.PathLike) -> tuple[np.ndarray, int, float]:
    """Return (mono float32 at SR, original sr, original duration in s)."""
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / sr
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return y, sr, dur


def _stats(x: np.ndarray, name: str, full: bool = True) -> dict[str, float]:
    """Summary statistics over time (axis=1) of a (d, T) feature matrix."""
    out: dict[str, float] = {}
    funcs = {"mean": np.mean(x, 1), "std": np.std(x, 1)}
    if full:
        p10, p50, p90 = np.percentile(x, [10, 50, 90], axis=1)
        funcs.update(min=x.min(1), max=x.max(1), p10=p10, p50=p50, p90=p90)
        if x.shape[1] > 2:
            funcs.update(skew=np.nan_to_num(skew(x, 1)), kurt=np.nan_to_num(kurtosis(x, 1)))
        else:
            funcs.update(skew=np.zeros(x.shape[0]), kurt=np.zeros(x.shape[0]))
    for fname, vals in funcs.items():
        for i, v in enumerate(np.atleast_1d(vals)):
            out[f"{name}{i}_{fname}"] = float(v)
    return out


def extract_clip(path: str | os.PathLike) -> tuple[dict[str, float], np.ndarray]:
    y, orig_sr, dur = load(path)
    feats, frames = features_from_array(y, dur)
    feats["orig_sr"] = orig_sr
    return feats, frames


def features_from_array(y: np.ndarray, dur: float) -> tuple[dict[str, float], np.ndarray]:
    """All clip-level features for a mono signal at SR (``dur`` = original duration in s)."""
    feats: dict[str, float] = {"duration": dur}

    peak = np.abs(y).max() if len(y) else 0.0
    feats["peak"] = float(peak)
    feats["rms_global_db"] = float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)) if len(y) else -180.0
    if peak > 0:
        y = y / peak

    # trim leading/trailing silence, but never down to almost nothing
    yt, _ = librosa.effects.trim(y, top_db=40)
    if len(yt) >= MIN_LEN:
        y = yt
    feats["trimmed_duration"] = len(y) / SR
    if len(y) < MIN_LEN:
        y = np.pad(y, (0, MIN_LEN - len(y)))

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    mel = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=N_MELS)
    logmel = librosa.power_to_db(mel, ref=np.max, top_db=80)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=N_MFCC)
    width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 else mfcc.shape[1] - 1)
    if width >= 3:
        d1 = librosa.feature.delta(mfcc, width=width)
        d2 = librosa.feature.delta(mfcc, order=2, width=width)
    else:
        d1 = np.zeros_like(mfcc)
        d2 = np.zeros_like(mfcc)

    rms = librosa.feature.rms(S=np.sqrt(S), frame_length=N_FFT)
    feats["silence_ratio"] = float(np.mean(rms < 0.01 * rms.max())) if rms.max() > 0 else 1.0

    mag = np.sqrt(S)
    spec = np.vstack([
        librosa.feature.spectral_centroid(S=mag, sr=SR),
        librosa.feature.spectral_bandwidth(S=mag, sr=SR),
        librosa.feature.spectral_rolloff(S=mag, sr=SR),
        librosa.feature.spectral_flatness(S=mag),
        librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[:, : mag.shape[1]],
        librosa.amplitude_to_db(rms, ref=1.0),
    ])
    contrast = librosa.feature.spectral_contrast(S=mag, sr=SR)
    chroma = librosa.feature.chroma_stft(S=S, sr=SR)
    onset = librosa.onset.onset_strength(S=logmel, sr=SR)[None, :]

    feats.update(_stats(mfcc, "mfcc"))
    feats.update(_stats(d1, "dmfcc"))
    feats.update(_stats(d2, "ddmfcc", full=False))
    feats.update(_stats(logmel, "mel", full=False))
    feats.update(_stats(spec, "spec"))
    feats.update(_stats(contrast, "contrast"))
    feats.update(_stats(chroma, "chroma", full=False))
    feats.update(_stats(onset, "onset"))
    feats["onset_rate"] = float(len(librosa.onset.onset_detect(onset_envelope=onset[0], sr=SR)) / max(feats["trimmed_duration"], 1e-3))

    # tempogram-free periodicity cue: autocorrelation peak of the onset envelope
    oe = onset[0] - onset[0].mean()
    if len(oe) > 4 and np.any(oe):
        ac = np.correlate(oe, oe, mode="full")[len(oe) - 1 :]
        ac = ac / (ac[0] + 1e-9)
        feats["onset_ac_peak"] = float(ac[2:].max()) if len(ac) > 2 else 0.0
    else:
        feats["onset_ac_peak"] = 0.0

    frames = np.vstack([mfcc, d1]).T.astype(np.float16)  # (T, 2*N_MFCC)
    return feats, frames


def _safe_extract(path):
    try:
        return extract_clip(path)
    except Exception as e:  # keep the pipeline alive; flag the clip
        print(f"FAILED {path}: {e}")
        return {"failed": 1.0}, np.zeros((1, 2 * N_MFCC), np.float16)


def extract_split(ids: list[str], audio_dir: Path, jobs: int) -> tuple[pd.DataFrame, list[np.ndarray]]:
    res = Parallel(n_jobs=jobs, verbose=5)(
        delayed(_safe_extract)(audio_dir / f"{i}.wav") for i in ids
    )
    df = pd.DataFrame([r[0] for r in res], index=pd.Index(ids, name="id"))
    return df, [r[1] for r in res]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="features")
    ap.add_argument("--jobs", type=int, default=14)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(exist_ok=True)

    for split in ["train", "test"]:
        ids = pd.read_csv(data / f"{split}.csv", dtype={"id": str})["id"].tolist()
        df, frames = extract_split(ids, data / "audio" / split, args.jobs)
        df.to_pickle(out / f"{split}_stats.pkl")
        np.savez_compressed(out / f"{split}_frames.npz", **{i: f for i, f in zip(ids, frames)})
        print(split, df.shape)


if __name__ == "__main__":
    main()
