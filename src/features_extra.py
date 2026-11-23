"""Extra clip features focused on temporal structure (added for V3).

  * log-mel bands: percentiles / max / skew (the base set only has mean & std)
  * modulation: mean |Δ log-mel| and std of Δ per band (how fast each band changes)
  * spectral flux statistics
  * envelope shape: position of the RMS peak, attack / decay slopes, number of
    energy bursts, fraction of frames above several energy levels

    python -m src.features_extra
"""
from __future__ import annotations

import warnings

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import skew

from src.data import FEAT, N_JOBS, audio_dir, load_meta
from src.features import HOP, MIN_LEN, N_FFT, SR, load

warnings.filterwarnings("ignore")


def extra_from_array(y: np.ndarray) -> dict[str, float]:
    peak = np.abs(y).max() if len(y) else 0.0
    if peak > 0:
        y = y / peak
    yt, _ = librosa.effects.trim(y, top_db=40)
    if len(yt) >= MIN_LEN:
        y = yt
    if len(y) < MIN_LEN:
        y = np.pad(y, (0, MIN_LEN - len(y)))
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    logmel = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=64), ref=np.max, top_db=80)
    f: dict[str, float] = {}
    p10, p50, p90 = np.percentile(logmel, [10, 50, 90], axis=1)
    mx = logmel.max(1)
    sk = np.nan_to_num(skew(logmel, 1)) if logmel.shape[1] > 2 else np.zeros(64)
    if logmel.shape[1] > 1:
        d = np.diff(logmel, axis=1)
        mod_abs, mod_std = np.abs(d).mean(1), d.std(1)
    else:
        mod_abs = mod_std = np.zeros(64)
    for i in range(64):
        f[f"xmel{i}_p10"], f[f"xmel{i}_p50"], f[f"xmel{i}_p90"] = p10[i], p50[i], p90[i]
        f[f"xmel{i}_max"], f[f"xmel{i}_skew"] = mx[i], sk[i]
        f[f"xmod{i}_abs"], f[f"xmod{i}_std"] = mod_abs[i], mod_std[i]

    mag = np.sqrt(S)
    flux = np.sqrt((np.diff(mag, axis=1).clip(min=0) ** 2).sum(0)) if mag.shape[1] > 1 else np.zeros(1)
    for k, v in zip(["mean", "std", "max", "p90"], [flux.mean(), flux.std(), flux.max(), np.percentile(flux, 90)]):
        f[f"flux_{k}"] = v

    rms = librosa.feature.rms(S=mag, frame_length=N_FFT)[0]
    rdb = 20 * np.log10(rms + 1e-6)
    T = len(rms)
    ip = int(rms.argmax())
    f["env_peak_pos"] = ip / max(T - 1, 1)
    f["env_attack"] = (rdb[ip] - rdb[0]) / max(ip, 1)
    f["env_decay"] = (rdb[ip] - rdb[-1]) / max(T - 1 - ip, 1)
    for lvl in [6, 12, 20, 30]:
        f[f"env_above_-{lvl}dB"] = float(np.mean(rdb >= rdb.max() - lvl))
    above = rdb >= rdb.max() - 12
    f["env_bursts"] = float(np.sum(np.diff(above.astype(int)) == 1) + above[0])
    f["env_burst_rate"] = f["env_bursts"] / (len(y) / SR)
    return {k: float(v) for k, v in f.items()}


def one(path):
    y, _, _ = load(path)
    return extra_from_array(y)


def main():
    train, test, _ = load_meta()
    for split, df in [("train", train), ("test", test)]:
        res = Parallel(n_jobs=N_JOBS, verbose=0)(delayed(one)(audio_dir(split) / f"{i}.wav") for i in df["id"])
        E = pd.DataFrame(res, index=pd.Index(df["id"], name="id"))
        E.to_pickle(FEAT / f"{split}_extra.pkl")
        print(split, E.shape)


if __name__ == "__main__":
    main()
