"""Pitch and harmonic-structure features (added after the V3 error analysis).

The base/extra features describe the spectral envelope and its dynamics but say
nothing about *periodicity*; many confusions are between pitched sources. Per clip
(and per 3 s window) we compute:
  * periodicity: normalised autocorrelation peak per frame (Boersma window
    correction), voiced fractions, f0 statistics and stability
  * harmonic envelope: level of harmonics 1..10 relative to the strongest one,
    averaged over voiced frames (pitch-independent timbre), odd/even ratio,
    tristimulus, harmonic slope, fraction of energy on the harmonics
  * HPSS: harmonic vs percussive energy, MFCCs of each component
  * spectral shape per frame: entropy, slope, skewness, kurtosis, crest
  * tonnetz (from chroma_stft)

    python -m src.features_harm            # clip level -> {split}_harm.pkl, windows -> {split}_win3xh.pkl
"""
from __future__ import annotations

import argparse
import warnings

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data import FEAT, N_JOBS, audio_dir, load_meta
from src.features import MIN_LEN, SR, load

warnings.filterwarnings("ignore")

NF, HP = 2048, 512
FMIN, FMAX = 40.0, 2000.0
LMIN, LMAX = int(SR / FMAX), int(SR / FMIN)
NH = 10
_WIN = np.hanning(NF).astype(np.float32)
_RW = np.fft.irfft(np.abs(np.fft.rfft(_WIN, 2 * NF)) ** 2)[:NF]
_RW = _RW / _RW[0]


def _st(x, name, out, q=True):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        vals = dict(mean=-1.0, std=0.0, p10=-1.0, p50=-1.0, p90=-1.0) if q else dict(mean=-1.0, std=0.0)
    else:
        vals = dict(mean=x.mean(), std=x.std())
        if q:
            vals.update(zip(["p10", "p50", "p90"], np.percentile(x, [10, 50, 90])))
    for k, v in vals.items():
        out[f"{name}_{k}"] = float(v)


def harm_from_array(y: np.ndarray) -> dict[str, float]:
    f: dict[str, float] = {}
    peak = np.abs(y).max() if len(y) else 0.0
    if peak > 0:
        y = y / peak
    yt, _ = librosa.effects.trim(y, top_db=40)
    if len(yt) >= MIN_LEN:
        y = yt
    if len(y) < NF:
        y = np.pad(y, (0, NF - len(y)))
    y = y.astype(np.float32)

    # ---- periodicity / f0 ---------------------------------------------------------------
    fr = librosa.util.frame(y, frame_length=NF, hop_length=HP).T * _WIN      # (T, NF)
    e = (fr ** 2).sum(1)
    edb = 10 * np.log10(e + 1e-10)
    act = edb >= edb.max() - 40
    fr, edb = fr[act], edb[act]
    spec = np.fft.rfft(fr, 2 * NF, axis=1)
    r = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :NF]
    r = r / (r[:, :1] + 1e-12) / np.maximum(_RW, 1e-3)
    seg = r[:, LMIN:LMAX]
    smax = seg.max(1)
    # first local maximum reaching 90% of the global maximum (limits octave-down errors)
    loc = np.zeros_like(seg, bool)
    loc[:, 1:-1] = (seg[:, 1:-1] >= seg[:, :-2]) & (seg[:, 1:-1] >= seg[:, 2:])
    cand = loc & (seg >= 0.9 * smax[:, None])
    lag = np.where(cand.any(1), cand.argmax(1), seg.argmax(1)) + LMIN
    strength = np.clip(smax, 0, 1)
    f0 = SR / lag
    _st(strength, "per", f)
    f["per_max"] = float(strength.max())
    for t in (0.5, 0.7, 0.85):
        f[f"voiced_{t}"] = float(np.mean(strength >= t))
    hnr = 10 * np.log10(np.clip(strength, 1e-3, 0.999) / (1 - np.clip(strength, 1e-3, 0.999)))
    _st(hnr, "hnr", f, q=False)
    v = strength >= 0.7
    lf0 = np.log2(f0[v])
    _st(lf0, "lf0", f)
    f["lf0_range"] = float(np.ptp(lf0)) if v.sum() > 1 else 0.0
    f["lf0_jitter"] = float(np.median(np.abs(np.diff(lf0)))) if v.sum() > 2 else -1.0

    # ---- harmonic envelope over voiced frames ---------------------------------------
    mag = np.abs(np.fft.rfft(fr[v], NF, axis=1)) if v.any() else np.zeros((0, NF // 2 + 1))
    df = SR / NF
    if len(mag):
        k = np.arange(1, NH + 1)
        hz = f0[v][:, None] * k[None, :]
        ok = hz < SR / 2 - 2 * df
        b = np.clip(np.round(hz / df).astype(int), 1, mag.shape[1] - 2)
        rows = np.arange(len(mag))[:, None]
        amp = np.maximum(np.maximum(mag[rows, b - 1], mag[rows, b]), mag[rows, b + 1])
        amp = np.where(ok, amp, np.nan)
        adb = 20 * np.log10(amp + 1e-9)
        rel = adb - np.nanmax(adb, 1, keepdims=True)
        mrel = np.nanmean(rel, 0)
        for i in range(NH):
            f[f"harm{i+1}_rel"] = float(mrel[i]) if np.isfinite(mrel[i]) else -80.0
        a2 = np.nan_to_num(amp) ** 2
        odd, even = a2[:, 2::2].sum(1), a2[:, 1::2].sum(1)
        _st(10 * np.log10((odd + 1e-9) / (even + 1e-9)), "odd_even", f, q=False)
        tot = a2.sum(1) + 1e-12
        _st(a2[:, 0] / tot, "tri1", f, q=False)
        _st(a2[:, 1:4].sum(1) / tot, "tri2", f, q=False)
        _st(a2[:, 4:].sum(1) / tot, "tri3", f, q=False)
        kk = np.where(ok, k[None, :], np.nan)
        km = np.nanmean(kk, 1, keepdims=True)
        am = np.nanmean(adb, 1, keepdims=True)
        slope = np.nansum((kk - km) * (adb - am), 1) / (np.nansum((kk - km) ** 2, 1) + 1e-9)
        _st(slope, "harm_slope", f, q=False)
        _st(tot / ((mag ** 2).sum(1) + 1e-12), "harm_energy", f, q=False)
    else:
        for i in range(NH):
            f[f"harm{i+1}_rel"] = -80.0
        for n in ("odd_even", "tri1", "tri2", "tri3", "harm_slope", "harm_energy"):
            f[f"{n}_mean"], f[f"{n}_std"] = -1.0, 0.0

    # ---- HPSS --------------------------------------------------------------------------
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    H, P = librosa.decompose.hpss(S, kernel_size=31)
    eh, ep = (H ** 2).sum(0), (P ** 2).sum(0)
    f["hpss_ratio"] = float(eh.sum() / (eh.sum() + ep.sum() + 1e-12))
    _st(eh / (eh + ep + 1e-12), "hpss_frame", f)
    for nm, M in (("H", H), ("P", P)):
        lm = librosa.power_to_db(librosa.feature.melspectrogram(S=M ** 2, sr=SR, n_mels=40), ref=np.max(S ** 2) + 1e-12, top_db=80)
        mf = librosa.feature.mfcc(S=lm, n_mfcc=13)
        for i in range(13):
            f[f"{nm}mfcc{i}_mean"], f[f"{nm}mfcc{i}_std"] = float(mf[i].mean()), float(mf[i].std())
        _st(librosa.feature.spectral_centroid(S=M, sr=SR)[0], f"{nm}cent", f, q=False)

    # ---- spectral shape per frame -----------------------------------------------------
    Sa = S[:, (S ** 2).sum(0) > 0]
    if Sa.shape[1] == 0:
        Sa = S + 1e-9
    pdist = Sa / (Sa.sum(0, keepdims=True) + 1e-12)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)[:, None]
    _st(-(pdist * np.log(pdist + 1e-12)).sum(0) / np.log(len(pdist)), "sentropy", f)
    mu = (pdist * freqs).sum(0)
    sd = np.sqrt((pdist * (freqs - mu) ** 2).sum(0)) + 1e-9
    _st((pdist * ((freqs - mu) / sd) ** 3).sum(0), "sskew", f)
    _st(np.log((pdist * ((freqs - mu) / sd) ** 4).sum(0) + 1e-9), "skurt", f)
    _st(Sa.max(0) / (Sa.mean(0) + 1e-12), "screst", f)
    ldb = 20 * np.log10(Sa + 1e-9)
    fc = freqs[:, 0] - freqs.mean()
    _st((fc[:, None] * (ldb - ldb.mean(0))).sum(0) / (fc ** 2).sum(), "sslope", f)

    # ---- tonnetz -----------------------------------------------------------------------
    chroma = librosa.feature.chroma_stft(S=S ** 2, sr=SR)
    tz = librosa.feature.tonnetz(chroma=chroma, sr=SR)
    for i in range(6):
        f[f"tonnetz{i}_mean"], f[f"tonnetz{i}_std"] = float(tz[i].mean()), float(tz[i].std())
    return {k: float(v) for k, v in f.items()}


def one_clip(path, win, hop, max_windows):
    from src.windows import segments
    y, _, _ = load(path)
    clip = harm_from_array(y)
    wins = [dict(harm_from_array(s), win_idx=k) for k, s in enumerate(segments(y, win, hop, max_windows))]
    return clip, wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=float, default=3.0)
    ap.add_argument("--hop", type=float, default=1.5)
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    a = ap.parse_args()
    train, test, _ = load_meta()
    for split, df in [("train", train), ("test", test)]:
        res = Parallel(n_jobs=a.jobs, verbose=2)(
            delayed(one_clip)(audio_dir(split) / f"{i}.wav", a.win, a.hop, 10) for i in df["id"])
        Hc = pd.DataFrame([r[0] for r in res], index=pd.Index(df["id"], name="id"))
        Hc.to_pickle(FEAT / f"{split}_harm.pkl")
        Hw = pd.DataFrame([dict(w, id=i) for i, r in zip(df["id"], res) for w in r[1]])
        Wx = pd.read_pickle(FEAT / f"{split}_win{a.win:g}x.pkl")
        Hw = Hw.rename(columns={c: f"h_{c}" for c in Hw.columns if c not in ("id", "win_idx")})
        Wxh = Wx.merge(Hw, on=["id", "win_idx"], how="left", validate="one_to_one")
        assert len(Wxh) == len(Wx) and (Wxh["id"].values == Wx["id"].values).all()
        Wxh.to_pickle(FEAT / f"{split}_win{a.win:g}xh.pkl")
        print(split, Hc.shape, Wxh.shape, flush=True)


if __name__ == "__main__":
    main()
