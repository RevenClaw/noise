"""Modulation, rhythm and constant-Q features (added on 27 Nov after a feature-gap review).

The other blocks describe the spectral envelope (mel/MFCC), its frame-to-frame change and pitch. Three
kinds of information were still missing:
  * spectro-temporal modulation: how strongly each frequency region fluctuates at 0.3-22 Hz
    (engines and hums are steady, rain/applause flicker fast, speech sits near 4 Hz)
  * rhythm: tempogram (autocorrelation of the onset envelope) summarised over lag ranges
    (regular events such as footsteps, knocking, clock ticks)
  * constant-Q spectrum: log-frequency resolution (12 bins per octave), better than mel for pitched sources
  * energy share of a few linear-frequency bands (very low and very high frequencies)

Computed for train/test clips and for every augmented copy of the checked clips (same transform and seed
as ``src.augment``), so the copies can be used by members that include this block.

    python -m src.features_mod                      # train + test  -> features/{split}_mod.pkl
    python -m src.features_mod --aug aug aug2 aug3  # augmented copies -> features/{prefix}_mod.pkl
    python -m src.features_mod --windows [--aug aug aug2 aug3]   # per 3 s window -> {split|prefix}_win3m.pkl
"""
from __future__ import annotations

import argparse
import warnings

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data import FEAT, N_JOBS, audio_dir, load_meta
from src.features import HOP, MIN_LEN, N_FFT, SR, load

warnings.filterwarnings("ignore")

MOD_EDGES = [0.3, 1, 2, 4, 8, 16, 22]  # modulation-frequency bands in Hz (frame rate 43 Hz)
LAG_EDGES = [2, 4, 8, 16, 32, 64, 128]  # tempogram lag bands in frames (46 ms ... 3 s)
SEG = 128  # frames per modulation segment (about 3 s)


def mod_from_array(y: np.ndarray) -> dict[str, float]:
    f: dict[str, float] = {}
    peak = np.abs(y).max() if len(y) else 0.0
    if peak > 0:
        y = y / peak
    yt, _ = librosa.effects.trim(y, top_db=40)
    if len(yt) >= MIN_LEN:
        y = yt
    if len(y) < 4 * N_FFT:
        y = np.pad(y, (0, 4 * N_FFT - len(y)))

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    # linear-frequency energy shares
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    tot = S.sum() + 1e-12
    for lo, hi in [(0, 100), (100, 300), (5000, 8000), (8000, SR / 2 + 1)]:
        f[f"band_{lo}_{int(hi)}"] = float(S[(freqs >= lo) & (freqs < hi)].sum() / tot)

    # modulation spectrum of 8 mel band groups
    logmel = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=32), ref=np.max, top_db=80)
    G = logmel.reshape(8, 4, -1).mean(1)  # (8, T)
    T = G.shape[1]
    L = min(SEG, T)
    starts = range(0, max(T - L, 0) + 1, max(L // 2, 1))
    win = np.hanning(L)
    P = np.mean([np.abs(np.fft.rfft((G[:, s:s + L] - G[:, s:s + L].mean(1, keepdims=True)) * win, axis=1)) ** 2
                 for s in starts], axis=0)  # (8, L//2+1)
    mf = np.fft.rfftfreq(L, d=HOP / SR)
    for g in range(8):
        e = []
        for k in range(len(MOD_EDGES) - 1):
            m = (mf >= MOD_EDGES[k]) & (mf < MOD_EDGES[k + 1])
            e.append(P[g, m].mean() if m.any() else 0.0)
        e = np.asarray(e)
        f[f"mod_g{g}_tot"] = float(np.log(e.sum() + 1e-9))
        for k, v in enumerate(e / (e.sum() + 1e-12)):
            f[f"mod_g{g}_b{k}"] = float(v)
    # centroid of the modulation spectrum per group (how fast that region fluctuates)
    for g in range(8):
        w = P[g, mf > 0.3]
        f[f"mod_g{g}_centroid"] = float((mf[mf > 0.3] * w).sum() / (w.sum() + 1e-12))

    # rhythm: tempogram summarised over lag bands
    onset = librosa.onset.onset_strength(S=logmel, sr=SR)
    tg = librosa.feature.tempogram(onset_envelope=onset, sr=SR, hop_length=HOP, win_length=128)
    ac = tg.mean(1)  # (128,) mean normalised autocorrelation per lag
    for k in range(len(LAG_EDGES) - 1):
        f[f"tempo_lag{LAG_EDGES[k]}"] = float(ac[LAG_EDGES[k]:LAG_EDGES[k + 1]].max())
    f["tempo_peak_lag"] = float(np.argmax(ac[2:]) + 2)
    f["tempo_std_over_time"] = float(tg[2:].max(0).std())

    # constant-Q spectrum: 7 octaves from C1 (32.7 Hz), 12 bins per octave
    Cq = librosa.amplitude_to_db(np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, n_bins=84, bins_per_octave=12)),
                                 ref=np.max, top_db=80)
    for i, (mu, sd) in enumerate(zip(Cq.mean(1), Cq.std(1))):
        f[f"cqt{i}_mean"] = float(mu)
        f[f"cqt{i}_std"] = float(sd)
    peaky = Cq.max(0) - np.median(Cq, 0)  # how tonal each frame is on a log-frequency axis
    f["cqt_peaky_mean"], f["cqt_peaky_std"] = float(peaky.mean()), float(peaky.std())
    return f


def _win_rows(y):
    from src.windows import segments
    return [dict(mod_from_array(seg), win_idx=k) for k, seg in enumerate(segments(y, 3.0, 1.5, 10))]


def _compact(rows):
    """(column names, float32 matrix): small to send back from the worker processes."""
    keys = tuple(rows[0])
    return keys, np.array([[r[k] for k in keys] for r in rows], np.float32)


def _clip(path, windows=False):
    y, _, _ = load(path)
    return _compact(_win_rows(y)) if windows else mod_from_array(y)


def _aug(path, src, names, windows=False):
    from src.augment import AUGS
    y0, _, _ = load(path)
    out = []
    for k, name in enumerate(names):  # same rng seed as src.augment.one (seed 0)
        rng = np.random.default_rng(src * 17 + k + 31 * (name in ("crop2",)) + 57 * (name in ("crop3",)))
        y = AUGS[name](y0, rng).astype(np.float32)
        if windows:
            out.append(_compact(_win_rows(y)))
        else:
            f = mod_from_array(y)
            out.append((tuple(f), np.fromiter(f.values(), np.float32, len(f))))
    return src, out


def _win_frame(ids, res):
    keys = res[0][0]
    D = pd.DataFrame(np.vstack([m for _, m in res]), columns=list(keys))
    D.insert(0, "id", np.repeat(list(ids), [len(m) for _, m in res]))
    D["win_idx"] = D["win_idx"].astype(int)
    return D.rename(columns={c: f"m_{c}" for c in keys if c != "win_idx"})


def main():
    from src.augment import ROUND1, ROUND2, ROUND3, ROUND4
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", nargs="*", default=None, help="augmentation prefixes (aug aug2 aug3 aug4)")
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    ap.add_argument("--windows", action="store_true", help="per 3 s window instead of per clip")
    a = ap.parse_args()
    train, test, _ = load_meta()
    rounds = {"aug": ROUND1, "aug2": ROUND2, "aug3": ROUND3, "aug4": ROUND4}
    if a.windows:
        if a.aug is None:
            for split, df in [("train", train), ("test", test)]:
                res = Parallel(n_jobs=a.jobs, verbose=1)(
                    delayed(_clip)(audio_dir(split) / f"{i}.wav", True) for i in df["id"])
                D = _win_frame(df["id"], res)
                D.to_pickle(FEAT / f"{split}_win3m.pkl")
                print(split, "windows", D.shape, flush=True)
        for pre in a.aug or []:
            names = rounds[pre]
            meta = pd.read_csv(FEAT / f"{pre}_meta.csv")
            srcs = sorted(meta["src"].unique())
            res = Parallel(n_jobs=a.jobs, verbose=1)(
                delayed(_aug)(audio_dir("train") / f"{train['id'].iat[s]}.wav", int(s), names, True) for s in srcs)
            ids = [f"{train['id'].iat[s]}__{n}" for s, _ in res for n in names]
            D = _win_frame(ids, [o for _, out in res for o in out])
            D.to_pickle(FEAT / f"{pre}_win3m.pkl")
            print(pre, "windows", D.shape, flush=True)
        return
    if a.aug is None:
        for split, df in [("train", train), ("test", test)]:
            res = Parallel(n_jobs=a.jobs, verbose=1)(delayed(_clip)(audio_dir(split) / f"{i}.wav") for i in df["id"])
            D = pd.DataFrame(res, index=pd.Index(df["id"], name="id")).astype(np.float32)
            D.to_pickle(FEAT / f"{split}_mod.pkl")
            print(split, D.shape, flush=True)
        return
    for pre in a.aug:
        names = rounds[pre]
        meta = pd.read_csv(FEAT / f"{pre}_meta.csv")
        srcs = sorted(meta["src"].unique())
        res = Parallel(n_jobs=a.jobs, verbose=1)(
            delayed(_aug)(audio_dir("train") / f"{train['id'].iat[s]}.wav", int(s), names) for s in srcs)
        rows = {}
        for s, out in res:
            for name, (keys, vals) in zip(names, out):
                rows[f"{train['id'].iat[s]}__{name}"] = vals
        keys = res[0][1][0][0]
        D = pd.DataFrame(np.vstack([rows[i] for i in meta["id"]]), index=pd.Index(meta["id"], name="id"),
                         columns=list(keys))
        D.to_pickle(FEAT / f"{pre}_mod.pkl")
        print(pre, D.shape, flush=True)


if __name__ == "__main__":
    main()
