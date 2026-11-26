"""Window-level training: every window inherits its clip's label and weight;
clip prediction = mean of its windows' probabilities.

    python -m src.win_model cv  --win 3 --wpow 0.5
    python -m src.win_model base --win 3        # cache OOF + test preds for the V3 blend
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src import models as M
from src.cv import run_cv
from src.data import FEAT
from src.v2_noise import make_train_set, setup, unchecked_oof


def load_windows(win, train, test):
    win = f"{win:g}" if isinstance(win, float) else win
    Wtr = pd.read_pickle(FEAT / f"train_win{win}.pkl")
    Wte = pd.read_pickle(FEAT / f"test_win{win}.pkl")
    pos_tr = pd.Series(np.arange(len(train)), index=train["id"])
    pos_te = pd.Series(np.arange(len(test)), index=test["id"])
    gtr = pos_tr.loc[Wtr["id"]].values  # clip position of each window
    gte = pos_te.loc[Wte["id"]].values
    cols = [c for c in Wtr.columns if c not in ("id", "failed")]
    Xw = np.nan_to_num(Wtr[cols].values.astype(np.float32))
    Xwt = np.nan_to_num(Wte[cols].values.astype(np.float32))
    return Xw, gtr, Wtr["n_win"].values, Xwt, gte


def clip_mean(Pw, g, n_clips):
    out = np.zeros((n_clips, Pw.shape[1]))
    np.add.at(out, g, Pw)
    cnt = np.bincount(g, minlength=n_clips)
    return out / np.maximum(cnt, 1)[:, None]


def window_set(tr_clips, cfg, y, chk, P, gtr, nwin, wpow):
    """Map a clip-level train set (after noise handling) to window rows."""
    rows, labs, w = make_train_set(tr_clips, y, chk, P, cfg)
    # rows may repeat a clip (soft expansion) -> handle by iterating entries
    clip_to_entries = pd.Series(np.arange(len(rows))).groupby(rows).apply(list)
    win_idx, win_lab, win_w = [], [], []
    order = np.argsort(gtr, kind="stable")
    starts = np.searchsorted(gtr[order], np.arange(len(y)))
    ends = np.searchsorted(gtr[order], np.arange(len(y)), side="right")
    for clip, entries in clip_to_entries.items():
        wins = order[starts[clip]:ends[clip]]
        for e in entries:
            win_idx.append(wins)
            win_lab.append(np.full(len(wins), labs[e]))
            win_w.append(np.full(len(wins), w[e] / len(wins) ** wpow))
    return np.concatenate(win_idx), np.concatenate(win_lab), np.concatenate(win_w)


def make_model(kind, **over):
    if kind == "lgbm":
        return M.lgbm(**{**dict(n_estimators=500, learning_rate=0.05, colsample_bytree=0.2, max_bin=63,
                                num_leaves=15, min_child_samples=15, n_jobs=3), **over})
    if kind == "xgb":
        return M.xgbc(**{**dict(n_estimators=500, learning_rate=0.08, max_depth=5, colsample_bytree=0.2,
                                max_bin=64), **over})
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "base"])
    ap.add_argument("--win", type=float, default=3.0)
    ap.add_argument("--wpow", type=float, nargs="+", default=[0.5])
    ap.add_argument("--w_chk", type=float, default=3.0)
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--no-cv", action="store_true", help="skip CV, only fit on all data and predict test")
    ap.add_argument("--extra", action="store_true", help="windows file includes extra features (train_win3x.pkl)")
    ap.add_argument("--feat", default=None, help="window feature file suffix, e.g. 3xh -> train_win3xh.pkl")
    ap.add_argument("--params", default="{}", help="JSON overrides for the model factory")
    ap.add_argument("--name", default=None, help="cache name (default win<win>_<model>[_x])")
    a = ap.parse_args()
    import json
    over = json.loads(a.params)

    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    P = unchecked_oof(X, y, chk, C)
    Xw, gtr, nwin, Xwt, gte = load_windows(a.feat or (f"{a.win:g}x" if a.extra else a.win), train, test)
    print(f"windows: train {len(Xw)}, test {len(Xwt)}")
    cfg = dict(w_chk=a.w_chk)
    jobs = 5 if a.model == "lgbm" else 1

    for wpow in a.wpow:
        t = time.time()

        def fp(tr, va):
            wi, wl, ww = window_set(tr, cfg, y, chk, P, gtr, nwin, wpow)
            m = M.fit(make_model(a.model, **over), Xw[wi], wl, ww)
            vmask = np.isin(gtr, va)
            Pw = M.full_proba(m, Xw[vmask], C)
            Pc = clip_mean(Pw, gtr[vmask], len(y))
            return Pc[va]

        r = None
        if not a.no_cv:
            r = run_cv(fp, train, classes, seeds=(0, 1), verbose=False, n_jobs=jobs)
            print(f"win{a.win:g} {a.model} {a.feat or ''} {over} wpow={wpow} w_chk={a.w_chk}: wMAP {r['mean']:.4f} ± {r['std']:.4f} "
                  f"unw {r['unweighted']:.4f}  {time.time()-t:.0f}s", flush=True)

        if a.mode == "base":
            wi, wl, ww = window_set(np.arange(len(y)), cfg, y, chk, P, gtr, nwin, wpow)
            m = M.fit(make_model(a.model, **over), Xw[wi], wl, ww)
            test_p = clip_mean(M.full_proba(m, Xwt, C), gte, len(test))
            name = a.name or (f"win{a.win:g}_{a.model}" + ("_x" if a.extra else ""))
            if r is None:
                np.savez(FEAT / f"v3_{name}.npz", test=test_p)
            else:
                np.savez(FEAT / f"v3_{name}.npz", oof=r["oof"], mask=r["oof_mask"], test=test_p)
            print("cached", name)


if __name__ == "__main__":
    main()
