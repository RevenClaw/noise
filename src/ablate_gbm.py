"""Ablation of noise-handling settings for LightGBM (stats features).

    python -m src.ablate_gbm
"""
import time

import numpy as np

from src import models as M
from src.cv import run_cv
from src.v2_noise import make_train_set, setup, unchecked_oof

# Done 2026-11-23: plain 0.8525, w_chk3 0.8572, w_chk10 0.8532, conf_f0.2 0.8480, conf_f0.2_chk3 0.8512
GRID_DONE = [
    dict(name="plain"),
    dict(name="w_chk3", w_chk=3),
    dict(name="w_chk10", w_chk=10),
    dict(name="conf_f0.2", mode="conf", gamma=1.0, floor=0.2),
    dict(name="conf_f0.2_chk3", mode="conf", gamma=1.0, floor=0.2, w_chk=3),
    dict(name="conf_f0.2_chk10", mode="conf", gamma=1.0, floor=0.2, w_chk=10),
]
GRID = [
    dict(name="w_chk2", w_chk=2),
    dict(name="w_chk5", w_chk=5),
    dict(name="dw0.5_chk3", mode="weight", flag_weight=0.5, w_chk=3),
    dict(name="dw0.2_chk3", mode="weight", flag_weight=0.2, w_chk=3),
    dict(name="conf_f0.5_chk3", mode="conf", gamma=1.0, floor=0.5, w_chk=3),
    dict(name="drop_t0.5_chk3", mode="drop", thr_scale=0.5, w_chk=3),
    dict(name="conf_f0.1_chk5", mode="conf", gamma=1.0, floor=0.1, w_chk=5),
    dict(name="conf_g2_f0.05_chk5", mode="conf", gamma=2.0, floor=0.05, w_chk=5),
    dict(name="drop_chk5", mode="drop", w_chk=5),
    dict(name="dw0.2_chk5", mode="weight", flag_weight=0.2, w_chk=5),
]


def main():
    train, test, classes, X, Xt, y, chk = setup()
    C = len(classes)
    P = unchecked_oof(X, y, chk, C)
    make = lambda: M.lgbm(n_estimators=400, learning_rate=0.05, colsample_bytree=0.2,
                          max_bin=63, num_leaves=15, min_child_samples=8, n_jobs=3)
    for cfg in GRID:
        t = time.time()

        def fp(tr, va):
            rows, labs, w = make_train_set(tr, y, chk, P, cfg)
            return M.full_proba(M.fit(make(), X[rows], labs, w), X[va], C)

        r = run_cv(fp, train, classes, seeds=(0, 1), verbose=False, n_jobs=5)
        print(f"{cfg['name']:20s} wMAP {r['mean']:.4f} ± {r['std']:.4f}  unw {r['unweighted']:.4f}  {time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
