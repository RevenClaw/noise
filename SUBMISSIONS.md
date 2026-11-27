# Submission log

Every Kaggle submission is tagged in git as `sub-vNN-YYYY-MM-DD`.

| Tag | Date | Model version | Checked-CV MAP@3 | Public LB | Notes |
|---|---|---|---|---|---|
| sub-v01-2026-11-23 | 2026-11-23 | V1 baseline: MFCC mean/std + LightGBM, all labels as-is | 0.604 ± 0.003 | 0.737 | 60 features |
| sub-v02-2026-11-23 | 2026-11-23 | V2: 885 librosa features + RBF-SVM + continuous confidence weights from unchecked-only noise detector | 0.830 ± 0.000 | 0.805 | CV now class-prior weighted |
| sub-v03-2026-11-23 | 2026-11-23 | V3: equal-weight geometric mean of LGBM+XGB (clip & 3 s windows, checked x3), SVM + LogReg (confidence weights) | 0.876 | 0.851 | |
| sub-v04-2026-11-23 | 2026-11-23 | V3b: V3 ensemble + EM test-prior adaptation (Saerens 2002, beta=1) | n/a (prior shift; offline check 0.800→0.825 unweighted) | 0.860 | top-1 changed on 11% of test |
| sub-v05-2026-11-23 | 2026-11-23 | V3 final: 6 members on extended features (LGBM/XGB clip + 3 s window, SVM, LogReg), geometric mean + EM prior | 0.881 (unw+EM 0.838) | 0.857 | public LB -0.0025 vs sub-v04 is within noise (±0.016); CV +0.005 / +0.013 |
| sub-v06-2026-11-26 | 2026-11-26 | V4a (interim): + pitch/harmonic features (139) and 6 augmented copies of each checked clip; clip LGBM/XGB (harm+aug), SVM/LogReg (harm), win3 LGBM/XGB (unchanged); geometric mean + EM | 0.893 (unw+EM 0.856) | 0.871 | top-1 changed on 7% of test vs sub-v05 |
| sub-v07-2026-11-26 | 2026-11-26 | V4b: 24 augmented copies per checked clip (3 rounds); clip LGBM/XGB + win3 XGB (harm + 24 copies), SVM/LogReg (harm + 6 copies); geometric mean + EM with beta=0.5 | 0.908 (unw 0.868, unw+EM0.5 0.880) | 0.886 | EM beta=0.5 chosen from no-shift / full-shift simulations on the checked OOF |
| sub-v08-2026-11-26 | 2026-11-26 | same as sub-v07 with EM beta=1.0 (paired check) | 0.908 (unw+EM1 0.874) | 0.874 | confirms beta=0.5 > 1.0 (paired, same model): +0.012 |
| sub-v09-2026-11-26 | 2026-11-26 | `v5_upgrade6_em.csv` by Aryav Jain (commit 065c806, branch `aryav/v5-blend`): lgbm/xgb xha2, svm/logreg xha, win3 xgb xha + xha3, 6-member geo mean + EM | 0.907 | 0.878 | submitted 12:34 UTC between sub-v08 and sub-v09; tag added afterwards at its source commit |
| sub-v09b-2026-11-26 | 2026-11-26 | V3 final candidate: as sub-v07 but LogReg with 24 copies (members lgbm_xha3, xgb_xha3, svm_xha, logreg_xha3, win3_xgb_xha3), geo mean + EM beta=0.5 | 0.9094 (unw 0.873, unw+EM0.5 0.888) | 0.885 | paired with sub-v07: -0.0007, top-1 differs on 2%: noise; kept because CV is higher. Not adopted on CV: 36 copies, LDA+kNN, ExtraTrees, 2nd window seed |
| sub-v10-2026-11-27 | 2026-11-27 | **FINAL** V3 = `notebooks/final_submission.ipynb` `submission_v3.csv` (members lgbm_xha3, xgb_xha3, svm_xha, logreg_xha3, win3_xgb_xha3; geo mean + EM beta 0.5); tag at the notebook commit 356a0a9 | 0.9097 (unw 0.874, unw+EM0.5 0.885) | 0.8875 | best public so far; same model as sub-v09 (re-run). 27 Nov experiments (CatBoost, modulation/CQT block, no-duration, duration weights) did not beat it beyond seed noise |
