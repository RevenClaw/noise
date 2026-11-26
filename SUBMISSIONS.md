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
| sub-v09-2026-11-26 | 2026-11-26 | V5: V4a's six members swapped for their newest augmented variants (lgbm_xha2, xgb_xha2, svm_xha, logreg_xha, win3_xgb_xha, win3_xgb_xha3); geometric mean + EM beta=1 | 0.907 (unw+EM 0.876) | 0.878 | Kaggle description says "sub-v07" by mistake (v07/v08 were already taken by the v4b_aug24 pair); top-1 changed on 8.4% of test vs sub-v06 |
