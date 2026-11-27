# CLAUDE.md: PS4 "Listening Past the Noise" (Kaggle `project4`)

Read this before touching anything. It gives the current state, the rules, how to evaluate an idea, what already improved the score, and what was tried and failed, so the work isn't repeated.

## 0. Status (updated 2026-11-27 18:00 IST)

- **Kaggle deadline: 2026-11-27 18:30 UTC = 28 Nov 00:00 IST.** After that, nothing counts.
- **Only the LAST submission before the deadline counts** (course rule). The leaderboard's own "best" doesn't matter.
- **Final model:** V3 in `notebooks/final_submission.ipynb`, executed end to end with 0 errors (commit `356a0a9`).
  - Members: `lgbm_xha3`, `xgb_xha3`, `svm_xha`, `logreg_xha3`, `win3_xgb_xha3`.
  - Combined by an equal-weight geometric mean, then EM prior adaptation with β = 0.5.
  - Checked CV: wMAP@3 **0.9097**, unweighted 0.8739, unweighted after EM(0.5) **0.8849**.
- **Best public score: sub-v10 0.8875** (the final notebook file, submitted 27 Nov 17:53 IST, tag `sub-v10-2026-11-27` at 356a0a9). Earlier: sub-v07 0.886, sub-v09 0.885.
- **Final upload done:** `submissions/v3_final_notebook.csv` was submitted as sub-v10 (0.8875). It is the last submission so far. If anything else is submitted before the deadline, re-submit the chosen final file **last**.
- **Kaggle quota:** 5 submissions per day, reset at 00:00 UTC (05:30 IST). 1 used on 27 Nov (sub-v10).
- **Untagged submission:** `v5_upgrade6_em.csv` (public 0.878) was submitted on 26 Nov from outside this repo. It is logged as untagged in `SUBMISSIONS.md`; the user has been asked who made it.
- **Still needs the user:**
  - Approval to push to GitHub (`origin` = `git@github.com:RevenClaw/noise.git`): local `main` is ahead of `origin/main`, and the `sub-v06`…`sub-v10` tags are not pushed. The TA must be added as a collaborator. A teammate's branch `origin/aryav/v5-blend` probably holds the source of the untagged `v5_upgrade6_em.csv`.
  - Approval to push `kaggle_kernel/` as a private Kaggle kernel.
  - Team names and roles for `CONTRIBUTIONS.md`.

## 1. Hard rules (from `Project-Instructions.pdf` and `ML Project Statements.pdf`; breaking these makes the work invalid)

- **Classical ML only.**
  - Not allowed: pretrained models or embeddings, deep nets, PyTorch/TF, and **MLPs** (not on the PS4 list).
  - Allowed models: LR, SVM, kNN, GMM/EM, HMM, k-means, PCA, trees, RF, XGBoost/LightGBM/CatBoost, and stacking.
- **Libraries:** numpy, pandas, scipy, sklearn, statsmodels, imblearn, xgboost, lightgbm, catboost, librosa, soundfile, joblib, matplotlib and seaborn. Anything else needs the TA's OK.
- **No external data.** Don't use FSDKaggle2018 or the original Freesound data, its published test labels, or matching clips back to it.
  - The other group's repo (`varunbly/Listening-Past-the-Noise-Group13`, branch `submission/improved-ensemble`) does this. It is **read-only inspiration**: never modify it, never copy its code.
- **No hand labelling.** No labelling by ear and no LLM-made predictions. Listening is only for understanding the data.
- **Allowed noise methods:** sample weighting, CV filtering/relabelling, EM over the true label, self-training, and label propagation.
- **Every Kaggle submission needs:**
  - A git tag `sub-vNN-YYYY-MM-DD` at the commit that produced it. The next one is **sub-v11**.
  - A row in `SUBMISSIONS.md`: tag, date, model, checked-CV, public LB, notes.
- **Final notebook:** contains 3 model versions (V1, V2, V3), each writing a CSV, plus markdown analysis. It is mirrored on GitHub.
- **Commits:**
  - Commit as the user's git identity (RevenClaw).
  - End every message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Never commit `data/`, `features/`, tokens or `.env`.
- **Kaggle token:** in `~/.kaggle/access_token`. Never print or share it; teammates use their own.
- **Ask the user first** before any outward-facing action other than competition submissions: pushing to GitHub, pushing a Kaggle kernel, and so on.

## 2. Data and metric

- **Train:** 5,604 clips in 41 classes (C01–C41). Class sizes range from 42 to 242 (median 152).
- **Checked clips:** 620 have `checked = 1` (clean labels).
  - 34 classes have 10 checked clips each.
  - 7 classes have 40 each: C03, C39, C10, C14, C38, C05 and C36. These are also the smallest classes; C03 has 40 of its 42 clips checked.
- **Unchecked clips:** the rest. Some unknown, class-dependent share is wrong, always swapped with another of the 41 classes.
- **Test:** 1,592 clips, all clean. Public LB = 30% of test (about 478 clips), so **one public score has an SE of about ±0.016**. Choose models by CV and use the LB only for *paired* checks (two submissions that differ in one setting).
- **Metric:** MAP@3. Always submit 3 labels: `id,label` with `label = "Cxx Cyy Czz"` (see `src/cv.write_submission`).
- **Prior shift:** the predicted test class distribution is flatter than the training class sizes. That is why EM prior adaptation helps (§5.6).

## 3. Validation protocol (`src/cv.py`); trust only numbers produced this way

- **Folds:** stratified 5-fold over the **checked clips only**.
  - Training fold = every unchecked clip + checked clips from the other folds.
  - Validation fold = the held-out checked clips.
- **Seeds:** 2 seeds × 5 folds (`SEEDS = (0, 1)`). OOF probabilities are averaged over seeds and cached.
- **Main score: prior-weighted MAP@3 ("wMAP").** Each checked clip is weighted by n_class / checked_class, so the nearly balanced checked set mimics the test prior. This was verified with V1: weighted CV 0.734 vs public 0.737.
- **Also report:**
  - Unweighted MAP@3 (balanced classes).
  - **"unw+EM.5"**: unweighted after EM with β = 0.5. This simulates a train → balanced prior shift and is the best offline proxy for the public LB after EM.
- **Noise floor:** about ±0.005 for a single member, about ±0.002–0.003 for the ensemble. Gains smaller than that are noise.
- **Don't tune ensemble weights or stack on the OOF.** With 620 clips it overfits. Equal-weight geometric mean is the rule.
- **Augmented copies** (§5.4) are added to a training fold only when their source clip is in that fold, so held-out clips never leak.
- **Noise detector:** `features/P_unchecked_svm_s0.npy` is trained on unchecked rows only, so it never sees checked labels and is shared by all folds.

## 4. Environment and machine (read before running anything heavy)

- **Environment:** `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ps4` (Python 3.11). The base `python` lacks the project libraries.
- **Laptop:** 14 GB RAM (Firefox often uses about 6 GB), 16 cores, RTX 4060.
- **A global OOM on 26 Nov killed everything**, including the Claude Code terminal. Run every long job as a capped unit:
  ```bash
  systemd-run --user --unit=ps4-<name> -p MemoryMax=5G -p MemorySwapMax=512M --collect \
    bash -c "source ~/miniconda3/etc/profile.d/conda.sh && conda activate ps4 && cd $PWD && \
             PYTHONWARNINGS=ignore python -u -m src.aug_train clip <member> > logs/<name>.log 2>&1"
  ```
  - Run at most **one CPU-heavy and one GPU job** at a time. Two LightGBM processes with 14 threads each thrash badly.
  - Raise a running unit's cap with `systemctl --user set-property --runtime ps4-<name> MemoryMax=6G`.
  - Augmentation extraction peaks at about 4.7 GB.
- **Never `pkill -f`**: it matches and kills your own shell. Kill by PID.
- **In wait loops**, don't `pgrep -f` a string that appears in the loop's own command line. Wait on output files, or on `systemctl --user is-active`.
- **Foreground `sleep` is blocked** in Claude Code. Use background until-loops or Monitor.
- **GPU:**
  - `src/models.py` picks the XGBoost device **at import time** from `nvidia-smi -L` (`cuda`, otherwise `cpu`).
  - The dGPU sometimes **detaches while idle**: `nvidia-smi -L` prints "No devices found", and only a reboot fixes it. **It was detached again at 13:15 IST on 27 Nov.**
  - Without the GPU, the window XGBoost is several times slower (on GPU it takes about 30 min for CV + fit). Check before starting GPU jobs and tell the user if a reboot is needed.
- **A30 server:** available if the laptop isn't enough. Tell the user if it's needed.
- **`tail`:** with several files use `tail -n 3` (uutils tail rejects `tail -3`).

## 5. What improved the score, in order

All CV numbers are checked CV over 2 seeds × 5 folds. "u" = unweighted.

| Step | Change | Checked-CV wMAP | Public LB |
|---|---|---|---|
| V1 (sub-v01) | MFCC mean/std (60 features) + LightGBM, labels as given | 0.730 (u 0.603) | 0.737 |
| V2 (sub-v02) | 885 librosa features, RBF-SVM, continuous confidence weights from an unchecked-only noise detector | 0.830 | 0.805 |
| sub-v03 | Equal-weight geometric mean: clip LGBM/XGB, 3 s window LGBM/XGB, SVM, LogReg; trees with checked ×3 | 0.876 | 0.851 |
| sub-v04 | + EM test-prior adaptation (β = 1) | (u 0.800 → 0.825) | 0.860 |
| sub-v05 | + 461 temporal "extra" features for every member | 0.881 | 0.857 |
| sub-v06 | + 139 pitch/harmonic features + 6 augmented copies of each checked clip | 0.893 | 0.871 |
| sub-v07 | 24 augmented copies (3 rounds), 5 members, EM **β = 0.5** | 0.908 | **0.886** |
| sub-v08 | Same as v07 with β = 1 (paired check) | 0.908 | 0.874 |
| sub-v09 | As v07 with LogReg also on 24 copies (= final V3) | 0.9094 (0.9097 in the notebook re-run) | 0.885 |

### 5.1 Label-noise handling (`src/noise.py`, `src/v2_noise.py`)

- **Detector:** an SVM trained on unchecked rows only, giving out-of-fold P(class) per unchecked row.
- **SVM / LogReg** use **continuous confidence weights**, `BEST = mode "conf", gamma 1, floor 0.2`: unchecked weight = clip(P[y]/t_y, 0.2, 1).
  - This beat drop, relabel, flag-down-weighting and soft labels.
  - **Dropping rows always hurts.**
- **Trees (LGBM/XGB)** use `TREE = {"w_chk": 3, "mode": None}`: just **upweight checked rows ×3**.
  - Detector weights don't help trees; their row and column subsampling already averages out the noise.
  - ×2 / ×3 / ×5 / ×10 gave 0.849 / **0.857** / 0.854 / 0.853.
- **Self-training** with pseudo-labelled test clips was within noise (0.854–0.859 vs 0.857). Not used.

### 5.2 Features (cached in `features/`, about 1.6 GB; all hand-crafted with librosa)

- **`src/features.py` (885 features):** per-clip statistics of log-mel, MFCC+Δ+ΔΔ, spectral centroid/bandwidth/rolloff/flatness/contrast, ZCR, RMS, chroma and others (mean/std/min/max/percentiles/skew/kurtosis) + duration. Output: `{split}_stats.pkl`.
- **`src/features_extra.py` (461 features):** temporal structure. Output: `{split}_extra.pkl`.
  - log-mel percentiles, max and skew
  - modulation (|Δ log-mel| per band)
  - spectral flux
  - envelope shape (peak position, attack/decay, bursts, energy-level fractions)
  - Gain: +0.007 to +0.016 per member.
- **`src/features_harm.py` (139 features):** pitch and harmonic structure. Output: `{split}_harm.pkl`, plus h_-prefixed columns in the windows file `{split}_win3xh.pkl`.
  - autocorrelation periodicity with Boersma correction, f0 statistics and stability
  - harmonics 1–10 envelope, odd/even ratio, tristimulus
  - HPSS (harmonic/percussive separation) energies and MFCCs
  - per-frame spectral entropy, slope, skew, kurtosis and crest
  - tonnetz
  - Gain: +0.003 to +0.011 per member.
- **Feature set `statsxh`** = 885 + 461 + 139 = **1,485 columns** (`v3_ensemble.feature_sets`).
- **Not adopted:** bag-of-audio-words from a 512-word k-means codebook (`src/vocab.py`): 0.69 alone, no gain.

### 5.3 Window-level model (`src/windows.py`, `src/win_model.py`)

- Clips are cut into 3 s windows with 1.5 s hop (at most 10 windows). Each window inherits its clip's label and weight.
- Window weights: `w / n_win ** wpow`, with wpow = 1 and checked ×3.
- Clip prediction = mean of its windows' probabilities.
- **XGBoost on windows** was the best single model for a long time (0.865 extended → 0.876 + pitch → 0.886 with 24 copies, u 0.863). It adds diversity.
- LightGBM on windows was weaker (0.856) and was dropped.
- Only 3 s windows have been tried.

### 5.4 Augmenting the checked clips: the biggest single gain (`src/augment.py`, `src/aug_train.py`)

- **Transforms:** label-preserving copies of the 620 checked clips (pitch shift, time stretch, low/high/band-pass filters, synthetic reverb, white noise, random 1–4 s crops).
- **Rounds:** round 1 = 6 copies (prefix `aug`), round 2 = 8 (`aug2`), round 3 = 10 (`aug3`), giving **24 copies** in total (`R123`).
- **Features:** each copy goes through exactly the same clip and window feature code, written to `features/{prefix}_{meta.csv,stats,extra,harm,win3xh}.pkl`.
- **Weights:** a copy inherits its source clip's training weight (×3 for trees).
- **Results by number of copies** (wMAP, unweighted in brackets):

  | Copies | LGBM | XGB | win3 XGB | LogReg | SVM |
  |---|---|---|---|---|---|
  | 0 | 0.872 (0.788) | 0.872 (0.802) | 0.876 (0.816) | 0.851 | 0.847 |
  | 6 | 0.882 (0.825) | 0.880 (0.836) | 0.885 (0.844) | 0.866 | **0.866** |
  | 14 | 0.884 (0.852) | 0.884 (0.850) | | | |
  | **24** | **0.892 (0.859)** | **0.894 (0.859)** | **0.886 (0.863)** | 0.862 (0.825) | 0.873 (0.822) |
  | 36 (round 4, `aug4`) | 0.881 (0.857) | | | 0.861 | |

- **Where the gain lands:** almost entirely in the 7 small classes with 40 checked clips (+0.06 MAP@3 for 0 → 6 copies) and other small classes (+0.04). Large classes stay flat.
- **More copies stop helping beyond 24.**
- **SVM keeps 6 copies:** 24 copies help it alone but not in the ensemble (0.9076 vs 0.9094), and kernel-SVM cost grows quadratically with the number of rows.

### 5.5 Ensemble

- **Combination:** equal-weight **geometric mean** of probabilities (average of log p, + 1e-6). Weights tuned on the OOF overfit.
- **Diversity:** SVM and LogReg are weaker alone, but their correctness correlates only 0.58–0.66 with the trees', against 0.74–0.84 among the trees. Removing them hurts.
- **The window XGBoost also matters:** without it the ensemble drops to wMAP 0.9092 and unw+EM.5 0.8812, against 0.8849 with it.

### 5.6 EM test-prior adaptation (`src/prior_em.py`, Saerens et al. 2002)

- **Method:** π is estimated by EM on the test posteriors, then the posteriors are adjusted with `q ∝ p · (π/π_train)^β`.
  - π_train = **raw training class counts**. These worked better than the "effective" weighted prior.
- **β = 0.5 is the chosen strength.** Simulated on the OOF of the final ensemble:

  | β | No shift (weighted) | Train → balanced (unweighted) |
  |---|---|---|
  | 0 | 0.910 | 0.874 |
  | 0.25 | 0.908 | 0.883 |
  | **0.5** | 0.900 | **0.885** |
  | 1 | 0.892 | 0.877 |

- **Paired LB check:** β = 0.5 scored 0.886 and β = 1 scored 0.874 (sub-v07 vs sub-v08).
- **EM needs sharp, well-ranked probabilities.** Flat-probability members (ExtraTrees) spoil it.

## 6. Tried and rejected (don't repeat without a new angle)

| Idea | Result |
|---|---|
| 36 copies (round 4) | LGBM 0.881 ± 0.009 vs 0.892; LogReg flat |
| SVM with 24 copies | Better alone (0.873), but the ensemble drops 0.9094 → 0.9076; slow |
| Second window XGBoost (seed 1, colsample 0.3; `win3_xgb_xha3b`) | +0.0006 in the ensemble (noise) |
| Deeper/longer XGBoost (depth 6, lr 0.05, 900 trees) | 0.863 vs 0.865 |
| LDA (shrinkage) projection + kNN over trusted rows (`src/extra_members.LdaKnn`) | 0.768 alone; lowers the ensemble at every weight |
| ExtraTrees (`et_xha3`) | 0.802 alone; after EM 0.874 vs 0.888 (flat probabilities) |
| Nearest-neighbour look-up of near-duplicate clips | The ensemble already gets 95% of them right |
| **Test-time augmentation** (`src/tta.py`) | XGB 0.891 → 0.849. Only checked clips have copies, so models learn "augmented-sounding = checked-heavy class". Augmentation is **training-only**. |
| Bag-of-audio-words (512 k-means words) | 0.69 alone, no gain |
| Self-training on test pseudo-labels | Within noise |
| Dropping / relabelling flagged noisy rows | Always worse than weighting |
| OOF-tuned blend weights or stacking | Overfits 620 clips; equal geo mean is as good |
| EM with β = 1 | −0.012 on the LB vs β = 0.5 (paired) |
| Drop duration features (`_nd`: `duration`, `trimmed_duration`, `env_bursts`, `n_win`), 27 Nov | XGB 0.8825 vs 0.8937; SVM same; LogReg +0.003, neutral in the ensemble. Duration is informative: checked folds have test-like durations |
| Duration importance weights for unchecked clips (`_dw`, test/unchecked log-duration histogram ratio), 27 Nov | LogReg 0.8585 vs 0.8651 |
| CatBoost (`cat_xha3`, GPU, 1500 iters, depth 6), 27 Nov | 0.8741 alone (u 0.844); as 6th member +0.0019 w / −0.0005 unw+EM.5; replacing XGB is worse. About 50 min on the GPU |
| Global sharpness `p^s` before EM | Equivalent to changing β; no gain |
| Modulation / tempogram / CQT block (`src/features_mod.py`, 246 features, `_m`), 27 Nov | LGBM 0.8853 vs 0.8916, XGB 0.8896 vs 0.8937, SVM 0.8632 vs 0.8659, LogReg 0.8629 vs 0.8618. Swapping in `xgb_xha3_m` gave ensemble +0.0018 / +0.0043, the same size as swapping in a seed-1 retrain of an unchanged member (+0.0040), so it is noise |

## 7. Where the remaining error is (final V3 OOF on checked clips)

- **Top-1** 0.829, **true class in top 3** 92.6%.
- **Lost MAP@3 breakdown:** 7.4 points from clips whose true class isn't in the top 3 at all, 3.9 from rank-2 hits and 1.4 from rank-3 hits. So **recall into the top 3 matters more than re-ordering**.
- **Weakest classes:** C35, C39, C02, C34 and C03. 30 of 41 classes score above 0.85 (median 0.90).
- **Correlations:**
  - Per-class MAP vs class size: r = +0.44.
  - Per-class MAP vs detector disagreement (estimated label-noise level): r = −0.29.
- **By duration:** ≤ 1 s clips score 0.893, while > 16 s clips score 0.817. Long clips are the weak spot; their windows are capped at 10.
- **Trees make the same mistakes as each other.** New gains are more likely from a *different* model family or a *new information source* than from another tree variant.

## 8. Untried ideas, roughly by expected value per hour

Time left is short. Each member's CV + fit takes 10–50 min; see §9.

1. ~~CatBoost member~~ (tried 27 Nov, see §6).
   - Its ordered boosting and different regularisation may decorrelate from LGBM/XGB.
   - Use `task_type="GPU"` if the GPU is back; otherwise watch the threads.
   - Add a `CLIP` entry in `src/aug_train.py`. `M.fit` passes `sample_weight` directly.
2. **Augmenting unchecked clips of the small classes** (`python -m src.augment --prefix augu --unchecked-small 130 --augs round1`, then members `lgbm_xhau` / `win3_xgb_xhau` with `R1U`).
   - The code exists; it was never run to completion.
   - Risk: it amplifies wrong labels. Weight these copies with the confidence weights.
3. **Long-clip handling:** more or longer windows for clips > 16 s (raise `max_windows`, or add a 5–6 s window model as an extra member), since long clips are the weakest group.
4. **Per-member temperature** before the geometric mean (one scalar per member fitted on OOF log-loss; a low overfitting risk with only 5 parameters). Recheck EM β afterwards.
5. **Class-targeted augmentation:** more copies only for the weakest classes (C35, C39, C02, C34, C03) instead of uniform rounds.
6. **GMM supervectors / Fisher vectors** on the frame MFCCs (`features/{split}_frames.npz` exist), used by an SVM or LogReg member. This is a new information source. The other group's main branch used Fisher vectors + label propagation and reached 0.836 public on its own.
7. **Label propagation / kNN graph** over all train + test clips in a scaled feature space (an allowed noise method). It would only be worth adding as a member if it is decorrelated.

**Acceptance bar for any change:** ensemble wMAP ≥ 0.9097 **and** unw+EM.5 ≥ 0.8849, checked with `src/ens_eval.py`. Don't chase single public-LB numbers.

**Noise reference (27 Nov):** retraining one member with another seed changes the ensemble by up to ±0.004 on unw+EM.5. `src/ens_boot.py` (paired bootstrap over clips) reports "P = 0.97" for such a seed swap, because the bootstrap doesn't see training randomness. So a swap needs to beat **+0.005 on both scores** before it counts. Always compare against a seed-swap reference, for example `win3_xgb_xha3` → `win3_xgb_xha3b`.

## 9. How to evaluate an idea

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ps4
nvidia-smi -L                                  # GPU present? (XGB device is chosen at import)
# a new clip-level member: add an entry to CLIP (or WIN) in src/aug_train.py, then (capped unit, see §4):
python -m src.aug_train clip <name>            # 2x5 CV -> features/oof_<name>.npz, final fit -> features/v3_<name>.npz
python -m src.aug_train win  <name>            # window-level member
# compare ensembles (prints w / unw / unw+EM / unw+EM.5):
python -m src.ens_eval lgbm_xha3,xgb_xha3,svm_xha,logreg_xha3,win3_xgb_xha3 lgbm_xha3,xgb_xha3,svm_xha,logreg_xha3,win3_xgb_xha3,<name>
# write a submission from cached test probabilities:
python -c "from src.v3_ensemble import submit_v3; submit_v3([...], tag='<file_stem>', beta=0.5)"   # -> submissions/<file_stem>.csv
```

- **Approximate run times** (CV + fit, 16 cores + RTX 4060):

  | Member | Time |
  |---|---|
  | `lgbm_xha3` | 47 min |
  | `xgb_xha3` (GPU) | 12 min |
  | `win3_xgb_xha3` (GPU) | 30 min |
  | `svm_xha` (6 copies) | 9 min |
  | `svm_xha3` (24 copies) | 33 min |
  | `logreg_xha3` | 3 min |
  | Augmentation round extraction | 3–8 min (`--jobs` 12 vs 6) |
  | Full notebook with `RUN_CV=True` | 1 h 19 min (with cached features) |

- **Cached outputs** (all in `features/`, never committed):
  - `oof_<name>.npz` is saved right after CV, so an OOM in the final fit doesn't lose it.
  - `v3_<name>.npz` holds `oof`, `mask` and `test`.
  - Member naming: `x` = + extras, `h` = + harmonic, `a` = augmented copies; trailing `2` / `3` / `4` = rounds 1–2 / 1–3 / 1–4; `u` = unchecked-clip copies.
- **Determinism:** re-runs differ by up to ±0.003 per member, probably from multithreaded floating point. Compare ensembles from the same cached files.

## 10. Submitting (follow exactly)

1. Commit the code that produced the file.
2. Submit:
   ```bash
   kaggle competitions submit -c project4 -f submissions/<file>.csv -m "sub-vNN <what changed>; CV w <..> unw+EM.5 <..>"
   ```
3. Read the score: `kaggle competitions submissions -c project4 | head -5`.
4. Tag and log:
   - `git tag sub-vNN-YYYY-MM-DD <commit>` (date of the submission in IST; next is **sub-v11**).
   - Add a row to `SUBMISSIONS.md` and commit it.
5. **The final submission must be last.**
   - Unless a new model beats the acceptance bar in §8, the final file is `submissions/v3_final_notebook.csv`.
   - If the final model changes, update the notebook first (§11) so the notebook, the final CSV and the tag all match.

## 11. Deliverable upkeep: `notebooks/final_submission.ipynb`

- **Source of truth:** the notebook is generated from `tools/nb_sections/*.txt` (markdown/code cells separated by `%% md` / `%% code`) plus the `src/` modules listed in `tools/build_final_notebook.py` (`MODULES`; inlined, so it runs on Kaggle). Rebuild with `python tools/build_final_notebook.py`.
- **If V3 members or β change:**
  - Update `V3_SPEC` / `EM_BETA` in `tools/nb_sections/50_v3.txt`.
  - Update the tables and text in `50_v3.txt`, `60_analysis.txt` and `70_conclusion.txt`, and the V3 row in `00_intro.txt` and `README.md`.
  - Rebuild the notebook and re-execute it end to end (capped unit, `RUN_CV=True`, about 1.5 h).
  - Copy it to `kaggle_kernel/final_submission.ipynb` (gitignored).
  - Copy its `submission_v3.csv` to `submissions/` as the final file.
- **Every number in the markdown must come from the executed outputs.**

## 12. Repo map

| Path | What |
|---|---|
| `src/data.py` | Paths (`PS4_DATA`, `PS4_FEAT`, `PS4_JOBS` env vars), metadata, cached stats loader |
| `src/cv.py` | Checked-only folds, MAP@3, prior weights, submission writer |
| `src/features.py`, `features_extra.py`, `features_harm.py`, `windows.py` | Feature extraction (→ `features/`) |
| `src/noise.py`, `v2_noise.py` | Noise detector, cleaning/weighting configs, V2, `setup()` / `make_train_set()` used everywhere |
| `src/models.py` | Model factories (`lgbm`, `xgbc`, `svm`, `logreg`, `knn`), weighted `fit`, `full_proba` |
| `src/v3_ensemble.py` | Feature sets, first-stage members (`BASE`), `submit_v3()` |
| `src/win_model.py` | Window-level training and clip averaging |
| `src/augment.py`, `aug_train.py` | Augmentation rounds and members trained with copies (`CLIP` / `WIN` dicts) |
| `src/prior_em.py` | EM prior estimation and damped adjustment |
| `src/ens_eval.py` | Score any comma-separated set of cached members |
| `src/ens_boot.py` | Paired bootstrap of two ensembles (compare with a seed-swap reference, §8) |
| `src/features_mod.py` | Modulation / tempogram / CQT block (tested 27 Nov, not adopted) |
| `src/extra_members.py`, `tta.py`, `self_train.py`, `vocab.py`, `ablate_gbm.py` | Experiments (not in the final model) |
| `notebooks/01_eda.ipynb` | EDA |
| `notebooks/final_submission.ipynb` | The deliverable |
| `tools/` | Notebook builder and section texts |
| `SUBMISSIONS.md` | Submission log (must match the tags) |
| `README.md` | Results table, reproduce commands, running on another machine |
| `PLAN.md` | Original plan and constraints |
| `logs/` | Job scripts and logs (gitignored) |
