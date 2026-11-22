# Listening Past the Noise: Project Plan

## 1. The problem in one paragraph
We get short, real-world mono WAV clips of everyday sounds. Each one belongs to one category (`C00`…`Cxx`). In `train.csv` every clip has a label, but only a few clips per class have `checked = 1`, meaning the label is verified as correct. Every class has the same number of checked clips. The rest are unchecked, and some unknown share of them are wrong. That share differs by class, and a wrong label is always another category from the same dataset. Every test label is checked. For each test clip we submit up to 3 category codes, and scoring is **MAP@3**: 1 point if the first guess is right, 1/2 for the second, 1/3 for the third. We should always submit 3 guesses.

## 2. Constraints that shape the solution
| Constraint | Consequence |
|---|---|
| No pre-trained models or embeddings (VGGish, PANNs, etc.), no deep nets, no PyTorch/TF | We engineer features by hand with **librosa** and use **classical models** |
| Allowed: LR, SVM, kNN, GMM/EM, HMM, k-means, PCA, trees, RF, XGB/LGBM/CatBoost, stacking | These make up our model zoo |
| Explicitly allowed noise methods: sample weighting, CV filtering/relabelling, EM over the true label, self-training, label propagation | These form the core of the "improvement" story |
| Libraries: numpy, pandas, scipy, sklearn, statsmodels, imblearn, xgboost, lightgbm, catboost, librosa, soundfile, joblib, matplotlib, seaborn | No other libraries without asking the TA |
| No labelling by ear, no external data, no LLM-made predictions | Listening is only for understanding the data |
| MLPs are **not** in the PS4 allowed list | We avoid MLPs unless the TA OKs them |

## 3. Course-level requirements
- Kaggle notebook mirrored in a GitHub repo, with the TA added as a collaborator.
- **Every Kaggle submission gets a git tag**, e.g. `sub-v03-2026-11-24`, and a line in `SUBMISSIONS.md`.
- The final notebook contains **3 model versions** that each produce a CSV, plus markdown that analyses the improvements and errors.
- Individual contributions are visible in commits and summarised in the report.
- **Kaggle deadline: 27 Nov 2026** (5 days from today). Presentation: 10 Dec.

## 4. Key insight: how we validate
Test labels are clean, so **we validate only on checked clips**. A score computed on noisy unchecked clips would reward fitting the noise.
- Run stratified K-fold over the *checked* set (e.g. 5 folds).
- In each fold, train on all unchecked clips plus the checked clips from the other folds, then score MAP@3 on the held-out checked clips.
- The checked set is small, so the score will be noisy. We repeat CV with several seeds and report mean ± std. That way we don't overfit the public leaderboard, which covers only 30% of test.

## 5. Pipeline

### 5.1 Audio preprocessing
- Load at the native sample rate and normalise peak/RMS.
- Trim leading and trailing silence (`librosa.effects.trim`), but keep the original duration as a feature.
- Handle very short clips by padding them and long clips by windowing (see 5.4).

### 5.2 Frame-level features, then clip-level statistics
- Log-mel spectrogram (~64–128 bands) and MFCC (20–40) with Δ and ΔΔ.
- Spectral centroid, bandwidth, rolloff, flatness, contrast, ZCR, RMS, chroma, and tonnetz.
- Per clip, compute mean, std, min, max, percentiles (10/50/90), skew, and kurtosis of each frame feature. Add duration and silence ratio.
- This gives roughly 500–1500 dimensions, which we standardise and optionally reduce with PCA.

### 5.3 Learned "audio vocabulary" features (unsupervised, so test audio can be used)
- **Bag-of-audio-words**: run k-means (K ≈ 256–1024) on frame MFCC+Δ vectors, then represent each clip as a TF-IDF histogram of codewords.
- **GMM supervectors / Fisher-vector-lite**: fit a universal background GMM on frames and represent each clip by its posterior-weighted mean offsets.
- Both capture the temporal texture that summary statistics lose.

### 5.4 Segment-level training (optional, V3)
- Cut long clips into overlapping ~1–2 s windows and train on the windows, each inheriting its clip's label.
- At test time, average the window probabilities. This adds data and handles the wide range of clip lengths.

### 5.5 Models
- **LightGBM / XGBoost / CatBoost** on the statistics features. These should be the strongest single models.
- **SVM (RBF)** and **logistic regression** on standardised features plus BoAW.
- **kNN** with cosine distance, which is cheap and helps in an ensemble.
- **Ensemble**: average calibrated probabilities with weights tuned on checked-CV, or stack them with LR.

### 5.6 Handling noisy labels (the heart of the project)
1. **Sample weighting**: checked clips get weight w > 1 and unchecked clips get weight 1. We tune w.
2. **Per-class noise estimation**: train on checked clips only, predict on unchecked clips, and estimate how often each class's unchecked label disagrees. That rate tells us how much to trust each class.
3. **Cross-validated filtering and relabelling** (confident learning): compute out-of-fold probabilities for every unchecked clip. If the given label's probability is far below the class threshold, either drop the clip or relabel it to the argmax when we are confident. Retrain on the cleaned set.
4. **Soft labels / EM over the true label**: treat the true label as latent and set the target to `α·onehot(given) + (1−α)·p_model`, with α per class from step 2. Iterate 2–3 rounds.
5. **Self-training on test** (allowed under partly labelled data): add high-confidence test predictions as pseudo-labels with low weight. We confirm with the TA first that using unlabelled test audio this way is fine.

### 5.7 Class imbalance
Category sizes vary a lot. We try class-balanced weights against no weighting and pick by checked-CV MAP@3. The test prior is unknown, so this is an empirical choice.

## 6. The three submission versions (the story for the report)
| Version | What's in it | Purpose |
|---|---|---|
| **V1 Baseline** | MFCC mean/std + LightGBM, trains on all labels as if they were clean | Reference point |
| **V2 Noise-aware** | Full feature set + checked-sample weighting + CV filtering/relabelling + tuned GBM | Shows the gain from features and from noise handling separately (ablation) |
| **V3 Best** | V2 + BoAW/GMM features + segment-level training + soft-label EM + SVM/LR/kNN/GBM ensemble + optional self-training | Leaderboard model |

Every step logs checked-CV MAP@3 together with the public LB score in `SUBMISSIONS.md`.

## 7. Analyses for the report
- EDA: class sizes, duration distribution per class, checked vs unchecked counts, example spectrograms.
- Estimated noise rate per class (from 5.6.2), as a bar chart.
- Confusion matrix on checked-CV, showing which classes get confused (for example, similar textures).
- Ablation table: features × noise method × model.
- Error analysis: performance against clip duration, against estimated class noise, and against class size.
- Feature importance from GBM.
- Limitations: very short clips, overlapping sounds, and classes with high noise.

## 8. Repository layout
```
ml_project/
├── PLAN.md
├── README.md
├── SUBMISSIONS.md          # tag | date | version | CV MAP@3 | public LB | notes
├── CONTRIBUTIONS.md
├── data/                   # gitignored (train.csv, test.csv, audio/)
├── features/               # gitignored cached .npy / .parquet
├── src/
│   ├── audio_features.py   # librosa feature extraction (parallel via joblib)
│   ├── vocab_features.py   # BoAW / GMM supervectors
│   ├── cv.py               # checked-only CV + MAP@3
│   ├── noise.py            # weighting, filtering, relabel, EM
│   └── models.py
├── notebooks/
│   ├── 01_eda.ipynb
│   └── final_submission.ipynb   # 3 models → 3 CSVs + analysis (the deliverable)
└── submissions/            # gitignored CSVs
```

## 9. Timeline (deadline 27 Nov)
| Day | Work |
|---|---|
| 22 Nov | Repo scaffolding, download data, EDA, feature extraction cached to disk, CV + MAP@3 harness, **submit V1** |
| 23 Nov | Full feature set, GBM tuning, checked weighting, noise estimation, **submit V2 drafts** |
| 24 Nov | CV filtering/relabelling, soft-label EM, BoAW/GMM features |
| 25 Nov | SVM/LR/kNN, ensemble/stacking, segment-level training |
| 26 Nov | Self-training, final ensemble, **lock V3** |
| 27 Nov | Clean final notebook, final submission and tag, buffer |
| → 10 Dec | Report markdown, figures, presentation |
