# Listening Past the Noise (ML Project, PS4)

Noisy-label audio classification with classical ML only (librosa features, LightGBM/XGBoost/SVM/LogReg, EM).
Kaggle: https://www.kaggle.com/competitions/project4

| Version | Model | Checked-CV wMAP@3 | Public LB |
|---|---|---|---|
| V1 | MFCC mean/std + LightGBM | 0.734 | 0.737 |
| V2 | 885 librosa features + RBF-SVM + confidence weights from an unchecked-only noise detector | 0.830 | 0.805 |
| V3 | 6-member geometric ensemble (clip + 3 s window GBMs, SVM, LogReg) on 1,346 features + EM test-prior adaptation | 0.881 | 0.857–0.860 |

The deliverable is **`notebooks/final_submission.ipynb`**. It is self-contained, produces `submission_v1/v2/v3.csv`, and holds the report: analyses, ablations, error analysis and limitations. All submissions are tagged `sub-vNN-YYYY-MM-DD` and logged in `SUBMISSIONS.md`.

## Setup
```bash
conda create -n ps4 python=3.11 && conda activate ps4
pip install -r requirements.txt
kaggle competitions download -c project4 -p data && unzip -q data/project4.zip -d data
```

## Reproduce
```bash
python -m src.features            # base features (+ frame matrices)
python -m src.features_extra      # temporal extras
python -m src.windows --win 3     # 3 s window features
python -m src.v1_baseline         # V1
python -m src.v2_noise --submit   # V2
python -m src.v3_ensemble base lgbm_x xgb_x svm_x logreg_x
python -m src.win_model base --win 3 --wpow 1.0 --model lgbm --extra
python -m src.win_model base --win 3 --wpow 1.0 --model xgb --extra
python -m src.v3_ensemble submit  # V3 (geometric mean + EM prior)
```
Or run the notebook end to end (`RUN_CV=True` locally takes about 1 h with a GPU; on Kaggle `RUN_CV=False` only fits the final models).
To regenerate the notebook after changing `src/` or the report text: `python tools/build_final_notebook.py`.

## Layout
- `src/features.py`, `src/features_extra.py`, `src/windows.py`: librosa feature extraction, cached to `features/`
- `src/cv.py`: checked-only CV, prior-weighted MAP@3, submission writer
- `src/noise.py`, `src/v2_noise.py`: noise detector, cleaning/weighting strategies, V2
- `src/v3_ensemble.py`, `src/win_model.py`, `src/prior_em.py`: V3 members, ensemble, EM test-prior adaptation
- `src/ablate_gbm.py`, `src/self_train.py`, `src/vocab.py`: experiments (ablation, self-training, bag-of-audio-words)
- `notebooks/01_eda.ipynb`: exploratory analysis; `notebooks/final_submission.ipynb`: final report notebook
- `tools/`: notebook builder and report sections
- `PLAN.md`: original plan; `SUBMISSIONS.md`: submission log; `CONTRIBUTIONS.md`: who did what
