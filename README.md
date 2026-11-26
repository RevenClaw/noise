# Listening Past the Noise (ML Project, PS4)

Noisy-label audio classification with classical ML only (librosa features, LightGBM/XGBoost/SVM/LogReg, EM).
Kaggle: https://www.kaggle.com/competitions/project4

| Version | Model | Checked-CV wMAP@3 | Public LB |
|---|---|---|---|
| V1 | MFCC mean/std + LightGBM | 0.734 | 0.737 |
| V2 | 885 librosa features + RBF-SVM + confidence weights from an unchecked-only noise detector | 0.830 | 0.805 |
| V3 | 5-member geometric ensemble (clip LightGBM/XGBoost, 3 s window XGBoost, SVM, LogReg) on 1,485 features (spectral, temporal, pitch/harmonic), trained with 24 augmented copies of every checked clip, + damped EM test-prior adaptation (beta 0.5) | 0.909 | 0.885–0.886 |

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
python -m src.features_harm       # pitch / harmonic block (clips + windows)
python -m src.augment --prefix aug  --augs round1   # augmented copies of the checked clips
python -m src.augment --prefix aug2 --augs round2
python -m src.augment --prefix aug3 --augs round3
python -m src.aug_train clip lgbm_xha3 xgb_xha3 svm_xha logreg_xha3   # V3 members (CV + final fit)
python -m src.aug_train win win3_xgb_xha3
python -m src.ens_eval lgbm_xha3,xgb_xha3,svm_xha,logreg_xha3,win3_xgb_xha3   # ensemble CV
python -c "from src.v3_ensemble import submit_v3; submit_v3(['lgbm_xha3','xgb_xha3','svm_xha','logreg_xha3','win3_xgb_xha3'], tag='v3_final', beta=0.5)"
```
Or run the notebook end to end (`RUN_CV=True` locally takes about 3 h with a GPU; on Kaggle `RUN_CV=False` only fits the final models).

## Running on another machine
* Code: clone this repo (keeps the commit history and the `sub-vNN` tags). Data: `data/` as above (each person uses their own Kaggle token).
* `features/` is only a cache. Copy it to skip about 45 min of extraction and several hours of CV, or let the code rebuild it.
* 16 GB RAM is enough if heavy jobs run one at a time; set `PS4_JOBS=6` to limit parallel feature extraction. XGBoost uses CUDA when `nvidia-smi -L` lists a GPU, otherwise the CPU (much slower for the window model).
To regenerate the notebook after changing `src/` or the report text: `python tools/build_final_notebook.py`.

## Layout
- `src/features.py`, `src/features_extra.py`, `src/windows.py`: librosa feature extraction, cached to `features/`
- `src/cv.py`: checked-only CV, prior-weighted MAP@3, submission writer
- `src/noise.py`, `src/v2_noise.py`: noise detector, cleaning/weighting strategies, V2
- `src/v3_ensemble.py`, `src/win_model.py`, `src/prior_em.py`: V3 members, ensemble, EM test-prior adaptation
- `src/features_harm.py`, `src/augment.py`, `src/aug_train.py`: pitch/harmonic features, augmented checked clips, members trained with them
- `src/ens_eval.py`, `src/tta.py`, `src/extra_members.py`: ensemble scoring, test-time-augmentation check, extra model families (not adopted)
- `src/ablate_gbm.py`, `src/self_train.py`, `src/vocab.py`: experiments (ablation, self-training, bag-of-audio-words)
- `notebooks/01_eda.ipynb`: exploratory analysis; `notebooks/final_submission.ipynb`: final report notebook
- `tools/`: notebook builder and report sections
- `PLAN.md`: original plan; `SUBMISSIONS.md`: submission log; `CONTRIBUTIONS.md`: who did what
