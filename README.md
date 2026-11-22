# Listening Past the Noise (ML Project, PS4)

Noisy-label audio classification with classical ML. Kaggle: https://www.kaggle.com/competitions/project4

## Setup
```bash
conda create -n ps4 python=3.11
conda activate ps4
pip install -r requirements.txt
kaggle competitions download -c project4 -p data && unzip -q data/project4.zip -d data
```

## Layout
- `src/features.py`: librosa feature extraction (clip statistics + frame matrices), cached to `features/`
- `src/cv.py`: checked-only cross-validation and MAP@3
- `notebooks/`: EDA and the final submission notebook
- `PLAN.md`: approach, `SUBMISSIONS.md`: submission log, `CONTRIBUTIONS.md`: who did what
