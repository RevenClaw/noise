# Individual contributions

Drafted from the git history on 27 Nov 2026 (`git shortlog -sn --all`). **Each member should check their row and
add anything not visible in the commits** (analysis, discussions, slides, experiments run on their own machine).

| Member | Git identity | Contributions (with commits / tags) |
|---|---|---|
| Shradul Sharma | `RevenClaw` (30 commits) | Data loading and checked-only CV with prior-weighted MAP@3 (`src/cv.py`); librosa feature extraction (base, temporal extras, 3 s windows, pitch/harmonic, modulation/CQT); V1 baseline; V2 noise detector and confidence-weighted SVM; V3 ensemble, window model, EM test-prior adaptation and its strength (β); augmentation of the checked clips; error analyses and EDA; final notebook; submissions sub-v01 … sub-v08, sub-v09b, sub-v10 |
| Aryav Jain | `Aryav Jain` (1 commit, branch `aryav/v5-blend`) | V5 blend: upgraded the V4 members to the latest augmented variants, blend search, EM β check and a self-training experiment with augmented copies (`experiments/`, commit `065c806`); submission sub-v09 (public 0.878) |
| _member 3_ | | _to be filled in_ |
| _member 4_ | | _to be filled in_ |

AI assistance: code and analysis were partly written with Claude Code (allowed by the PS4 rules: LLMs may write
code and suggest ideas, but never label recordings or produce predictions). Such commits carry a
`Co-Authored-By: Claude` line.
