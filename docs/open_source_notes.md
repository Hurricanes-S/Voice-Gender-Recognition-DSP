# Open-source notes

This repository keeps the core MATLAB source code and training script. The following files from the original experiment package are intentionally excluded:

- `*.asv`: MATLAB autosave files.
- `Copy_of_*`: duplicate/backup versions.
- `realtime_voice_gender_app.m`: legacy Python-bridge demo containing local user information and absolute Python paths.
- `gender_svm.mat`, `gender_svm_py.json`, `gender_svm_skl.joblib`: trained model artifacts derived from voice data.
- `data/`: raw voice recordings.

Before publishing new files, check for personal names, student IDs, local paths, and raw voice recordings.
