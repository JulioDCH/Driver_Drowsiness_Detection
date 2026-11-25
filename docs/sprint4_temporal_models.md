# Sprint 4 - Temporal Models

## Scope

Sprint 4 consumes the 30-frame features produced in Sprint 3 and trains the
four planned temporal architectures:

- 1D-CNN;
- LSTM;
- BiLSTM;
- CNN-Transformer.

The code also contains feature and PERCLOS ablations.

## Feature groups

| Configuration | Features |
|---|---|
| Eyes | EAR, left EAR, right EAR |
| Eyes + mouth | Eyes plus MAR |
| Eyes + mouth + pose | Previous features plus pitch, yaw and roll |
| PERCLOS | Reuses the window PERCLOS value for every frame |

## Label and split rules

The temporal label is exactly the Sprint 3 mapping:

- `Microsleep` -> `Drowsy`;
- `Yawning` -> `Alert`.

Training, validation and test sequences come exclusively from the existing
video-level split files. Padding and scaling are fitted only from training
windows. Validation and test windows are never used to fit scaling.

Validation and test reporting are performed at video level. Window probabilities
belonging to the same video are averaged before applying the 0.5 threshold.

## Safety metrics

Every report contains:

- accuracy;
- balanced accuracy;
- Drowsy F1;
- false positive rate;
- false negative rate;
- confusion matrix.

FNR is especially important because a Drowsy state missed as Alert is
safety-critical.

## Commands

```powershell
python scripts/run_stage4.py train
python scripts/run_stage4.py val
python scripts/run_stage4.py test
python scripts/report_stage4.py
```

Test mode is protected: a second rerun requires `--force-test`.

## Execution requirement

The source features must exist at:

- `data/processed/features/frame_features.csv`
- `data/processed/features/window_features.csv`

If they are absent or incomplete, Stage 4 stops with an explicit error and
does not substitute synthetic or test labels.
