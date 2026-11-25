# Sprint 3 - Temporal Facial Features

## Temporal label decision

The NITYMED video categories do not contain an `Alert` folder. To obtain the
required two-way temporal label while keeping the warning categories distinct,
the Sprint 3 mapping is:

| NITYMED category | Temporal label |
|---|---|
| `Microsleep` | `Drowsy` |
| `Yawning` | `Alert` |

This is an **explicit baseline convention**, not an automatic ground-truth
annotation. `Yawning` is treated as an alert-state warning category rather than
as proof of a microsleep episode. It prevents the temporal binary task from
having a single observed class. The threshold baseline and every later temporal
model must use this mapping and the existing train/validation/test video splits.

The mapping can be revisited in Sprint 4 only if frame-level or interval-level
annotations become available.

## Features

The MediaPipe Face Landmarker returns 478 normalized facial landmarks. For
each detected frame, the pipeline calculates:

- left EAR and right EAR, with their mean;
- MAR;
- head pitch, yaw, and roll;
- PERCLOS for a 30-frame window;
- yawning frequency;
- longest eye-closure duration.

Per-window aggregates contain mean, standard deviation, minimum, and maximum
for EAR, MAR, pitch, yaw, and roll.

## Baseline

The Experiment 1 baseline predicts `Drowsy` when at least one of these
validation-selected rules is true:

- mean EAR is below its threshold;
- mean MAR is above its threshold;
- PERCLOS is above its threshold.

Thresholds are selected only on `val`. The `test` split is evaluated once and
is protected by `stage3_baseline_test.json` plus `--force-test`.

## Reproducibility

1. Download the model:
   `python scripts/download_landmarker.py`
2. Extract features:
   `python scripts/run_stage3.py`
3. Report the threshold baseline:
   `python scripts/report_stage3.py`

The feature run writes:

- `data/processed/features/frame_features.csv`
- `data/processed/features/window_features.csv`
- `data/processed/features/video_detection.csv`
- `data/processed/features/extraction_summary.json`

The baseline run writes:

- `results/stage3_baseline_metrics.csv`
- `results/stage3_baseline_test.json`
