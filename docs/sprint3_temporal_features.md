# Sprint 3 - Temporal Facial Features

## Temporal label decision

NITYMED has no alert recordings: both of its categories are drowsiness events.
The binary target is therefore defined per video:

| NITYMED category | Code label | Meaning |
|---|---|---|
| `Microsleep` | `Drowsy` (1, positive) | video showing microsleep episodes |
| `Yawning` | `Alert` (0, negative) | video showing yawning episodes |

The names `Drowsy`/`Alert` are kept for code compatibility, but the task is
really **microsleep vs. yawning**. A model that scores well here recognises
the type of drowsiness event; it does not show that it can tell an alert
driver from a drowsy one. That question needs alert footage or interval-level
annotations, which NITYMED does not provide. Every window inherits its video's
label, including windows in which nothing happens.

## Feature extraction

`python scripts/run_stage3.py --workers 8` processes every frame of the 126
videos (about 15 minutes on 8 CPU processes) with the MediaPipe Face Landmarker
Tasks API.

- One landmarker per video, so tracking state never carries over between videos.
- Up to two faces are detected and the largest is kept: 13 videos show a
  passenger in some frames.
- Landmarks are converted to pixels before computing ratios. MediaPipe
  coordinates are normalised separately by width and height, which stretched
  vertical distances by 1280/720 = 1.78 and inflated EAR and MAR.
- Head pose comes from MediaPipe's facial transformation matrix. The previous
  `solvePnP` model produced a pitch that jumped between +180 and -180 degrees
  for a frontal face.
- MAR uses inner-lip pairs (82-87, 13-14, 312-317) over the mouth width
  (61-291).
- Frames without a face are kept as rows with `face_detected = False`.

Per frame: left/right/mean EAR, MAR, pitch, yaw, roll. Per 30-frame window
(stride 15, as in Sprint 1): mean, std, min and max of EAR, MAR and pose,
plus PERCLOS (share of frames with EAR < 0.21), yawn frequency, and longest
eye closure.

## Coverage

| Measure | Value |
|---|---|
| Frames | 146,484 |
| Frames with a face | 98.1% |
| Windows with at least one detected frame | 9,573 of 9,589 (99.8%) |
| Lowest video detection rate | 80.3% (`P1042776`, Yawning) |

The 16 windows without any detected face are excluded from the baseline and
the models. Per-video rates are in `data/processed/features/video_detection.csv`.

## Baseline (Experiment 1)

`python scripts/report_stage3.py`

- **Window rule:** a window is flagged when mean EAR < a, mean MAR > b, or
  PERCLOS > c. Each rule can also be switched off; on ties, the simpler rule
  wins. Switching rules off is needed because, with this label definition,
  a high MAR points to the negative class.
- **Video rule:** a video is predicted `Drowsy` when the share of flagged
  windows is >= d.
- **Selection:** the parameters maximise video balanced accuracy on train+val.
  They use the same 5 stratified video folds as Sprint 4, so the
  cross-validated numbers are directly comparable.
- **Test:** evaluated once; `results/stage3/baseline.json` blocks a rerun
  unless `--force-test` is given.

The final rule keeps only PERCLOS > 0.20 with a video fraction >= 0.30. Its
cross-validated balanced accuracy is 60.2% (8 of 16 microsleep videos
detected). See [stage4_results.md](stage4_results.md).

## Outputs

- `data/processed/features/frame_features.csv`, `window_features.csv`,
  `video_detection.csv`, `extraction_summary.json`
- `results/stage3/baseline.json`
