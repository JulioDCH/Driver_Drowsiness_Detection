# Sprint 4 - Temporal Models

Full tables: [stage4_results.md](stage4_results.md). Label definition and
features: [sprint3_temporal_features.md](sprint3_temporal_features.md).

## Sequences

- Each sample is one 30-frame window (stride 15) of per-frame features.
- Frames without a face are filled by linear interpolation within the video and
  flagged by an extra `face_detected` channel. The previous version dropped
  those frames and zero-padded at the end, which shifted the rest of the window.
- Optional PERCLOS channel: the window's PERCLOS repeated on every frame.
- Scaling statistics come only from detected frames of the training videos;
  the mask channel is not scaled.

## Protocol

The val and test splits hold only 3 microsleep videos each, so a single video
moves FNR by 33 points. Models are therefore compared with cross-validation:

1. **Cross-validation:** 5 stratified folds over the 107 train+val videos
   (16 microsleep). Each fold model stops early on 20% of its own training
   videos, never on the held-out fold.
2. **Video decision:** the mean of the window probabilities of each video,
   thresholded at 0.5.
3. **Class weights:** balanced, because microsleep videos are a minority.
4. **Final model:** retrained on all train+val videos with the same recipe.
5. **Test:** 19 videos, 3 of them microsleep, evaluated once. `test.json`
   blocks a rerun unless `--force-test` is given.

```
python scripts/run_stage4.py train   # CV + final model per config
python scripts/run_stage4.py test    # once
python scripts/report_stage4.py      # docs/stage4_results.md
```

Each configuration takes about 2 minutes on CPU. Results are reproducible:
two concurrent reruns of `stage4_cnn` matched the original run exactly.

## Tuning

There was one tuning round, decided on cross-validation only. With
lr 1e-3, dropout 0.2 and patience 6, most folds stopped at epoch 1-2.
Changing to lr 3e-4, dropout 0.3 and patience 10 raised AUC in 7 of 9
configurations (the other two fell by 0.001 and 0.013), with balanced accuracy
mixed within noise. The second
setting was adopted for every configuration. The first round is kept in
`results/stage4_tuning_v1/`.

## Findings (cross-validation, 16 microsleep / 91 yawning videos)

**Experiment 3 - feature groups (BiLSTM):**

| Features | Without PERCLOS | With PERCLOS |
|---|---|---|
| Eyes | 67.1% | 73.0% |
| Eyes + mouth | 94.1% | **95.2%** |
| Eyes + mouth + pose | 84.2% | 92.1% |

(Balanced accuracy.)

- **Mouth is the decisive feature.** This is expected: the negative class is
  "yawning videos", so the model largely learns to recognise yawns.
- **Head pose makes results worse** with and without PERCLOS. With roughly
  100 videos, three noisy extra channels seem to cost more than they add.

**Experiment 5 - PERCLOS:** it helped in all three feature groups (+1.1 to
+7.9 points), and most where eye features carry the load.

**Experiment 4 - architectures** (all features + PERCLOS):

| Architecture | Balanced accuracy | AUC |
|---|---|---|
| BiLSTM | 92.1% | 0.963 |
| 1D-CNN | 90.5% | 0.951 |
| CNN-Transformer | 91.6% | 0.930 |
| LSTM | 87.9% | 0.959 |

All four detect 13-14 of the 16 microsleep videos. These differences are
smaller than the effect of a single video and should not be read as a
ranking. The 1D-CNN is the cheapest: 4.5k parameters and 0.5 ms per window
on CPU.

**Baseline vs. models:** the threshold baseline reaches 60.2% balanced
accuracy (FNR 50%); every model that uses mouth features reaches 84-95%.

## Test (once, 3 microsleep videos)

- **Eyes + mouth (with or without PERCLOS):** classifies all 19 test videos
  correctly. The PERCLOS variant was the best configuration in
  cross-validation before test was run.
- **The four all-feature architectures:** each misses one of the 3 microsleep
  videos (FNR 33%).
- **Baseline:** catches the 3 microsleep videos but raises 6 false alarms out
  of 16.

With 3 positives, any of these numbers could change with one video. The
cross-validation table is the main evidence.

## Limitations

- **The task is microsleep vs. yawning,** not alert vs. drowsy (see Sprint 3).
  These models cannot be used as an alertness detector without alert data or
  interval annotations.
- **Possible subject overlap:** NITYMED file names are recording IDs, not
  driver IDs. The same driver probably appears in several videos, so folds and
  test may share people and the scores may be optimistic.
- **Coarse labels:** every window takes its video's label, even when nothing
  happens in that window.
- **PERCLOS horizon:** it is computed over 1.2 s, far shorter than the usual
  1-minute definition.
- **Single seed:** fold variance is reported in `cv.json`, but seed variance
  was not measured.
