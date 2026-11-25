# Data Splits

Generated: 2026-11-25T12:36:29

- Ratios train/val/test: {'train': 0.7, 'val': 0.15, 'test': 0.15}
- Seed: 42
- Near-duplicate rule: dHash Hamming <= 6 and NCC >= 0.98

## Stage A - Images

- Images: 2900
- Similarity clusters: 2223
- Multi-image clusters: 221
- Cross-class clusters: 8 (73 files)
- Largest cluster: 21
- Clusters spanning splits: 0

| Split | Closed | Open | no_yawn | yawn | Total |
|---|---|---|---|---|---|
| train | 508 | 508 | 507 | 506 | 2029 |
| val | 109 | 109 | 109 | 109 | 436 |
| test | 109 | 109 | 109 | 108 | 435 |

## Stage B - Videos

- Videos: 126
- Window: 30 frames, stride 15 frames
- Windows per split: {'train': 6409, 'val': 1701, 'test': 1479}

| Split | Group | Videos |
|---|---|---|
| train | Microsleep/Female | 6 |
| train | Microsleep/Male | 7 |
| train | Yawning/Female | 41 |
| train | Yawning/Male | 34 |
| val | Microsleep/Female | 1 |
| val | Microsleep/Male | 2 |
| val | Yawning/Female | 9 |
| val | Yawning/Male | 7 |
| test | Microsleep/Female | 1 |
| test | Microsleep/Male | 2 |
| test | Yawning/Female | 9 |
| test | Yawning/Male | 7 |

## Notes

- Stage A has no subject metadata, so leakage control is similarity-based only.
- Cross-class clusters are label conflicts in the source data and are kept within one split.
- Stage B splits are video-level, which prevents frame leakage across splits.
- Temporal labels remain the dataset categories; the Alert/Drowsy mapping is pending.
