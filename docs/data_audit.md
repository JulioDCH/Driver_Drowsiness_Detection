# Data Audit

Generated: 2026-11-25T12:36:05

## Stage A - Image classification

- Root: `data\raw\train`
- Readable images: 2900
- Corrupt images: 0

| Class | Images |
|---|---|
| Closed | 726 |
| no_yawn | 725 |
| Open | 726 |
| yawn | 723 |

### Image sizes

Distinct resolutions: 1040

| Class | Distinct | Most common | Min area | Max area |
|---|---|---|---|---|
| Closed | 589 | 342x300 | 77x54 | 1625x1625 |
| no_yawn | 1 | 640x480 | 640x480 | 640x480 |
| Open | 578 | 300x300 | 50x45 | 1514x1515 |
| yawn | 1 | 640x480 | 640x480 | 640x480 |

Top resolutions overall:

| Size | Count |
|---|---|
| 640x480 | 1448 |
| 300x300 | 14 |
| 342x300 | 9 |
| 390x300 | 7 |
| 370x300 | 7 |
| 314x300 | 6 |
| 322x300 | 6 |
| 400x300 | 6 |
| 323x300 | 6 |
| 300x306 | 6 |
| ... (1030 more) | |

### Duplicates

- Exact duplicate groups: 0 (0 redundant files)
- Similarity clusters (dHash Hamming <= 6 + NCC >= 0.98): 2223
- Multi-image clusters: 221
- Cross-class clusters (label conflicts / leakage risk): 8

| Classes | Files | Mean NCC | Paths |
|---|---|---|---|
| no_yawn+yawn | 6 | 0.9911 | no_yawn/1411.jpg<br>no_yawn/1412.jpg<br>no_yawn/1413.jpg<br>yawn/413.jpg<br>yawn/414.jpg<br>yawn/415.jpg |
| no_yawn+yawn | 13 | 0.9896 | no_yawn/542.jpg<br>no_yawn/543.jpg<br>no_yawn/546.jpg<br>no_yawn/547.jpg<br>no_yawn/548.jpg<br>no_yawn/551.jpg<br>no_yawn/552.jpg<br>no_yawn/555.jpg<br>yawn/221.jpg<br>yawn/222.jpg<br>yawn/223.jpg<br>yawn/224.jpg<br>yawn/225.jpg |
| no_yawn+yawn | 6 | 0.9833 | no_yawn/1627.jpg<br>no_yawn/1629.jpg<br>no_yawn/1630.jpg<br>no_yawn/1641.jpg<br>no_yawn/1642.jpg<br>yawn/482.jpg |
| no_yawn+yawn | 6 | 0.9816 | no_yawn/725.jpg<br>no_yawn/726.jpg<br>no_yawn/728.jpg<br>no_yawn/729.jpg<br>no_yawn/733.jpg<br>yawn/270.jpg |
| no_yawn+yawn | 15 | 0.9808 | no_yawn/217.jpg<br>no_yawn/218.jpg<br>no_yawn/219.jpg<br>no_yawn/221.jpg<br>no_yawn/223.jpg<br>no_yawn/224.jpg<br>no_yawn/226.jpg<br>no_yawn/229.jpg<br>no_yawn/231.jpg<br>no_yawn/233.jpg<br>no_yawn/234.jpg<br>no_yawn/235.jpg<br>yawn/136.jpg<br>yawn/137.jpg<br>yawn/138.jpg |
| no_yawn+yawn | 6 | 0.9778 | no_yawn/1851.jpg<br>no_yawn/1852.jpg<br>no_yawn/1859.jpg<br>yawn/517.jpg<br>yawn/518.jpg<br>yawn/519.jpg |
| no_yawn+yawn | 18 | 0.9764 | no_yawn/828.jpg<br>no_yawn/829.jpg<br>no_yawn/830.jpg<br>no_yawn/831.jpg<br>no_yawn/833.jpg<br>yawn/284.jpg<br>yawn/285.jpg<br>yawn/286.jpg<br>yawn/287.jpg<br>yawn/288.jpg<br>yawn/289.jpg<br>yawn/290.jpg<br>yawn/291.jpg<br>yawn/292.jpg<br>yawn/293.jpg<br>yawn/294.jpg<br>yawn/295.jpg<br>yawn/296.jpg |
| no_yawn+yawn | 3 | 0.9754 | no_yawn/932.jpg<br>no_yawn/933.jpg<br>yawn/314.jpg |

## Stage B - Temporal videos

- Root: `data\raw\nitymed\versions\1\DSM_Dataset-HDTV720`
- Videos found: 126
- Unreadable videos: 0
- Unique subject/video IDs: 126
- IDs appearing in multiple categories: 0

### Category distribution

| Category | Videos |
|---|---|
| Microsleep | 19 |
| Yawning | 107 |

### Category x gender

| Group | Videos |
|---|---|
| Microsleep/Female | 8 |
| Microsleep/Male | 11 |
| Yawning/Female | 59 |
| Yawning/Male | 48 |

### Technical metadata

| Property | Values |
|---|---|
| FPS | {25.0: 125, 24.0: 1} |
| Resolution | {'1280x720': 126} |
| Duration (s) | min 14.0, median 30.16, max 146.6, total 97.68 min |

## Findings

- Stage A provides only a `train` split; validation/test splits must be created manually.
- Image resolutions are heterogeneous; resize to 224x224 before training.
- Eye classes (Closed, Open) have 1167 distinct resolutions; mouth classes are a fixed 640x480.
- 8 cross-class clusters (73 files) mix `yawn` with `no_yawn`; they are kept together in the split builder to avoid leakage.
- No alert/normal class exists; the temporal label strategy must be defined explicitly.
- No subject ID overlap across categories; video-level splits are leakage-free.
