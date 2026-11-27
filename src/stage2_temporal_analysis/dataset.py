"""Window sequences for the temporal models (Sprint 4).

Each video's frames are kept in time order. Frames without a detected face are
filled by linear interpolation within the video and flagged by an extra
`face_detected` channel, so a gap never shifts the rest of the window.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ABLATIONS = {
    "eyes": ("ear", "left_ear", "right_ear"),
    "eyes_mouth": ("ear", "left_ear", "right_ear", "mar"),
    "eyes_mouth_pose": ("ear", "left_ear", "right_ear", "mar", "pitch", "yaw", "roll"),
}
ABlations = ABLATIONS  # backwards-compatible alias
MASK = "face_detected"


def feature_columns(ablation="eyes_mouth_pose", with_perclos=False):
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {ablation}")
    columns = list(ABLATIONS[ablation])
    if with_perclos:
        columns.append("perclos")
    return columns + [MASK]


def _require(path):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run Sprint 3 extraction "
            "(`python scripts/run_stage3.py`) before Sprint 4."
        )
    return path


def load_videos(features_dir):
    """Per-video frame arrays: {path: DataFrame indexed by frame}, plus windows."""
    features_dir = Path(features_dir)
    frames = pd.read_csv(_require(features_dir / "frame_features.csv"))
    windows = pd.read_csv(_require(features_dir / "window_features.csv"))
    values = [name for name in ABLATIONS["eyes_mouth_pose"]]
    missing = set(values + ["frame", "path", "split"]) - set(frames.columns)
    if missing:
        raise ValueError(f"Missing frame feature columns: {sorted(missing)}")
    if MASK not in frames.columns:
        frames[MASK] = frames[values].notna().all(axis=1)

    videos = {}
    for path, frame in frames.groupby("path", sort=True):
        frame = frame.sort_values("frame").set_index("frame")
        full = frame.reindex(range(int(frame.index.max()) + 1))
        mask = full[MASK].fillna(False).astype(bool)
        filled = full[values].astype(float).interpolate(limit_direction="both")
        filled[MASK] = mask.astype(np.float32)
        videos[path] = filled
    return videos, windows


def build_sequences(videos, windows, columns, sequence_length=30, ear_closed_threshold=0.21,
                    with_starts=False):
    """Return X (n, sequence_length, features), y (1 = Drowsy) and video paths.

    With `with_starts`, also return each window's start frame.
    """
    sequences, labels, paths, starts = [], [], [], []
    for row in windows.itertuples(index=False):
        video = videos.get(row.path)
        if video is None:
            continue
        chunk = video.iloc[int(row.start_frame) : int(row.end_frame)]
        if len(chunk) < sequence_length or chunk[MASK].sum() == 0:
            continue
        chunk = chunk.iloc[:sequence_length].copy()
        if "perclos" in columns:
            detected = chunk[MASK] > 0
            closed = (chunk.loc[detected, "ear"] < ear_closed_threshold).mean()
            chunk["perclos"] = float(closed)
        sequences.append(chunk[columns].to_numpy(np.float32))
        labels.append(1 if str(row.temporal_label) == "Drowsy" else 0)
        paths.append(row.path)
        starts.append(int(row.start_frame))
    if not sequences:
        raise ValueError("No sequences with detected faces were found")
    result = np.stack(sequences), np.asarray(labels, np.int32), np.asarray(paths)
    return (*result, np.asarray(starts)) if with_starts else result


def load_sequences(features_dir, split, ablation="eyes_mouth_pose", with_perclos=False,
                   sequence_length=30, ear_closed_threshold=0.21):
    """Sequences for one split name or a list of split names."""
    splits = [split] if isinstance(split, str) else list(split)
    videos, windows = load_videos(features_dir)
    windows = windows[windows["split"].isin(splits)]
    return build_sequences(
        videos, windows, feature_columns(ablation, with_perclos), sequence_length,
        ear_closed_threshold,
    )


def video_folds(paths, labels, n_splits, seed):
    """Stratified folds over whole videos: list of (train_videos, held_out_videos)."""
    table = pd.DataFrame({"path": paths, "label": labels}).groupby("path")["label"].first()
    videos, video_labels = table.index.to_numpy(), table.to_numpy()
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [
        (videos[train], videos[held_out])
        for train, held_out in splitter.split(videos, video_labels)
    ]


def fit_scaler(train_sequences):
    """Mean/std per channel over detected frames; the mask channel is left as is."""
    flat = train_sequences.reshape(-1, train_sequences.shape[-1])
    detected = flat[:, -1] > 0
    source = flat[detected] if detected.any() else flat
    mean = source.mean(axis=0)
    std = source.std(axis=0)
    std[std < 1e-6] = 1.0
    mean[-1], std[-1] = 0.0, 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def scale_sequences(sequences, mean, std):
    return ((sequences - mean) / std).astype(np.float32)
