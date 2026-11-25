from pathlib import Path

import numpy as np
import pandas as pd


ABlations = {
    "eyes": ("ear", "left_ear", "right_ear"),
    "eyes_mouth": ("ear", "left_ear", "right_ear", "mar"),
    "eyes_mouth_pose": ("ear", "left_ear", "right_ear", "mar", "pitch", "yaw", "roll"),
}


def feature_columns(ablation="eyes_mouth_pose", with_perclos=False):
    if ablation not in ABlations:
        raise ValueError(f"Unknown ablation: {ablation}")
    columns = list(ABlations[ablation])
    if with_perclos:
        columns.append("perclos")
    return columns


def load_sequences(features_dir, split, ablation="eyes_mouth_pose", with_perclos=False,
                   sequence_length=30):
    features_dir = Path(features_dir)
    frame_path = features_dir / "frame_features.csv"
    window_path = features_dir / "window_features.csv"
    if not frame_path.exists():
        raise FileNotFoundError(
            f"{frame_path} not found. Run Sprint 3 extraction with "
            "`python scripts/run_stage3.py` before Sprint 4."
        )
    if not window_path.exists():
        raise FileNotFoundError(window_path)

    frames = pd.read_csv(frame_path)
    windows = pd.read_csv(window_path)
    frames = frames[frames["split"] == split]
    windows = windows[windows["split"] == split]
    columns = feature_columns(ablation, with_perclos)

    missing_frames = set(columns) - set(frames.columns)
    if with_perclos:
        missing_frames.discard("perclos")
    if missing_frames:
        raise ValueError(f"Missing frame feature columns: {sorted(missing_frames)}")

    sequences = []
    labels = []
    paths = []
    for row in windows.itertuples(index=False):
        path = str(row.path)
        subset = frames[
            (frames["path"].astype(str) == path)
            & (frames["frame"].astype(int) >= int(row.start_frame))
            & (frames["frame"].astype(int) < int(row.end_frame))
        ].sort_values("frame")
        values = subset.reindex(columns=columns).to_numpy(dtype=np.float32)

        perclos = getattr(row, "perclos", 0.0)
        if with_perclos:
            if len(values):
                values[:, -1] = float(perclos)
            else:
                values = np.zeros((0, len(columns)), dtype=np.float32)

        if len(values) == 0:
            continue
        if len(values) < sequence_length:
            pad = np.zeros((sequence_length - len(values), len(columns)), dtype=np.float32)
            values = np.vstack((values, pad))
        else:
            values = values[:sequence_length]

        sequences.append(values)
        labels.append(1 if str(row.temporal_label) == "Drowsy" else 0)
        paths.append(path)

    if not sequences:
        raise ValueError(f"No sequences with detected faces found for split '{split}'")
    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray(paths),
    )


def fit_scaler(train_sequences):
    flat = train_sequences.reshape(-1, train_sequences.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def scale_sequences(sequences, mean, std):
    return ((sequences - mean) / std).astype(np.float32)
