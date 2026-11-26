"""Three-level demo on top of the Stage 4 temporal model."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.stage2_temporal_analysis.dataset import (
    MASK,
    build_sequences,
    feature_columns,
    load_videos,
    scale_sequences,
)

LEVELS = ("Normal", "Precaucion", "Peligro")
LEVEL_COLORS = {
    "Normal": (0, 180, 0),
    "Precaucion": (0, 200, 255),
    "Peligro": (0, 0, 220),
}
ROLLING_WINDOWS = 20
CAUTION_THRESHOLD = 0.25
DANGER_THRESHOLD = 0.50


def rolling_mean(values, window):
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    for index in range(len(values)):
        start = max(0, index - window + 1)
        result[index] = values[start : index + 1].mean()
    return result


def level_for(probability):
    if probability >= DANGER_THRESHOLD:
        return "Peligro"
    if probability >= CAUTION_THRESHOLD:
        return "Precaucion"
    return "Normal"


def usable_windows(videos, windows, video_path, sequence_length):
    rows = windows[windows["path"] == video_path].sort_values("start_frame")
    kept = []
    for row in rows.itertuples(index=False):
        video = videos.get(row.path)
        if video is None:
            continue
        chunk = video.iloc[int(row.start_frame) : int(row.end_frame)]
        if len(chunk) < sequence_length or chunk[MASK].sum() == 0:
            continue
        kept.append(row)
    return rows, kept


def predict_windows(video_path, config, features_dir, models_dir):
    import keras

    import src.stage2_temporal_analysis.models  # noqa: F401  (registers custom layers)

    videos, windows = load_videos(features_dir)
    if video_path not in windows["path"].to_numpy():
        raise SystemExit(f"No extracted features for {video_path}")

    columns = feature_columns(config["ablation"], config["with_perclos"])
    rows, kept = usable_windows(videos, windows, video_path, config["sequence_length"])

    sequences, _, _ = build_sequences(
        videos,
        rows,
        columns,
        config["sequence_length"],
        config["ear_closed_threshold"],
    )
    if len(sequences) != len(kept):
        raise RuntimeError(
            "Window selection mismatch between demo and Stage 4 preprocessing"
        )

    model_dir = Path(models_dir) / "stage4" / config["name"]
    model = keras.models.load_model(model_dir / "model.keras")
    scaler = np.load(model_dir / "scaler.npz")
    probabilities = model.predict(
        scale_sequences(sequences, scaler["mean"], scaler["std"]), verbose=0
    ).ravel()

    table = pd.DataFrame(
        {
            "start_frame": [int(row.start_frame) for row in kept],
            "end_frame": [int(row.end_frame) for row in kept],
            "probability": probabilities.astype(float),
        }
    )
    table["rolling_probability"] = rolling_mean(table["probability"], ROLLING_WINDOWS)
    table["level"] = [level_for(value) for value in table["rolling_probability"]]
    return table


def summarise(table):
    shares = table["level"].value_counts(normalize=True)
    return {
        "windows": int(len(table)),
        "mean_probability": float(table["probability"].mean()),
        "max_rolling_probability": float(table["rolling_probability"].max()),
        "final_level": str(table["level"].iloc[-1]),
        "level_share": {level: float(shares.get(level, 0.0)) for level in LEVELS},
    }


def annotate_video(video_path, table, output_path):
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise SystemExit(f"Could not create video writer at {output_path}")

    starts = table["start_frame"].to_numpy()
    probabilities = table["probability"].to_numpy()
    levels = table["level"].to_numpy()
    bar_height = max(int(height * 0.015), 8)
    index = 0
    frame_number = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        while index + 1 < len(starts) and starts[index + 1] <= frame_number:
            index += 1
        level = str(levels[index])
        color = LEVEL_COLORS[level]
        cv2.rectangle(frame, (0, 0), (width, bar_height), color, -1)
        cv2.rectangle(frame, (0, 0), (width - 1, height - 1), color, 4)
        text = f"{level}  p={probabilities[index]:.2f}"
        cv2.rectangle(frame, (10, height - 46), (10 + 300, height - 10), (0, 0, 0), -1)
        cv2.putText(
            frame,
            text,
            (20, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        frame_number += 1
    capture.release()
    writer.release()
    return output_path
