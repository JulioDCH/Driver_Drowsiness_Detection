import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd

from src.stage2_temporal_analysis.features import aggregate_window, extract_frame_features
from src.stage2_temporal_analysis.landmarks import FaceLandmarkDetector


TEMPORAL_LABELS = {
    "Microsleep": "Drowsy",
    "Yawning": "Alert",
}


def temporal_label(category):
    if category not in TEMPORAL_LABELS:
        raise ValueError(f"Unknown temporal category: {category}")
    return TEMPORAL_LABELS[category]


def extract_features(
    root,
    model_path,
    windows_dir,
    output_dir,
    window_size=30,
    stride=15,
    ear_closed_threshold=0.21,
    mar_yawn_threshold=0.60,
):
    root = Path(root).resolve()
    model_path = Path(model_path)
    windows_dir = Path(windows_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_rows = []
    window_rows = []
    video_stats = {}

    with FaceLandmarkDetector(model_path) as detector:
        for split in ("train", "val", "test"):
            window_path = windows_dir / f"windows_{split}.csv"
            if not window_path.exists():
                raise FileNotFoundError(window_path)
            windows = pd.read_csv(window_path)
            for video_relative in sorted(set(windows["path"].astype(str))):
                video_windows = windows[windows["path"].astype(str) == video_relative]
                video_path = root / video_relative
                category = str(video_windows.iloc[0]["category"])
                label = temporal_label(category)

                capture = cv2.VideoCapture(str(video_path))
                if not capture.isOpened():
                    raise RuntimeError(f"Could not open video: {video_path}")
                fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                last_needed = int(video_windows["end_frame"].max())
                frame_features = {}
                detected_count = 0

                for frame_number in range(min(frame_count, last_needed)):
                    ok, frame = capture.read()
                    if not ok:
                        break
                    timestamp_ms = int(round(frame_number * 1000.0 / fps))
                    landmarks = detector.detect(frame, timestamp_ms)
                    if landmarks is None:
                        continue
                    detected_count += 1
                    feature = extract_frame_features(
                        landmarks,
                        frame.shape[1],
                        frame.shape[0],
                    )
                    frame_features[frame_number] = feature
                    frame_rows.append(
                        {
                            "split": split,
                            "path": video_relative,
                            "category": category,
                            "temporal_label": label,
                            "frame": frame_number,
                            "face_detected": True,
                            **feature,
                        }
                    )
                capture.release()

                requested_frames = 0
                for _, window in video_windows.iterrows():
                    start = int(window["start_frame"])
                    end = int(window["end_frame"])
                    features = [
                        frame_features[index]
                        for index in range(start, end)
                        if index in frame_features
                    ]
                    detected = len(features)
                    if features:
                        aggregate = aggregate_window(
                            features,
                            fps=fps,
                            ear_closed_threshold=ear_closed_threshold,
                            mar_yawn_threshold=mar_yawn_threshold,
                        )
                    else:
                        aggregate = {}

                    window_rows.append(
                        {
                            "split": split,
                            "path": video_relative,
                            "category": category,
                            "temporal_label": label,
                            "start_frame": start,
                            "end_frame": end,
                            "requested_frames": end - start,
                            "detected_frames": detected,
                            "face_detection_rate": detected / (end - start),
                            **aggregate,
                        }
                    )
                    requested_frames += end - start

                stats = video_stats.setdefault(
                    video_relative,
                    {
                        "category": category,
                        "total_windows": 0,
                        "windows_covered": 0,
                        "detected_frames": 0,
                        "requested_frames": 0,
                    },
                )
                stats["total_windows"] += len(video_windows)
                stats["requested_frames"] += requested_frames
                stats["detected_frames"] += sum(
                    row["detected_frames"]
                    for row in window_rows
                    if row["path"] == video_relative
                ) - stats["detected_frames"]
                stats["windows_covered"] += sum(
                    1
                    for row in window_rows
                    if row["path"] == video_relative and row["detected_frames"] > 0
                ) - stats["windows_covered"]

    frame_frame = pd.DataFrame(frame_rows)
    window_frame = pd.DataFrame(window_rows)
    frame_output = output_dir / "frame_features.csv"
    window_output = output_dir / "window_features.csv"
    frame_frame.to_csv(frame_output, index=False)
    window_frame.to_csv(window_output, index=False)

    video_summary = []
    for path, stats in sorted(video_stats.items()):
        requested = stats["requested_frames"]
        video_summary.append(
            {
                "path": path,
                "category": stats["category"],
                "temporal_label": TEMPORAL_LABELS[stats["category"]],
                "total_windows": stats["total_windows"],
                "windows_covered": stats["windows_covered"],
                "face_detection_rate": stats["detected_frames"] / requested if requested else 0.0,
            }
        )

    total_windows = len(window_rows)
    covered_windows = sum(bool(row.get("detected_frames", 0)) for row in window_rows)
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "label_mapping": TEMPORAL_LABELS,
        "window_size": window_size,
        "stride": stride,
        "videos": len(video_summary),
        "total_windows": total_windows,
        "windows_covered": covered_windows,
        "window_coverage": covered_windows / total_windows if total_windows else 0.0,
        "frame_features": len(frame_rows),
        "video_summary": video_summary,
    }
    (output_dir / "extraction_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(video_summary).to_csv(output_dir / "video_detection.csv", index=False)
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--model", default="models/face_landmarker.task")
    parser.add_argument("--windows-dir", default="data/processed/splits")
    parser.add_argument("--output-dir", default="data/processed/features")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--ear-threshold", type=float, default=0.21)
    parser.add_argument("--mar-threshold", type=float, default=0.60)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = extract_features(
        root=args.root,
        model_path=args.model,
        windows_dir=args.windows_dir,
        output_dir=args.output_dir,
        window_size=args.window_size,
        stride=args.stride,
        ear_closed_threshold=args.ear_threshold,
        mar_yawn_threshold=args.mar_threshold,
    )
    print(json.dumps(result, indent=2))
