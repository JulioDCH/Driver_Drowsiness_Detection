"""Extract per-frame facial features from the NITYMED videos (Sprint 3).

    python -m src.stage2_temporal_analysis.extract --workers 6

Every frame of every split video is processed, including frames without a
detected face (features left empty, `face_detected` false), so later stages
can see the gaps instead of silently closing them.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.stage2_temporal_analysis.features import FRAME_FEATURES, aggregate_window

# NITYMED has no alert recordings: both categories are drowsiness events.
# The binary target is therefore "microsleep video" (1) vs "yawning video" (0).
# The historical names Drowsy/Alert are kept for compatibility with Sprint 3.
TEMPORAL_LABELS = {
    "Microsleep": "Drowsy",
    "Yawning": "Alert",
    # YawDD normal driving / talking (added for the awake class).
    "Awake": "Alert",
}
SPLITS = ("train", "val", "test")


def temporal_label(category):
    if category not in TEMPORAL_LABELS:
        raise ValueError(f"Unknown temporal category: {category}")
    return TEMPORAL_LABELS[category]


def process_video(task):
    """Run the landmarker over one whole video; returns a frame-level DataFrame."""
    import cv2

    os.environ.setdefault("GLOG_minloglevel", "2")
    from src.stage2_temporal_analysis.features import extract_frame_features
    from src.stage2_temporal_analysis.landmarks import FaceLandmarkDetector

    video_path, model_path = task["video_path"], task["model_path"]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    # Optional resampling (e.g. YawDD 30 fps -> 25 fps): keep the source frame
    # nearest to each target timestamp and renumber frames at the target rate.
    target = task.get("target_fps")
    step = fps / target if target and fps > target + 0.5 else 1.0
    out_fps = fps / step
    rows = []
    with FaceLandmarkDetector(model_path) as detector:
        frame_number = 0
        source_index = -1
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            source_index += 1
            if round(frame_number * step) != source_index:
                continue
            detection = detector.detect(frame, frame_number * 1000.0 / out_fps)
            row = {"frame": frame_number, "face_detected": detection is not None, "faces": 0}
            if detection is None:
                row.update({name: np.nan for name in FRAME_FEATURES})
            else:
                points, matrix, faces = detection
                row["faces"] = faces
                row.update(extract_frame_features(points, matrix))
            rows.append(row)
            frame_number += 1
    capture.release()
    frame = pd.DataFrame(rows)
    for key in ("category", "path", "split"):
        frame.insert(0, key, task[key])
    frame.insert(3, "temporal_label", temporal_label(task["category"]))
    frame.attrs["fps"] = out_fps
    return frame, out_fps


def window_rows(frames, windows, fps, ear_closed_threshold, mar_yawn_threshold):
    by_frame = frames.set_index("frame")
    rows = []
    for window in windows.itertuples(index=False):
        start, end = int(window.start_frame), int(window.end_frame)
        chunk = by_frame.loc[start : end - 1]
        detected = chunk[chunk["face_detected"]]
        requested = end - start
        row = {
            "split": frames["split"].iloc[0],
            "path": window.path,
            "category": window.category,
            "temporal_label": temporal_label(window.category),
            "start_frame": start,
            "end_frame": end,
            "requested_frames": requested,
            "available_frames": len(chunk),
            "detected_frames": len(detected),
            "face_detection_rate": len(detected) / requested,
        }
        if len(detected):
            aggregate = aggregate_window(
                detected[list(FRAME_FEATURES)].to_dict("records"),
                fps=fps,
                ear_closed_threshold=ear_closed_threshold,
                mar_yawn_threshold=mar_yawn_threshold,
            )
            aggregate.pop("detected_frames", None)
            row.update(aggregate)
        rows.append(row)
    return rows


def extract_features(
    root,
    model_path,
    windows_dir,
    output_dir,
    window_size=30,
    stride=15,
    ear_closed_threshold=0.21,
    mar_yawn_threshold=0.60,
    workers=4,
    windows_prefix="windows",
    target_fps=None,
):
    root = Path(root).resolve()
    windows_dir, output_dir = Path(windows_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    windows = []
    for split in SPLITS:
        path = windows_dir / f"{windows_prefix}_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        windows.append(pd.read_csv(path).assign(split=split))
    windows = pd.concat(windows, ignore_index=True)
    if windows.groupby("path")["split"].nunique().max() > 1:
        raise ValueError("A video appears in more than one split")

    videos = windows.drop_duplicates("path")[["split", "path", "category"]]
    tasks = [
        {
            "split": video.split,
            "path": video.path,
            "category": video.category,
            "video_path": root / video.path,
            "model_path": str(model_path),
            "target_fps": target_fps,
        }
        for video in videos.itertuples(index=False)
    ]

    frame_tables, all_windows, video_summary = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (task, (frames, fps)) in enumerate(
            zip(tasks, pool.map(process_video, tasks)), start=1
        ):
            video_windows = windows[windows["path"] == task["path"]]
            rows = window_rows(
                frames, video_windows, fps, ear_closed_threshold, mar_yawn_threshold
            )
            frame_tables.append(frames)
            all_windows.extend(rows)
            video_summary.append(
                {
                    "split": task["split"],
                    "path": task["path"],
                    "category": task["category"],
                    "temporal_label": temporal_label(task["category"]),
                    "fps": fps,
                    "frames": len(frames),
                    "face_detection_rate": float(frames["face_detected"].mean()),
                    "multi_face_frames": int((frames["faces"] > 1).sum()),
                    "total_windows": len(rows),
                    "windows_covered": sum(row["detected_frames"] > 0 for row in rows),
                }
            )
            print(
                f"[{done}/{len(tasks)}] {Path(task['path']).name}: "
                f"{video_summary[-1]['face_detection_rate']:.1%} faces",
                flush=True,
            )

    frame_frame = pd.concat(frame_tables, ignore_index=True)
    window_frame = pd.DataFrame(all_windows)
    video_frame = pd.DataFrame(video_summary)
    frame_frame.to_csv(output_dir / "frame_features.csv", index=False)
    window_frame.to_csv(output_dir / "window_features.csv", index=False)
    video_frame.to_csv(output_dir / "video_detection.csv", index=False)

    covered = int((window_frame["detected_frames"] > 0).sum())
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "label_mapping": TEMPORAL_LABELS,
        "window_size": window_size,
        "stride": stride,
        "ear_closed_threshold": ear_closed_threshold,
        "mar_yawn_threshold": mar_yawn_threshold,
        "videos": len(video_frame),
        "frames": len(frame_frame),
        "frame_detection_rate": float(frame_frame["face_detected"].mean()),
        "total_windows": len(window_frame),
        "windows_covered": covered,
        "window_coverage": covered / len(window_frame),
        "min_video_detection_rate": float(video_frame["face_detection_rate"].min()),
    }
    (output_dir / "extraction_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--model", default="models/face_landmarker.task")
    parser.add_argument("--windows-dir", default="data/processed/splits")
    parser.add_argument("--output-dir", default="data/processed/features")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--ear-threshold", type=float, default=0.21)
    parser.add_argument("--mar-threshold", type=float, default=0.60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--windows-prefix", default="windows")
    parser.add_argument("--target-fps", type=float, default=None)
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
        workers=args.workers,
        windows_prefix=args.windows_prefix,
        target_fps=args.target_fps,
    )
    print(json.dumps(result, indent=2))
