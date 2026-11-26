"""Run Experiment 6: Stage A classifiers on NITYMED videos (cross-dataset)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.cross_dataset import (
    SPLITS,
    detection_metrics,
    evaluate_signal,
    process_video,
    roc_auc,
)


def load_videos(config, limit=None):
    tables = []
    for split in SPLITS:
        frame = pd.read_csv(Path(config["splits_dir"]) / f"videos_{split}.csv")
        frame["split"] = split
        tables.append(frame)
    videos = pd.concat(tables, ignore_index=True)
    if limit:
        videos = videos.groupby("split", group_keys=False, sort=False).head(limit)
    return videos.reset_index(drop=True)


def load_feature_frames(config):
    path = Path(config["features_dir"]) / "frame_features.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path, usecols=["path", "frame", "ear", "mar", "face_detected"])
    return frame[frame["face_detected"]].drop(columns="face_detected")


def frame_agreement(frame_predictions, feature_frames, config):
    if feature_frames is None:
        return None
    from sklearn.metrics import cohen_kappa_score

    joined = frame_predictions[frame_predictions["detected"]].merge(
        feature_frames, on=["path", "frame"], how="inner"
    )
    joined = joined.dropna(subset=["p_closed", "ear"])
    if joined.empty:
        return None
    closed_prediction = joined["p_closed"].to_numpy() >= 0.5
    closed_heuristic = joined["ear"].to_numpy() < config["ear_closed_threshold"]
    agreement = float(np.mean(closed_prediction == closed_heuristic))
    kappa = float(cohen_kappa_score(closed_prediction, closed_heuristic))
    correlation = float(np.corrcoef(joined["p_closed"], joined["ear"])[0, 1])
    return {
        "frames": int(len(joined)),
        "ear_closed_threshold": config["ear_closed_threshold"],
        "agreement": agreement,
        "cohen_kappa": kappa,
        "pearson_p_closed_vs_ear": correlation,
    }


def video_correlations(videos, config):
    result = {}
    for score_column, feature_column in (
        ("p_closed", "ear"),
        ("p_yawn_face", "mar"),
        ("p_yawn_frame", "mar"),
    ):
        mean_column = f"mean_{score_column}"
        feature_mean = f"mean_{feature_column}"
        if mean_column not in videos.columns or feature_mean not in videos.columns:
            continue
        subset = videos[[mean_column, feature_mean]].dropna()
        if len(subset) < 3:
            continue
        result[f"{mean_column}_vs_{feature_mean}"] = float(
            np.corrcoef(subset[mean_column], subset[feature_mean])[0, 1]
        )
    return result


def in_domain_reference(config, results_dir):
    reference = {}
    for task in ("eyes", "mouth"):
        name = config["reference_experiments"][task]
        path = Path(results_dir) / "stage1" / name / "metrics_test.json"
        if path.exists():
            metrics = json.loads(path.read_text(encoding="utf-8"))
            classes = metrics.get("classes") or []
            positive = classes[-1] if classes else None
            per_class = (metrics.get("per_class") or {}).get(positive, {})
            reference[task] = {
                "experiment": name,
                "accuracy": metrics.get("accuracy"),
                "balanced_accuracy": metrics.get("macro_recall"),
                "fnr": per_class.get("fnr"),
                "fpr": per_class.get("fpr"),
            }
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment6.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--limit", type=int, default=None, help="max videos per split")
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="rebuild the summary from results/experiment6/frame_predictions.csv",
    )
    parser.add_argument("--workers", type=int, default=1, help="reserved for future parallelism")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    root = Path.cwd()
    results_dir = Path(args.results_dir) / "experiment6"

    if args.from_cache:
        cache = results_dir / "frame_predictions.csv"
        if not cache.exists():
            raise SystemExit(f"No cached predictions at {cache}")
        frames = pd.read_csv(cache)
        print(f"Loaded {len(frames)} frames from {cache}")
    else:
        videos = load_videos(config, args.limit)
        if videos.empty:
            raise SystemExit("No videos found in the split CSVs")

        import keras

        eye_model = keras.models.load_model(config["models"]["eyes"])
        mouth_model = keras.models.load_model(config["models"]["mouth"])

        tables = []
        for index, row in enumerate(videos.itertuples(index=False), start=1):
            table = process_video(
                root / row.path,
                row.category,
                row.split,
                config,
                eye_model,
                mouth_model,
            )
            if table.empty:
                continue
            table["path"] = row.path
            tables.append(table)
            detected = int(table["detected"].sum())
            print(
                f"[{index}/{len(videos)}] {Path(row.path).name}: "
                f"{detected}/{len(table)} frames with face",
                flush=True,
            )
        frames = pd.concat(tables, ignore_index=True)

    detected = frames[frames["detected"]]
    grouped = detected.groupby(["path", "category", "split"])
    video_table = grouped.agg(
        detected_frames=("frame", "size"),
        mean_p_closed=("p_closed", "mean"),
        mean_p_yawn_face=("p_yawn_face", "mean"),
        mean_p_yawn_frame=("p_yawn_frame", "mean"),
        faces_multi=("faces", lambda values: int((values > 1).sum())),
    ).reset_index()
    sampled = frames.groupby(["path", "category", "split"]).size().rename("sampled_frames")
    video_table = video_table.merge(
        sampled.reset_index(), on=["path", "category", "split"], how="left"
    )
    video_table["detection_rate"] = (
        video_table["detected_frames"] / video_table["sampled_frames"]
    )

    feature_frames = load_feature_frames(config)
    merged_features = feature_frames.merge(
        detected[["path", "frame"]].drop_duplicates(), on=["path", "frame"], how="inner"
    ) if feature_frames is not None else None
    if merged_features is not None:
        feature_means = merged_features.groupby("path").agg(
            mean_ear=("ear", "mean"), mean_mar=("mar", "mean")
        )
        video_table = video_table.merge(feature_means, on="path", how="left")

    evaluation = {
        column: evaluate_signal(
            video_table, f"mean_{column}", config["positive_categories"][column]
        )
        for column in ("p_closed", "p_yawn_face", "p_yawn_frame")
    }
    summary = {
        "experiment": config["name"],
        "videos": int(len(video_table)),
        "sampled_frames": int(len(frames)),
        "frames_with_face": int(len(detected)),
        "frame_detection_rate": float(len(detected) / len(frames)) if len(frames) else 0.0,
        "classifier_image_size": config["classifier_image_size"],
        "frame_stride": config["frame_stride"],
        "max_frames_per_video": config.get("max_frames_per_video"),
        "evaluation": evaluation,
        "frame_agreement": frame_agreement(frames, feature_frames, config),
        "video_correlations": video_correlations(video_table, config),
        "in_domain_reference": in_domain_reference(config, args.results_dir),
        "splits": {split: int((video_table["split"] == split).sum()) for split in SPLITS},
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    frames.to_csv(results_dir / "frame_predictions.csv", index=False)
    video_table.to_csv(results_dir / "video_predictions.csv", index=False)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("videos", "sampled_frames", "frame_detection_rate")}, indent=2))
    print(f"Wrote {results_dir}")


if __name__ == "__main__":
    main()
