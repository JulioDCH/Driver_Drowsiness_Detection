"""One-off test evaluation of a trained Stage 4 model.

    python -m src.stage2_temporal_analysis.evaluate --config configs/stage4_bilstm.json

The test report is written once; rerunning requires --force-test.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src.stage2_temporal_analysis.dataset import (
    build_sequences,
    feature_columns,
    load_videos,
    scale_sequences,
)
from src.stage2_temporal_analysis.metrics import binary_metrics, video_level_predictions
from src.utils.config import load_config

__all__ = ["binary_metrics", "video_level_predictions", "evaluate"]


def measure_latency(model, input_shape, repeats=200, warmup=20):
    """Median single-window forward pass in milliseconds."""
    import tensorflow as tf

    forward = tf.function(lambda batch: model(batch, training=False))
    batch = tf.zeros((1, *input_shape), tf.float32)
    times = []
    for step in range(warmup + repeats):
        started = time.perf_counter()
        forward(batch).numpy()
        if step >= warmup:
            times.append(time.perf_counter() - started)
    return float(np.median(times) * 1000)


def evaluate(config, models_dir="models", results_dir="results", force_test=False):
    import keras

    import src.stage2_temporal_analysis.models  # noqa: F401  (registers custom layers)

    name = config["name"]
    result_dir = Path(results_dir) / "stage4" / name
    report_path = result_dir / "test.json"
    if report_path.exists() and not force_test:
        raise SystemExit(f"{report_path} exists: test is reported once (use --force-test)")

    model_dir = Path(models_dir) / "stage4" / name
    model = keras.models.load_model(model_dir / "model.keras")
    scaler = np.load(model_dir / "scaler.npz")
    videos, windows = load_videos(config["features_dir"])
    x, y, paths = build_sequences(
        videos,
        windows[windows["split"] == "test"],
        feature_columns(config["ablation"], config["with_perclos"]),
        config["sequence_length"],
        config["ear_closed_threshold"],
    )
    probabilities = model.predict(
        scale_sequences(x, scaler["mean"], scaler["std"]), batch_size=1024, verbose=0
    ).ravel()
    video_paths, video_true, video_pred, video_prob = video_level_predictions(
        probabilities, paths, y
    )
    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "name": name,
        "architecture": config["architecture"],
        "ablation": config["ablation"],
        "with_perclos": config["with_perclos"],
        "split": "test",
        "video": binary_metrics(video_true, video_pred, video_prob),
        "window": binary_metrics(y, (probabilities >= 0.5).astype(int), probabilities),
        "latency_ms_per_window": measure_latency(model, x.shape[1:]),
        "model_size_kb": (model_dir / "model.keras").stat().st_size / 1e3,
        "parameters": int(model.count_params()),
        "videos": [
            {"path": str(p), "label": int(t), "prediction": int(d), "probability": float(s)}
            for p, t, d, s in zip(video_paths, video_true, video_pred, video_prob)
        ],
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"{name} [test]: video bal. acc. {report['video']['balanced_accuracy']:.3f}, "
        f"FNR {report['video']['fnr']:.3f}"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--force-test", action="store_true")
    args = parser.parse_args()
    evaluate(load_config(args.config), args.models_dir, args.results_dir, args.force_test)


if __name__ == "__main__":
    main()
