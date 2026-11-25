import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from src.stage2_temporal_analysis.dataset import load_sequences, scale_sequences


def binary_metrics(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_drowsy": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "tn_alert": int(tn),
            "fp_alert_as_drowsy": int(fp),
            "fn_drowsy_as_alert": int(fn),
            "tp_drowsy": int(tp),
        },
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fnr": float(fn / (fn + tp)) if fn + tp else 0.0,
    }


def video_level_predictions(probabilities, paths, y_true):
    frame = pd.DataFrame({
        "path": paths,
        "probability": probabilities,
        "label": y_true,
    })
    grouped = frame.groupby("path", sort=True).agg(
        probability=("probability", "mean"),
        label=("label", "first"),
    )
    predictions = (grouped["probability"].to_numpy() >= 0.5).astype(int)
    return grouped.index.to_numpy(), grouped["label"].to_numpy(), predictions, grouped["probability"].to_numpy()


def evaluate(config_path, split="val", force_test=False):
    from src.utils.config import load_config

    config = load_config(config_path)
    results_dir = Path(config["model_dir"]).parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    test_report = results_dir / f"{config['name']}_{split}.json"
    if split == "test" and test_report.exists() and not force_test:
        raise SystemExit(
            f"{test_report} already exists. The test split is reported once; "
            "use force_test=True for deliberate reruns."
        )

    x, y, paths = load_sequences(
        config["features_dir"],
        split,
        config["ablation"],
        config["with_perclos"],
        config["sequence_length"],
    )
    model_dir = Path(config["model_dir"])
    scaler = np.load(model_dir / f"{config['name']}_scaler.npz")
    x = scale_sequences(x, scaler["mean"], scaler["std"])

    try:
        from tensorflow import keras
    except Exception as exc:
        raise ImportError("TensorFlow/Keras is required to evaluate a trained temporal model") from exc
    model = keras.models.load_model(model_dir / f"{config['name']}.keras")
    probabilities = model.predict(x, batch_size=config["batch_size"], verbose=0).ravel()
    video_paths, video_true, video_pred, video_probabilities = video_level_predictions(
        probabilities, paths, y
    )
    metrics = binary_metrics(video_true, video_pred)

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "name": config["name"],
        "architecture": config["architecture"],
        "ablation": config["ablation"],
        "with_perclos": config["with_perclos"],
        "split": split,
        "validation_level": "video",
        "window_count": len(y),
        "video_count": len(video_paths),
        "metrics": metrics,
        "videos": [
            {
                "path": str(path),
                "probability": float(probability),
                "label": int(label),
                "prediction": int(prediction),
            }
            for path, probability, label, prediction in zip(
                video_paths, video_probabilities, video_true, video_pred
            )
        ],
    }
    test_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--force-test", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.config, args.split, args.force_test),
            indent=2,
        )
    )
