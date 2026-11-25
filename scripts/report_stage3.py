import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage2_temporal_analysis.extract import TEMPORAL_LABELS


def binary_metrics(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_drowsy": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": {"tn_alert": int(tn), "fp_alert_as_drowsy": int(fp),
                             "fn_drowsy_as_alert": int(fn), "tp_drowsy": int(tp)},
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fnr": float(fn / (fn + tp)) if fn + tp else 0.0,
    }


def predict(frame, ear_threshold, mar_threshold, perclos_threshold):
    return (
        (frame["ear_mean"].fillna(1.0) < ear_threshold)
        | (frame["mar_mean"].fillna(0.0) > mar_threshold)
        | (frame["perclos"].fillna(0.0) > perclos_threshold)
    ).astype(int)


def search_thresholds(validation):
    y_true = (validation["temporal_label"] == "Drowsy").astype(int).to_numpy()
    ear_values = np.unique(validation["ear_mean"].fillna(1.0).to_numpy())
    mar_values = np.unique(validation["mar_mean"].fillna(0.0).to_numpy())
    perclos_values = np.unique(validation["perclos"].fillna(0.0).to_numpy())
    ear_grid = np.unique(np.clip(np.linspace(0.14, 0.28, 29), ear_values.min(), ear_values.max()))
    mar_grid = np.unique(np.clip(np.linspace(0.30, 0.90, 31), mar_values.min(), mar_values.max()))
    perclos_grid = np.unique(np.clip(np.linspace(0.05, 0.80, 16), perclos_values.min(), perclos_values.max()))

    best = None
    for ear_threshold in ear_grid:
        for mar_threshold in mar_grid:
            for perclos_threshold in perclos_grid:
                y_pred = predict(validation, ear_threshold, mar_threshold, perclos_threshold).to_numpy()
                metrics = binary_metrics(y_true, y_pred)
                # Prioritize FNR because a missed drowsy event is safety-critical.
                key = (metrics["balanced_accuracy"], -metrics["fnr"], -metrics["fpr"])
                candidate = (key, ear_threshold, mar_threshold, perclos_threshold, metrics)
                if best is None or candidate[0] > best[0]:
                    best = candidate
    return {
        "ear_threshold": float(best[1]),
        "mar_threshold": float(best[2]),
        "perclos_threshold": float(best[3]),
        "metrics": best[4],
    }


def run(features_dir, results_dir, force_test=False):
    features_dir = Path(features_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(features_dir / "window_features.csv")
    required = {"temporal_label", "ear_mean", "mar_mean", "perclos"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing window feature columns: {sorted(missing)}")

    frame = frame.dropna(subset=["temporal_label"])
    validation = frame[frame["split"] == "val"].copy()
    test = frame[frame["split"] == "test"].copy()
    if validation.empty:
        raise ValueError("No validation windows available")
    if set(validation["temporal_label"]) != {"Alert", "Drowsy"}:
        raise ValueError(
            "Validation split must contain both Alert and Drowsy temporal labels. "
            f"Found: {sorted(set(validation['temporal_label']))}"
        )

    test_report = results_dir / "stage3_baseline_test.json"
    if test_report.exists() and not force_test:
        raise SystemExit(
            f"{test_report} already exists. The test split is reported once; "
            "use --force-test only for deliberate reruns."
        )

    threshold_result = search_thresholds(validation)
    y_test = (test["temporal_label"] == "Drowsy").astype(int).to_numpy()
    y_pred = predict(
        test,
        threshold_result["ear_threshold"],
        threshold_result["mar_threshold"],
        threshold_result["perclos_threshold"],
    ).to_numpy()
    test_metrics = binary_metrics(y_test, y_pred)

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "experiment": "1 - EAR/MAR/PERCLOS threshold baseline",
        "label_mapping": TEMPORAL_LABELS,
        "threshold_selection_split": "val",
        "threshold_selection_metrics": threshold_result["metrics"],
        "thresholds": {
            "ear_below": threshold_result["ear_threshold"],
            "mar_above": threshold_result["mar_threshold"],
            "perclos_above": threshold_result["perclos_threshold"],
        },
        "test_metrics": test_metrics,
        "test_windows": len(test),
    }
    test_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame([{
        "experiment": "EAR/MAR/PERCLOS baseline",
        "accuracy": test_metrics["accuracy"],
        "balanced_accuracy": test_metrics["balanced_accuracy"],
        "f1_drowsy": test_metrics["f1_drowsy"],
        "fpr": test_metrics["fpr"],
        "fnr": test_metrics["fnr"],
        "ear_threshold": threshold_result["ear_threshold"],
        "mar_threshold": threshold_result["mar_threshold"],
        "perclos_threshold": threshold_result["perclos_threshold"],
    }]).to_csv(results_dir / "stage3_baseline_metrics.csv", index=False)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", default="data/processed/features")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--force-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(run(args.features_dir, args.results_dir, args.force_test), indent=2))
