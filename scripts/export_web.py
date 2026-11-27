"""Export the data behind the web simulator (web/data.js).

    python scripts/export_web.py

Writes `window.APP_DATA` with:
- the three-class model's weights and scaler (Awake / Yawning / Microsleep), so the
  browser runs the real model;
- per-frame features of the *test* videos of NITYMED and YawDD (never seen in training);
- dataset, split and result figures read from the project's own files.
Also writes web/reference.json: Keras probabilities for checking the browser model
(`node web/verify.js`).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage2_temporal_analysis.dataset import (  # noqa: E402
    build_sequences,
    feature_columns,
    load_videos,
    scale_sequences,
)
from src.stage2_temporal_analysis.multiclass import CLASSES  # noqa: E402
from src.utils.config import load_config  # noqa: E402

FRAME_KEYS = ("ear", "left_ear", "right_ear", "mar")


def rounded(values, digits=6):
    return [None if pd.isna(value) else round(float(value), digits) for value in values]


def export_model(model, scaler, config, columns):
    bidirectional, dense_hidden, dense_out = (
        layer for layer in model.layers if layer.get_weights()
    )
    forward = bidirectional.forward_layer.get_weights()
    backward = bidirectional.backward_layer.get_weights()

    def tolist(array):
        return np.round(np.asarray(array, dtype=np.float64), 7).tolist()

    return {
        "name": config["name"],
        "classes": list(CLASSES),
        "architecture": "BiLSTM (32 unidades por dirección) + Dense(16) + Dense(3, softmax)",
        "features": columns,
        "sequence_length": config["sequence_length"],
        "stride": 15,
        "fps": 25,
        "ear_closed_threshold": config["ear_closed_threshold"],
        "mean": tolist(scaler["mean"]),
        "std": tolist(scaler["std"]),
        "forward": [tolist(w) for w in forward],
        "backward": [tolist(w) for w in backward],
        "dense_hidden": [tolist(w) for w in dense_hidden.get_weights()],
        "dense_out": [tolist(w) for w in dense_out.get_weights()],
        "parameters": int(model.count_params()),
    }


def export_videos(dataset, features_dir, splits_dir):
    """Per-frame features of the test videos of one source."""
    frames = pd.read_csv(Path(features_dir) / "frame_features.csv")
    frames = frames[frames["split"] == "test"]
    info = pd.read_csv(Path(features_dir) / "video_detection.csv").set_index("path")
    prefix = "videos" if dataset == "nitymed" else "yawdd_videos"
    meta = pd.read_csv(Path(splits_dir) / f"{prefix}_test.csv").set_index("path")
    videos = []
    for path, frame in frames.groupby("path", sort=True):
        frame = frame.sort_values("frame")
        row = meta.loc[path]
        videos.append(
            {
                "id": Path(path).stem.replace("_720", ""),
                "dataset": dataset,
                "path": path,
                "category": frame["category"].iloc[0],
                "state": row["state"] if "state" in meta.columns else frame["category"].iloc[0],
                "gender": "Mujer" if row["gender"] == "Female" else "Hombre",
                "frames": int(frame["frame"].max()) + 1,
                "face_detection_rate": round(float(info.loc[path, "face_detection_rate"]), 4),
                "detected": frame["face_detected"].astype(bool).astype(int).tolist(),
                **{key: rounded(frame[key]) for key in FRAME_KEYS},
            }
        )
    return videos


def split_figures(splits_dir):
    images = {
        split: pd.read_csv(splits_dir / f"images_{split}.csv")["label"].value_counts().to_dict()
        for split in ("train", "val", "test")
    }
    videos = {}
    windows = {}
    for split in ("train", "val", "test"):
        table = pd.read_csv(splits_dir / f"videos_{split}.csv")
        videos[split] = table["category"].value_counts().to_dict()
        windows[split] = int(len(pd.read_csv(splits_dir / f"windows_{split}.csv")))
    yawdd = {}
    for split in ("train", "val", "test"):
        table = pd.read_csv(splits_dir / f"yawdd_videos_{split}.csv")
        yawdd[split] = {
            **table["category"].value_counts().to_dict(),
            "subjects": int(table["subject_id"].nunique()),
            "windows": int(len(pd.read_csv(splits_dir / f"yawdd_windows_{split}.csv"))),
        }
    return {"images": images, "videos": videos, "windows": windows, "yawdd": yawdd}


def stage1_results(results_dir):
    rows = []
    for path in sorted((results_dir / "stage1").glob("*/metrics_test.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        task = metrics["task"]
        positive = {"eyes": "Closed", "mouth": "yawn"}.get(task)
        row = {
            "name": metrics["experiment"],
            "task": task,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "kappa": metrics["cohen_kappa"],
            "latency_ms": None,
            "fnr": metrics["per_class"][positive]["fnr"] if positive else None,
            "fpr": metrics["per_class"][positive]["fpr"] if positive else None,
        }
        val_path = path.with_name("metrics_val.json")
        if val_path.exists():
            val = json.loads(val_path.read_text(encoding="utf-8"))
            row["latency_ms"] = val["latency_ms"]
            row["size_mb"] = val["model_size_mb"]
        rows.append(row)
    return rows


def stage4_results(results_dir):
    rows = []
    baseline_path = results_dir / "stage3" / "baseline.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "name": "baseline",
                "model": "Umbrales",
                "features": "EAR / MAR / PERCLOS",
                "cv": baseline["cv"]["video"],
                "test": baseline["test"]["video"],
            }
        )
    for path in sorted((results_dir / "stage4").glob("*/cv.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        test_path = path.with_name("test.json")
        test = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else None
        config = run["config"]
        rows.append(
            {
                "name": run["name"],
                "model": config["architecture"],
                "features": config["ablation"] + (" + perclos" if config["with_perclos"] else ""),
                "cv": run["cv"]["video"],
                "test": test["video"] if test else None,
                "parameters": run["parameters"],
                "latency_ms": test["latency_ms_per_window"] if test else None,
            }
        )
    for row in rows:
        for key in ("cv", "test"):
            if row[key]:
                row[key] = {
                    k: row[key][k]
                    for k in ("balanced_accuracy", "fnr", "fpr", "auc", "confusion_matrix")
                    if k in row[key]
                }
    return rows


def threeclass_results(results_dir, name):
    folder = results_dir / "threeclass" / name
    out = {}
    for key, file in (("cv", "cv.json"), ("test", "test.json")):
        path = folder / file
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            report = report["cv"] if key == "cv" else report
            out[key] = {k: report[k] for k in ("all", "nitymed", "yawdd") if k in report}
    return out


def reference_probabilities(model, scaler, config, columns):
    """Keras class probabilities per window of every exported test video."""
    reference = {}
    for features_dir in config["sources"].values():
        videos, windows = load_videos(features_dir)
        test = windows[windows["split"] == "test"]
        for path, rows in test.groupby("path", sort=True):
            x, _, _ = build_sequences(
                videos, rows.sort_values("start_frame"), columns,
                config["sequence_length"], config["ear_closed_threshold"],
            )
            probabilities = model.predict(
                scale_sequences(x, scaler["mean"], scaler["std"]), verbose=0
            )
            reference[Path(path).stem.replace("_720", "")] = probabilities.tolist()
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/threeclass_bilstm.json")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--splits-dir", default="data/processed/splits")
    parser.add_argument("--out-dir", default="web")
    args = parser.parse_args()

    import keras

    import src.stage2_temporal_analysis.models  # noqa: F401  (registers custom layers)

    config = load_config(args.config)
    if config["architecture"] != "bilstm":
        raise SystemExit("The browser model implements the BiLSTM architecture only")
    columns = feature_columns(config["ablation"], config["with_perclos"])
    model_dir = Path(args.models_dir) / "threeclass" / config["name"]
    model = keras.models.load_model(model_dir / "model.keras")
    scaler = np.load(model_dir / "scaler.npz")
    results_dir = Path(args.results_dir)
    keys = ("videos", "frames", "frame_detection_rate", "total_windows", "windows_covered",
            "min_video_detection_rate")
    extraction = {}
    videos = []
    for dataset, features_dir in config["sources"].items():
        summary = json.loads((Path(features_dir) / "extraction_summary.json").read_text(encoding="utf-8"))
        extraction[dataset] = {key: summary[key] for key in keys}
        videos += export_videos(dataset, features_dir, args.splits_dir)
    data = {
        "model": export_model(model, scaler, config, columns),
        "videos": videos,
        "splits": split_figures(Path(args.splits_dir)),
        "extraction": extraction,
        "stage1": stage1_results(results_dir),
        "stage4": stage4_results(results_dir),
        "threeclass": threeclass_results(results_dir, config["name"]),
        "levels": {
            "rolling_windows": 20,
            "caution": 0.25,
            "danger": 0.5,
            # Evidence rule, same values as src/pipeline/alert_levels.GATE: each level needs
            # its own evidence in the last 60 s (see docs/threeclass_awake.md). Chosen on
            # train+val only, never on test.
            "gate": {
                "lookback_s": 60,
                "ear_closed": 0.18,
                "closure_s": 0.5,
                "perclos": 0.10,
                "perclos_min_s": 10,
                "yawn_mar": 0.5,
                "yawn_s": 1.0,
            },
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (out_dir / "data.js").write_text(
        "// Generado por scripts/export_web.py; no editar.\nwindow.APP_DATA = " + payload + ";\n",
        encoding="utf-8",
    )
    reference = reference_probabilities(model, scaler, config, columns)
    (out_dir / "reference.json").write_text(json.dumps(reference), encoding="utf-8")
    print(f"Wrote {out_dir / 'data.js'} ({len(payload) / 1e6:.2f} MB) and reference.json")


if __name__ == "__main__":
    main()
