"""Evaluate a trained Stage A experiment.

    python -m src.stage1_image_classification.evaluate --config CONFIG --split val

Test is reported once: a second `--split test` run is refused unless --force is given.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.utils.config import load_config

from .dataset import TASKS, load_split, make_dataset
from .metrics import compute_metrics, restrict_to_pair


def plot_confusion(metrics, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    display = ConfusionMatrixDisplay(
        np.array(metrics["confusion_matrix"]), display_labels=metrics["classes"]
    )
    display.plot(cmap="Blues", colorbar=False)
    display.figure_.tight_layout()
    display.figure_.savefig(path, dpi=120)
    plt.close(display.figure_)


def measure_latency(model, image_size, repeats=50, warmup=10):
    """Median single-image forward-pass time in milliseconds (no image decoding)."""
    import tensorflow as tf

    forward = tf.function(lambda batch: model(batch, training=False))
    batch = tf.zeros((1, image_size, image_size, 3), tf.float32)
    times = []
    for step in range(warmup + repeats):
        started = time.perf_counter()
        forward(batch).numpy()
        if step >= warmup:
            times.append(time.perf_counter() - started)
    return float(np.median(times) * 1000)


def check_test_once(path, split, force):
    if split == "test" and path.exists() and not force:
        raise SystemExit(f"{path} exists: test is reported only once (use --force to override)")


def evaluate(config, split, models_dir="models", results_dir="results", root=".", force=False):
    name, task = config["name"], config["task"]
    result_dir = Path(results_dir) / "stage1" / name
    out_path = result_dir / f"metrics_{split}.json"
    check_test_once(out_path, split, force)

    import keras

    classes = TASKS[task]
    model_path = Path(models_dir) / "stage1" / name / "model.keras"
    model = keras.models.load_model(model_path)
    frame = load_split(Path(root) / config["splits_dir"], split, task)
    dataset = make_dataset(
        frame, config["image_size"], config["training"]["batch_size"], root=root
    )
    probabilities = model.predict(dataset, verbose=0)
    predictions = probabilities.argmax(axis=1)
    targets = frame["target"].to_numpy()

    metrics = compute_metrics(targets, predictions, classes)
    metrics.update(experiment=name, task=task, split=split)
    if task == "four_class":
        metrics["as_binary"] = {
            pair: compute_metrics(
                *restrict_to_pair(targets, predictions, classes, TASKS[pair]), TASKS[pair]
            )
            for pair in ("eyes", "mouth")
        }
    metrics["latency_ms"] = measure_latency(model, config["image_size"])
    metrics["model_size_mb"] = model_path.stat().st_size / 1e6

    result_dir.mkdir(parents=True, exist_ok=True)
    table = frame[["path", "label", "group_id"]].copy()
    table["predicted"] = [classes[index] for index in predictions]
    for index, class_name in enumerate(classes):
        table[f"p_{class_name}"] = probabilities[:, index]
    table.to_csv(result_dir / f"predictions_{split}.csv", index=False)
    plot_confusion(metrics, result_dir / f"confusion_{split}.png")
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"{name} [{split}]: accuracy {metrics['accuracy']:.4f}, "
        f"macro F1 {metrics['macro_f1']:.4f}"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate a Stage A classifier.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--force", action="store_true", help="overwrite an existing test report")
    args = parser.parse_args()
    evaluate(
        load_config(args.config), args.split, args.models_dir, args.results_dir, force=args.force
    )


if __name__ == "__main__":
    main()
