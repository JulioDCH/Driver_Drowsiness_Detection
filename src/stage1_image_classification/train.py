"""Train one Stage A experiment.

    python -m src.stage1_image_classification.train --config configs/stage1_mobilenetv2_eyes.json

Only the train and val splits are read here; test belongs to evaluate.py.
"""

import argparse
import json
import time
from pathlib import Path

from src.utils.config import load_config
from src.utils.reproducibility import environment, file_sha256, set_seed

from .dataset import TASKS, class_weights, load_split, make_dataset


def plot_history(history, head_epochs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, key in zip(axes, ("loss", "accuracy")):
        axis.plot(epochs, history[key], label="train")
        axis.plot(epochs, history[f"val_{key}"], label="val")
        axis.axvline(head_epochs + 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        axis.set_xlabel("epoch")
        axis.set_ylabel(key)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def train(config, models_dir="models", results_dir="results", root="."):
    set_seed(config["seed"])
    import keras

    from .models import build_model, unfreeze_top

    name, task = config["name"], config["task"]
    classes = TASKS[task]
    settings = config["training"]
    model_dir = Path(models_dir) / "stage1" / name
    result_dir = Path(results_dir) / "stage1" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.keras"

    splits_dir = Path(root) / config["splits_dir"]
    frames = {split: load_split(splits_dir, split, task) for split in ("train", "val")}
    datasets = {
        split: make_dataset(
            frame,
            config["image_size"],
            settings["batch_size"],
            root=root,
            shuffle=split == "train",
            seed=config["seed"],
        )
        for split, frame in frames.items()
    }
    weights = class_weights(
        frames["train"]["target"], len(classes), settings["class_weight_max_ratio"]
    )

    model, backbone = build_model(config, len(classes))
    started = time.perf_counter()
    history = {}

    def run_phase(phase):
        previous_best = min(history["val_loss"]) if history else None
        model.compile(
            optimizer=keras.optimizers.Adam(phase["learning_rate"]),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        result = model.fit(
            datasets["train"],
            validation_data=datasets["val"],
            epochs=phase["epochs"],
            class_weight=weights,
            verbose=2,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=settings["patience"], restore_best_weights=True
                ),
                # Shared threshold: fine-tuning only replaces a worse checkpoint.
                keras.callbacks.ModelCheckpoint(
                    str(model_path),
                    monitor="val_loss",
                    mode="min",
                    save_best_only=True,
                    initial_value_threshold=previous_best,
                ),
            ],
        ).history
        for key, values in result.items():
            history.setdefault(key, []).extend(float(value) for value in values)
        return len(result["loss"])

    head_epochs = run_phase(settings["head"])
    if settings["fine_tune"]["epochs"] > 0:
        unfreeze_top(backbone, settings["fine_tune"]["unfreeze_fraction"])
        run_phase(settings["fine_tune"])

    best = min(history["val_loss"])
    record = {
        "config": config,
        "classes": classes,
        "class_weights": weights,
        "train_images": len(frames["train"]),
        "val_images": len(frames["val"]),
        "split_sha256": {
            split: file_sha256(splits_dir / f"images_{split}.csv") for split in frames
        },
        "head_epochs": head_epochs,
        "total_epochs": len(history["loss"]),
        "best_epoch": history["val_loss"].index(best) + 1,
        "best_val_loss": best,
        "train_seconds": round(time.perf_counter() - started, 1),
        "parameters": int(model.count_params()),
        "environment": environment(),
        "history": history,
    }
    (result_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    plot_history(history, head_epochs, result_dir / "curves.png")
    print(f"{name}: best epoch {record['best_epoch']}, val_loss {best:.4f}")
    return record


def main():
    parser = argparse.ArgumentParser(description="Train a Stage A classifier.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    train(load_config(args.config), args.models_dir, args.results_dir)


if __name__ == "__main__":
    main()
