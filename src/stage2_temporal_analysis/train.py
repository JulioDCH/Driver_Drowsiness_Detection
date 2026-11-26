"""Train and cross-validate one Stage 4 temporal configuration.

    python -m src.stage2_temporal_analysis.train --config configs/stage4_bilstm.json

Protocol (test is never read here):
1. Stratified k-fold over the train+val *videos*. Each fold model stops early on
   an inner subset of its own training videos and predicts the held-out videos.
   Out-of-fold predictions give the model-selection metrics (`cv.json`).
2. A final model is trained the same way on all train+val videos and saved for
   the one-off test evaluation in evaluate.py.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.stage2_temporal_analysis.dataset import (
    build_sequences,
    feature_columns,
    fit_scaler,
    load_videos,
    scale_sequences,
    video_folds,
)
from src.stage2_temporal_analysis.metrics import binary_metrics, video_level_predictions
from src.utils.config import load_config
from src.utils.reproducibility import environment, set_seed

DEV_SPLITS = ("train", "val")


def class_weights(labels):
    counts = np.bincount(labels, minlength=2)
    if counts.min() == 0:
        raise ValueError("Both classes are needed for training")
    return {index: len(labels) / (2.0 * count) for index, count in enumerate(counts)}


def select(data, videos):
    x, y, paths = data
    keep = np.isin(paths, videos)
    return x[keep], y[keep], paths[keep]


def fit_one(config, data, videos, seed):
    """Train on `videos`, early-stopping on a stratified subset of them."""
    import keras

    from src.stage2_temporal_analysis.models import build_model

    set_seed(seed)
    video_labels = pd.Series(data[1], index=data[2]).groupby(level=0).first().loc[videos]
    fit_videos, stop_videos = train_test_split(
        video_labels.index.to_numpy(),
        test_size=config["early_stopping_fraction"],
        stratify=video_labels.to_numpy(),
        random_state=seed,
    )
    x_fit, y_fit, _ = select(data, fit_videos)
    x_stop, y_stop, _ = select(data, stop_videos)
    mean, std = fit_scaler(x_fit)
    model = build_model(
        config["architecture"], x_fit.shape[1:], config["dropout"], config["learning_rate"]
    )
    history = model.fit(
        scale_sequences(x_fit, mean, std),
        y_fit,
        validation_data=(scale_sequences(x_stop, mean, std), y_stop),
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        class_weight=class_weights(y_fit),
        verbose=config.get("verbose", 0),
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=config["patience"], restore_best_weights=True
            )
        ],
    ).history
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    return model, mean, std, best_epoch, history


def summarize(y, probabilities, paths):
    windows = binary_metrics(y, (probabilities >= 0.5).astype(int), probabilities)
    video_paths, video_true, video_pred, video_prob = video_level_predictions(
        probabilities, paths, y
    )
    return {"video": binary_metrics(video_true, video_pred, video_prob), "window": windows}


def train(config, models_dir="models", results_dir="results"):
    name = config["name"]
    model_dir = Path(models_dir) / "stage4" / name
    result_dir = Path(results_dir) / "stage4" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    videos, windows = load_videos(config["features_dir"])
    columns = feature_columns(config["ablation"], config["with_perclos"])
    data = build_sequences(
        videos,
        windows[windows["split"].isin(DEV_SPLITS)],
        columns,
        config["sequence_length"],
        config["ear_closed_threshold"],
    )
    started = time.perf_counter()

    out_of_fold = np.full(len(data[1]), np.nan, dtype=np.float32)
    folds = []
    for index, (fold_train, fold_held) in enumerate(
        video_folds(data[2], data[1], config["folds"], config["seed"])
    ):
        model, mean, std, best_epoch, _ = fit_one(config, data, fold_train, config["seed"] + index)
        held = np.isin(data[2], fold_held)
        out_of_fold[held] = model.predict(
            scale_sequences(data[0][held], mean, std), batch_size=1024, verbose=0
        ).ravel()
        folds.append(
            {
                "fold": index,
                "held_out_videos": len(fold_held),
                "held_out_drowsy_videos": int(
                    pd.Series(data[1][held], index=data[2][held]).groupby(level=0).first().sum()
                ),
                "best_epoch": best_epoch,
                **summarize(data[1][held], out_of_fold[held], data[2][held]),
            }
        )
        print(f"{name} fold {index}: video bal. acc. {folds[-1]['video']['balanced_accuracy']:.3f}")

    cv = summarize(data[1], out_of_fold, data[2])
    pd.DataFrame({"path": data[2], "label": data[1], "probability": out_of_fold}).to_csv(
        result_dir / "cv_window_predictions.csv", index=False
    )

    model, mean, std, best_epoch, history = fit_one(
        config, data, np.unique(data[2]), config["seed"]
    )
    model.save(model_dir / "model.keras")
    np.savez(model_dir / "scaler.npz", mean=mean, std=std)

    record = {
        "name": name,
        "config": config,
        "features": columns,
        "protocol": f"{config['folds']}-fold stratified CV over train+val videos",
        "dev_windows": int(len(data[1])),
        "dev_videos": int(len(np.unique(data[2]))),
        "dev_drowsy_videos": int(
            pd.Series(data[1], index=data[2]).groupby(level=0).first().sum()
        ),
        "cv": cv,
        "folds": folds,
        "final_best_epoch": best_epoch,
        "final_history": {key: [float(v) for v in values] for key, values in history.items()},
        "parameters": int(model.count_params()),
        "train_seconds": round(time.perf_counter() - started, 1),
        "environment": environment(),
    }
    (result_dir / "cv.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(
        f"{name}: CV video bal. acc. {cv['video']['balanced_accuracy']:.3f}, "
        f"FNR {cv['video']['fnr']:.3f}, AUC {cv['video'].get('auc', float('nan')):.3f}"
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    train(load_config(args.config), args.models_dir, args.results_dir)


if __name__ == "__main__":
    main()
