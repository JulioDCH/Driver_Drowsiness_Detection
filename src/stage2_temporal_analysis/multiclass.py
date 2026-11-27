"""Three-class temporal model: Awake / Yawning / Microsleep.

    python -m src.stage2_temporal_analysis.multiclass --config configs/threeclass_bilstm.json
    python -m src.stage2_temporal_analysis.multiclass --config ... --test     # once

NITYMED has no awake drivers, so the binary Sprint 4 model rates an alert
driver close to 0.5. This model adds YawDD (normal driving and talking ->
Awake, yawning -> Yawning) to NITYMED (Yawning, Microsleep).

Protocol, as in Sprint 4 but grouped by person:
- cross-validation over train+val videos with StratifiedGroupKFold, where a
  YawDD subject is one group (their normal, talking and yawning videos never
  straddle folds) and each NITYMED video is its own group (no subject IDs);
- early stopping on a group-disjoint subset of each fold's training videos;
- video decision = argmax of the mean window probabilities;
- final model retrained on all train+val; test evaluated once.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.stage2_temporal_analysis.dataset import (
    build_sequences,
    feature_columns,
    fit_scaler,
    load_videos,
    scale_sequences,
)
from src.utils.config import load_config
from src.utils.reproducibility import environment, set_seed

CLASSES = ("Awake", "Yawning", "Microsleep")
DEV_SPLITS = ("train", "val")


def subject_groups(splits_dir):
    """Map video path -> group id (person for YawDD, video for NITYMED)."""
    groups = {}
    for split in ("train", "val", "test"):
        for prefix, dataset in (("videos", "nitymed"), ("yawdd_videos", "yawdd")):
            path = Path(splits_dir) / f"{prefix}_{split}.csv"
            if path.exists():
                table = pd.read_csv(path)
                for row in table.itertuples(index=False):
                    groups[row.path] = f"{dataset}:{row.subject_id}"
    return groups


def load_data(config, splits):
    """Sequences from every source, with class labels, groups and dataset names."""
    groups = subject_groups(config["splits_dir"])
    columns = feature_columns(config["ablation"], config["with_perclos"])
    parts = []
    for dataset, features_dir in config["sources"].items():
        videos, windows = load_videos(features_dir)
        windows = windows[windows["split"].isin(splits)]
        x, _, paths, starts = build_sequences(
            videos, windows, columns, config["sequence_length"], config["ear_closed_threshold"],
            with_starts=True,
        )
        category = windows.drop_duplicates("path").set_index("path")["category"]
        labels = np.asarray([CLASSES.index(category[p]) for p in paths], dtype=np.int32)
        parts.append((x, labels, paths, np.full(len(paths), dataset), starts))
    x = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    paths = np.concatenate([p[2] for p in parts])
    datasets = np.concatenate([p[3] for p in parts])
    starts = np.concatenate([p[4] for p in parts])
    missing = sorted({p for p in paths if p not in groups})
    if missing:
        raise ValueError(f"No group for {len(missing)} videos, e.g. {missing[0]}")
    return {"x": x, "y": y, "paths": paths, "datasets": datasets, "starts": starts,
            "groups": np.asarray([groups[p] for p in paths]), "columns": columns}


def video_table(data, mask=None):
    mask = np.ones(len(data["y"]), bool) if mask is None else mask
    frame = pd.DataFrame({
        "path": data["paths"][mask], "label": data["y"][mask],
        "group": data["groups"][mask], "dataset": data["datasets"][mask],
    })
    return frame.groupby("path", sort=True).first()


def group_folds(videos, n_splits, seed):
    """Stratified, group-disjoint folds over a video table: (train, held_out) paths."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    index = videos.index.to_numpy()
    return [
        (index[train], index[held])
        for train, held in splitter.split(index, videos["label"], videos["group"])
    ]


def class_weights(labels):
    counts = np.bincount(labels, minlength=len(CLASSES))
    if counts.min() == 0:
        raise ValueError(f"Every class needs training windows, got {counts.tolist()}")
    return {i: len(labels) / (len(CLASSES) * c) for i, c in enumerate(counts)}


def fit_one(config, data, train_videos, seed):
    import keras

    from src.stage2_temporal_analysis.models import build_model

    set_seed(seed)
    table = video_table(data).loc[train_videos]
    fit_videos, stop_videos = group_folds(
        table, round(1 / config["early_stopping_fraction"]), seed
    )[0]
    fit = np.isin(data["paths"], fit_videos)
    stop = np.isin(data["paths"], stop_videos)
    mean, std = fit_scaler(data["x"][fit])
    model = build_model(config["architecture"], data["x"].shape[1:], config["dropout"],
                        config["learning_rate"], n_classes=len(CLASSES))
    history = model.fit(
        scale_sequences(data["x"][fit], mean, std), data["y"][fit],
        validation_data=(scale_sequences(data["x"][stop], mean, std), data["y"][stop]),
        epochs=config["epochs"], batch_size=config["batch_size"],
        class_weight=class_weights(data["y"][fit]), verbose=config.get("verbose", 0),
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config["patience"], restore_best_weights=True)],
    ).history
    return model, mean, std, int(np.argmin(history["val_loss"])) + 1


def video_predictions(data, probabilities, mask):
    frame = pd.DataFrame(probabilities[mask], columns=[f"p_{c}" for c in CLASSES])
    frame["path"] = data["paths"][mask]
    means = frame.groupby("path", sort=True).mean()
    table = video_table(data, mask).loc[means.index]
    table[[f"p_{c}" for c in CLASSES]] = means.to_numpy()
    table["prediction"] = means.to_numpy().argmax(axis=1)
    return table


def metrics(table):
    y, p = table["label"].to_numpy(), table["prediction"].to_numpy()
    labels = list(range(len(CLASSES)))
    matrix = confusion_matrix(y, p, labels=labels)
    recall = {c: (float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else None)
              for i, c in enumerate(CLASSES)}
    awake = y == 0
    return {
        "videos": int(len(y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "recall": recall,
        # Safety: an awake driver flagged as yawning/microsleep, a microsleep missed.
        "awake_false_alarm_rate": float((p[awake] != 0).mean()) if awake.any() else None,
        "microsleep_miss_rate": (1 - recall["Microsleep"]) if recall["Microsleep"] is not None else None,
        "confusion_matrix": matrix.tolist(),
    }


def report(table):
    out = {"all": metrics(table)}
    for dataset, part in table.groupby("dataset"):
        out[dataset] = metrics(part)
    return out


def train(config, models_dir="models", results_dir="results"):
    name = config["name"]
    model_dir = Path(models_dir) / "threeclass" / name
    result_dir = Path(results_dir) / "threeclass" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(config, DEV_SPLITS)
    started = time.perf_counter()

    out_of_fold = np.full((len(data["y"]), len(CLASSES)), np.nan, dtype=np.float32)
    folds = []
    for index, (fold_train, fold_held) in enumerate(
        group_folds(video_table(data), config["folds"], config["seed"])
    ):
        model, mean, std, best_epoch = fit_one(config, data, fold_train, config["seed"] + index)
        held = np.isin(data["paths"], fold_held)
        out_of_fold[held] = model.predict(
            scale_sequences(data["x"][held], mean, std), batch_size=1024, verbose=0)
        fold_report = report(video_predictions(data, out_of_fold, held))
        folds.append({"fold": index, "best_epoch": best_epoch, **fold_report})
        print(f"{name} fold {index}: bal. acc. {fold_report['all']['balanced_accuracy']:.3f}")

    cv_table = video_predictions(data, out_of_fold, np.ones(len(data["y"]), bool))
    cv_table.to_csv(result_dir / "cv_video_predictions.csv")
    windows = pd.DataFrame(out_of_fold, columns=[f"p_{c}" for c in CLASSES])
    windows.insert(0, "start_frame", data["starts"])
    windows.insert(0, "label", data["y"])
    windows.insert(0, "dataset", data["datasets"])
    windows.insert(0, "path", data["paths"])
    windows.to_csv(result_dir / "cv_window_predictions.csv", index=False)
    model, mean, std, best_epoch = fit_one(config, data, video_table(data).index.to_numpy(),
                                           config["seed"])
    model.save(model_dir / "model.keras")
    np.savez(model_dir / "scaler.npz", mean=mean, std=std)

    counts = video_table(data).groupby(["dataset", "label"]).size()
    record = {
        "name": name, "config": config, "classes": CLASSES, "features": data["columns"],
        "protocol": f"{config['folds']}-fold StratifiedGroupKFold over train+val videos "
                    "(group = YawDD subject or NITYMED video)",
        "dev_videos": {f"{d}/{CLASSES[l]}": int(n) for (d, l), n in counts.items()},
        "dev_windows": int(len(data["y"])),
        "cv": report(cv_table), "folds": folds, "final_best_epoch": best_epoch,
        "parameters": int(model.count_params()),
        "train_seconds": round(time.perf_counter() - started, 1),
        "environment": environment(),
    }
    (result_dir / "cv.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    cv = record["cv"]["all"]
    print(f"{name}: CV bal. acc. {cv['balanced_accuracy']:.3f}, recall {cv['recall']}, "
          f"awake false alarms {cv['awake_false_alarm_rate']:.3f}")
    return record


def evaluate_test(config, models_dir="models", results_dir="results", force=False):
    import keras

    import src.stage2_temporal_analysis.models  # noqa: F401

    name = config["name"]
    result_dir = Path(results_dir) / "threeclass" / name
    path = result_dir / "test.json"
    if path.exists() and not force:
        raise SystemExit(f"{path} exists: test is reported once (use --force-test)")
    model_dir = Path(models_dir) / "threeclass" / name
    model = keras.models.load_model(model_dir / "model.keras")
    scaler = np.load(model_dir / "scaler.npz")
    data = load_data(config, ("test",))
    probabilities = model.predict(scale_sequences(data["x"], scaler["mean"], scaler["std"]),
                                  batch_size=1024, verbose=0)
    table = video_predictions(data, probabilities, np.ones(len(data["y"]), bool))
    table.to_csv(result_dir / "test_video_predictions.csv")
    result = {"name": name, "split": "test", **report(table)}
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{name} [test]: bal. acc. {result['all']['balanced_accuracy']:.3f}, "
          f"recall {result['all']['recall']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--test", action="store_true", help="evaluate the final model on test once")
    parser.add_argument("--force-test", action="store_true")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.test:
        evaluate_test(config, args.models_dir, args.results_dir, args.force_test)
    else:
        train(config, args.models_dir, args.results_dir)


if __name__ == "__main__":
    main()
