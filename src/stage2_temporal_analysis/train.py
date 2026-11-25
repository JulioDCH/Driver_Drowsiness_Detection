import argparse
import json
from pathlib import Path

import numpy as np

from src.stage2_temporal_analysis.dataset import fit_scaler, load_sequences, scale_sequences
from src.stage2_temporal_analysis.models import build_model
from src.utils.reproducibility import set_seed


def train(config_path):
    from src.utils.config import load_config

    config = load_config(config_path)
    set_seed(config.get("seed", 42))
    features_dir = config["features_dir"]
    ablation = config["ablation"]
    with_perclos = config["with_perclos"]

    x_train, y_train, _ = load_sequences(
        features_dir, "train", ablation, with_perclos, config["sequence_length"]
    )
    x_val, y_val, _ = load_sequences(
        features_dir, "val", ablation, with_perclos, config["sequence_length"]
    )
    mean, std = fit_scaler(x_train)
    x_train = scale_sequences(x_train, mean, std)
    x_val = scale_sequences(x_val, mean, std)

    model = build_model(
        config["architecture"],
        input_shape=x_train.shape[1:],
        dropout=config["dropout"],
    )
    model_dir = Path(config["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        import tensorflow as tf

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_auc",
                mode="max",
                patience=config["patience"],
                restore_best_weights=True,
            )
        ]
        history = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            callbacks=callbacks,
            verbose=config.get("verbose", 1),
        )
    except Exception as exc:
        raise RuntimeError("Temporal training failed") from exc

    model_path = model_dir / f"{config['name']}.keras"
    model.save(model_path)
    np.savez(
        model_dir / f"{config['name']}_scaler.npz",
        mean=mean,
        std=std,
    )
    report = {
        "name": config["name"],
        "architecture": config["architecture"],
        "ablation": ablation,
        "with_perclos": with_perclos,
        "sequence_length": config["sequence_length"],
        "seed": config.get("seed", 42),
        "model_path": str(model_path),
        "history": {key: [float(v) for v in values] for key, values in history.history.items()},
    }
    report_path = model_dir / f"{config['name']}_training.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(train(args.config), indent=2))
