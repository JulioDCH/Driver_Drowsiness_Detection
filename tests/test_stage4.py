import numpy as np
import pandas as pd
import pytest

from src.stage2_temporal_analysis.dataset import fit_scaler, load_sequences, scale_sequences
from src.stage2_temporal_analysis.evaluate import binary_metrics, video_level_predictions
from src.utils.config import load_config


def write_sprint4_fixture(tmp_path):
    frames = []
    windows = []
    for split in ("train", "val", "test"):
        for video_index in range(2):
            path = f"video_{split}_{video_index}.mp4"
            for frame in range(30):
                frames.append({
                    "split": split,
                    "path": path,
                    "temporal_label": "Drowsy" if video_index == 0 else "Alert",
                    "frame": frame,
                    "ear": 0.18 if video_index == 0 else 0.28,
                    "left_ear": 0.18,
                    "right_ear": 0.18,
                    "mar": 0.70 if video_index == 0 else 0.40,
                    "pitch": float(frame),
                    "yaw": 1.0,
                    "roll": 2.0,
                })
            windows.append({
                "split": split,
                "path": path,
                "category": "Microsleep" if video_index == 0 else "Yawning",
                "temporal_label": "Drowsy" if video_index == 0 else "Alert",
                "start_frame": 0,
                "end_frame": 30,
                "perclos": 0.8 if video_index == 0 else 0.1,
            })
    pd.DataFrame(frames).to_csv(tmp_path / "frame_features.csv", index=False)
    pd.DataFrame(windows).to_csv(tmp_path / "window_features.csv", index=False)


def test_stage4_configs_inherit_base(tmp_path):
    config_names = [
        "stage4_cnn",
        "stage4_lstm",
        "stage4_bilstm",
        "stage4_cnn_transformer",
        "stage4_ablation_eyes",
        "stage4_ablation_eyes_mouth",
    ]
    for name in config_names:
        config = load_config(f"configs/{name}.json")
        assert config["sequence_length"] == 30
        assert config["seed"] == 42


def test_load_sequences_and_scaling(tmp_path):
    write_sprint4_fixture(tmp_path)
    x, y, paths = load_sequences(tmp_path, "train", "eyes_mouth_pose", True)
    assert x.shape == (2, 30, 8)
    assert y.tolist() == [1, 0]
    assert len(set(paths)) == 2
    mean, std = fit_scaler(x)
    scaled = scale_sequences(x, mean, std)
    assert scaled.shape == x.shape
    assert np.isfinite(scaled).all()


def test_video_level_validation_is_by_video():
    probabilities = np.asarray([0.9, 0.8, 0.2, 0.1])
    paths = np.asarray(["a", "a", "b", "b"])
    labels = np.asarray([1, 1, 0, 0])
    grouped_paths, true, pred, average = video_level_predictions(
        probabilities, paths, labels
    )
    assert grouped_paths.tolist() == ["a", "b"]
    assert true.tolist() == [1, 0]
    assert pred.tolist() == [1, 0]
    assert average.tolist()[0] == pytest.approx(0.85)
    assert average.tolist()[1] == pytest.approx(0.15)


def test_safety_metrics():
    metrics = binary_metrics([0, 0, 1, 1], [0, 1, 1, 0])
    assert metrics["fpr"] == 0.5
    assert metrics["fnr"] == 0.5
