import numpy as np
import pandas as pd
import pytest

from src.stage2_temporal_analysis.dataset import (
    fit_scaler,
    load_sequences,
    scale_sequences,
    video_folds,
)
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
        "stage4_ablation_eyes_perclos",
        "stage4_ablation_eyes_mouth_perclos",
        "stage4_ablation_no_perclos",
    ]
    for name in config_names:
        config = load_config(f"configs/{name}.json")
        assert config["sequence_length"] == 30
        assert config["seed"] == 42


def test_load_sequences_and_scaling(tmp_path):
    write_sprint4_fixture(tmp_path)
    x, y, paths = load_sequences(tmp_path, "train", "eyes_mouth_pose", True)
    assert x.shape == (2, 30, 9)  # 7 features + PERCLOS + face mask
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


def test_missing_frames_keep_time_alignment(tmp_path):
    write_sprint4_fixture(tmp_path)
    frames = pd.read_csv(tmp_path / "frame_features.csv")
    frames["face_detected"] = True
    gap = (frames["path"] == "video_train_0.mp4") & frames["frame"].isin([10, 11])
    frames.loc[gap, "face_detected"] = False
    frames.loc[gap, ["ear", "left_ear", "right_ear", "mar", "pitch", "yaw", "roll"]] = np.nan
    frames.to_csv(tmp_path / "frame_features.csv", index=False)

    x, _, paths = load_sequences(tmp_path, "train", "eyes_mouth_pose", False)
    sequence = x[list(paths).index("video_train_0.mp4")]
    pitch, mask = sequence[:, 4], sequence[:, -1]
    assert mask[10] == 0 and mask[11] == 0 and mask[12] == 1
    assert pitch.tolist() == pytest.approx(list(range(30)))  # gap interpolated, no shift


def test_scaler_ignores_mask_channel_and_undetected_frames():
    x = np.zeros((1, 4, 2), dtype=np.float32)
    x[0, :, 0] = [1.0, 3.0, 100.0, 100.0]
    x[0, :, 1] = [1.0, 1.0, 0.0, 0.0]
    mean, std = fit_scaler(x)
    assert mean.tolist() == pytest.approx([2.0, 0.0])
    assert std.tolist() == pytest.approx([1.0, 1.0])


def test_video_folds_are_stratified_and_disjoint():
    paths = np.repeat([f"v{i}" for i in range(20)], 3)
    labels = np.repeat([1] * 5 + [0] * 15, 3)
    folds = video_folds(paths, labels, 5, seed=0)
    held = [set(fold_held) for _, fold_held in folds]
    assert set().union(*held) == set(paths)
    assert sum(len(h) for h in held) == 20
    for train_videos, fold_held in folds:
        assert not set(train_videos) & set(fold_held)
        assert sum(int(v[1:]) < 5 for v in fold_held) == 1


def test_class_weights_balance_classes():
    from src.stage2_temporal_analysis.train import class_weights

    weights = class_weights(np.asarray([0, 0, 0, 1]))
    assert weights[0] * 3 == pytest.approx(weights[1] * 1)


@pytest.mark.parametrize("architecture", ["cnn", "lstm", "bilstm", "cnn_transformer"])
def test_models_build(architecture):
    from src.stage2_temporal_analysis.models import build_model

    model = build_model(architecture, (30, 9))
    assert model.output_shape == (None, 1)
