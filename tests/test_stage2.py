import numpy as np

from src.stage2_temporal_analysis.extract import TEMPORAL_LABELS, temporal_label
from src.stage2_temporal_analysis.features import (
    aggregate_window,
    eye_aspect_ratio,
    longest_true_run,
    mouth_aspect_ratio,
)
from scripts.report_stage3 import binary_metrics, predict


def test_temporal_label_mapping_is_explicit_and_complete():
    assert TEMPORAL_LABELS == {"Microsleep": "Drowsy", "Yawning": "Alert"}
    assert temporal_label("Microsleep") == "Drowsy"
    assert temporal_label("Yawning") == "Alert"


def test_eye_aspect_ratio_decreases_for_closed_eye():
    open_points = np.zeros((478, 3), dtype=np.float32)
    indices = (33, 160, 158, 133, 153, 144)
    open_points[list(indices)] = np.asarray([
        [0.0, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.1, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -0.1, 0.0],
        [0.0, -0.1, 0.0],
    ])
    open_ear = eye_aspect_ratio(open_points, indices)

    open_points[160, 1] = 0.01
    open_points[158, 1] = 0.01
    open_points[153, 1] = -0.01
    open_points[144, 1] = -0.01
    closed_ear = eye_aspect_ratio(open_points, indices)
    assert open_ear > closed_ear


def test_mar_increases_for_open_mouth():
    points = np.zeros((478, 3), dtype=np.float32)
    indices = (61, 81, 13, 311, 291, 405, 178, 14)
    values = np.asarray([
        [-1.0, 0.0, 0.0],
        [-0.5, 0.1, 0.0],
        [0.0, 0.2, 0.0],
        [0.5, 0.1, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, -0.1, 0.0],
        [0.0, -0.2, 0.0],
        [-0.5, -0.1, 0.0],
    ])
    points[list(indices)] = values
    closed_mar = mouth_aspect_ratio(points)
    points[13, 1] = 0.5
    points[14, 1] = -0.5
    open_mar = mouth_aspect_ratio(points)
    assert open_mar > closed_mar


def test_window_aggregate_reports_perclos_and_closure_duration():
    frames = [
        {"ear": 0.18, "mar": 0.40, "pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        {"ear": 0.19, "mar": 0.42, "pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        {"ear": 0.30, "mar": 0.43, "pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    ]
    aggregate = aggregate_window(frames, fps=25.0)
    assert aggregate["perclos"] == 2 / 3
    assert aggregate["eye_closure_duration"] == 2 / 25
    assert aggregate["detected_frames"] == 3


def test_longest_true_run():
    assert longest_true_run(np.asarray([True, True, False, True])) == 2


def test_binary_metrics_and_threshold_prediction():
    metrics = binary_metrics([0, 0, 1, 1], [0, 1, 1, 0])
    assert metrics["fpr"] == 0.5
    assert metrics["fnr"] == 0.5

    frame = __import__("pandas").DataFrame({
        "ear_mean": [0.18, 0.25],
        "mar_mean": [0.40, 0.70],
        "perclos": [0.80, 0.10],
    })
    prediction = predict(frame, ear_threshold=0.21, mar_threshold=0.60, perclos_threshold=0.50)
    assert prediction.tolist() == [1, 1]
