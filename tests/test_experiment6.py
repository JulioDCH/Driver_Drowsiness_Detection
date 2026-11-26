import numpy as np

from src.pipeline.cross_dataset import (
    best_threshold,
    detection_metrics,
    evaluate_signal,
    expand_box,
    roc_auc,
    sample_frames,
)


def test_sample_frames_uses_stride():
    assert sample_frames(100, 25) == [0, 25, 50, 75]


def test_sample_frames_caps_and_spreads():
    indices = sample_frames(1000, 1, max_frames=10)
    assert len(indices) == 10
    assert indices[0] == 0
    assert indices == sorted(indices)


def test_expand_box_clamps_to_frame():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    points = np.array([[0, 0, 0], [199, 99, 0]], dtype=np.float32)
    box = expand_box(frame, points, range(len(points)), margin=1.0)
    assert box.shape[0] == 100
    assert box.shape[1] == 200


def test_expand_box_returns_none_when_tiny():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    points = np.array([[50, 50, 0], [50.5, 50.5, 0]], dtype=np.float32)
    assert expand_box(frame, points, range(len(points)), margin=0.0) is None


def test_detection_metrics_counts():
    metrics = detection_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert metrics["n"] == 4
    assert metrics["fnr"] == 0.5
    assert metrics["fpr"] == 0.5
    assert metrics["balanced_accuracy"] == 0.5


def test_roc_auc_perfect_separation():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_best_threshold_separates():
    threshold, score = best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert 0.2 < threshold <= 0.8
    assert score == 1.0


def test_evaluate_signal_uses_train_threshold():
    videos = {
        "category": ["Microsleep", "Yawning", "Microsleep", "Yawning", "Microsleep", "Yawning"],
        "split": ["train", "train", "val", "val", "test", "test"],
        "p_closed": [0.9, 0.1, 0.8, 0.2, 0.7, 0.3],
    }
    import pandas as pd

    result = evaluate_signal(pd.DataFrame(videos), "p_closed", "Microsleep")
    assert result["positive_category"] == "Microsleep"
    assert result["all"]["balanced_accuracy"] == 1.0
    assert result["all"]["auc"] == 1.0
    assert result["train"]["fnr"] == 0.0
