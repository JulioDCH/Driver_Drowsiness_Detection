import numpy as np
import pandas as pd
import pytest

from scripts.build_yawdd_splits import assign_subjects, parse
from src.stage2_temporal_analysis.multiclass import class_weights, group_folds, metrics


def test_yawdd_file_names_map_to_classes():
    from pathlib import Path

    assert parse(Path("12-FemaleNoGlasses-Normal.avi"))["category"] == "Awake"
    assert parse(Path("12-FemaleNoGlasses-Talking.avi"))["category"] == "Awake"
    info = parse(Path("13-MaleNoGlasses -Yawning.avi"))
    assert info["category"] == "Yawning" and info["subject_id"] == "13-Male"
    assert parse(Path("19-FemaleNoGlasses-Talking&Yawning.avi")) is None


def test_subject_assignment_is_a_partition():
    subjects = {f"{i}-{'Female' if i % 2 else 'Male'}": "Female" if i % 2 else "Male"
                for i in range(40)}
    assignment = assign_subjects(subjects, [0.7, 0.15, 0.15], seed=0)
    assert set(assignment) == set(subjects)
    assert set(assignment.values()) == {"train", "val", "test"}


def test_group_folds_keep_each_person_in_one_fold():
    rows = []
    for person in range(15):
        for state, label in (("Normal", 0), ("Talking", 0), ("Yawning", 1)):
            rows.append({"path": f"{person}-{state}", "label": label, "group": f"yawdd:{person}"})
    for video in range(10):
        rows.append({"path": f"nit{video}", "label": 2, "group": f"nitymed:{video}"})
    videos = pd.DataFrame(rows).set_index("path")
    folds = group_folds(videos, 5, seed=0)
    held = [set(h) for _, h in folds]
    assert sum(len(h) for h in held) == len(videos)
    for train, fold_held in folds:
        train_groups = set(videos.loc[train, "group"])
        assert not train_groups & set(videos.loc[fold_held, "group"])


def test_class_weights_balance_three_classes():
    weights = class_weights(np.asarray([0, 0, 0, 0, 1, 1, 2]))
    assert weights[0] * 4 == pytest.approx(weights[1] * 2) == pytest.approx(weights[2] * 1)
    with pytest.raises(ValueError):
        class_weights(np.asarray([0, 1, 1]))


def test_safety_metrics():
    table = pd.DataFrame({"label": [0, 0, 0, 0, 1, 2, 2], "prediction": [0, 0, 2, 1, 1, 2, 0]})
    result = metrics(table)
    assert result["awake_false_alarm_rate"] == pytest.approx(0.5)
    assert result["microsleep_miss_rate"] == pytest.approx(0.5)
    assert result["confusion_matrix"][0] == [2, 1, 1]


def test_three_class_model_outputs_softmax():
    from src.stage2_temporal_analysis.models import build_model

    model = build_model("bilstm", (30, 6), n_classes=3)
    probabilities = model.predict(np.zeros((2, 30, 6), np.float32), verbose=0)
    assert probabilities.shape == (2, 3)
    assert probabilities.sum(axis=1) == pytest.approx([1.0, 1.0], abs=1e-5)
