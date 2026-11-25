import cv2
import numpy as np
import pandas as pd
import pytest

from src.stage1_image_classification.dataset import TASKS, class_weights, load_split, make_dataset
from src.stage1_image_classification.evaluate import check_test_once
from src.stage1_image_classification.metrics import compute_metrics, restrict_to_pair
from src.utils.config import load_config

CONFIG_NAMES = [
    f"{backbone}_{task}" for backbone in ("mobilenetv2", "resnet50v2") for task in TASKS
]


def write_split(tmp_path, labels):
    rows = [(f"{i}.png", label, i) for i, label in enumerate(labels)]
    pd.DataFrame(rows, columns=["path", "label", "group_id"]).to_csv(
        tmp_path / "images_train.csv", index=False
    )


def test_load_split_filters_task(tmp_path):
    write_split(tmp_path, ["Open", "yawn", "Closed", "no_yawn"])
    frame = load_split(tmp_path, "train", "mouth")
    assert list(frame["label"]) == ["yawn", "no_yawn"]
    assert list(frame["target"]) == [1, 0]


def test_load_split_rejects_unknown_labels(tmp_path):
    write_split(tmp_path, ["Open", "sleepy"])
    with pytest.raises(ValueError):
        load_split(tmp_path, "train", "eyes")


def test_make_dataset_resizes_and_keeps_order(tmp_path):
    for i, size in enumerate([(40, 60), (300, 200)]):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((*size, 3), (0, 0, 255), np.uint8))
    frame = pd.DataFrame({"path": ["0.png", "1.png"], "target": [1, 0]})
    images, targets = next(iter(make_dataset(frame, 224, 2, root=tmp_path)))
    assert images.shape == (2, 224, 224, 3)
    assert targets.numpy().tolist() == [1, 0]
    assert images.numpy()[0, 0, 0].tolist() == [255, 0, 0]  # RGB, not BGR


def test_class_weights():
    assert class_weights([0, 1, 0, 1], 2) is None
    assert class_weights([0, 0, 0, 1], 2) == {0: pytest.approx(2 / 3), 1: pytest.approx(2.0)}


def test_binary_metrics():
    metrics = compute_metrics([0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0], ["Open", "Closed"])
    assert metrics["confusion_matrix"] == [[3, 1], [1, 1]]
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["per_class"]["Closed"]["fpr"] == pytest.approx(0.25)
    assert metrics["per_class"]["Closed"]["fnr"] == pytest.approx(0.5)
    assert metrics["cohen_kappa"] == pytest.approx(0.25)


def test_restrict_to_pair_counts_outside_predictions_as_negative():
    classes = TASKS["four_class"]
    targets, predictions = restrict_to_pair([0, 1, 1, 3], [0, 1, 3, 3], classes, TASKS["eyes"])
    assert targets.tolist() == [0, 1, 1]
    assert predictions.tolist() == [0, 1, 0]


def test_test_split_is_reported_once(tmp_path):
    report = tmp_path / "metrics_test.json"
    check_test_once(report, "test", force=False)
    report.write_text("{}")
    with pytest.raises(SystemExit):
        check_test_once(report, "test", force=False)
    check_test_once(report, "test", force=True)
    check_test_once(report, "val", force=False)


@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_configs_inherit_base(name):
    config = load_config(f"configs/stage1_{name}.json")
    assert config["name"] == name
    assert config["task"] in TASKS
    assert config["image_size"] == 224
    assert {"backbone", "dropout", "dense_units"} <= set(config["model"])


@pytest.mark.parametrize("backbone", ["MobileNetV2", "ResNet50V2"])
def test_model_freezing(backbone):
    from keras import layers

    from src.stage1_image_classification.models import build_model, unfreeze_top

    config = load_config("configs/stage1_base.json")
    config["model"]["backbone"] = backbone
    model, base = build_model(config, 2, weights=None)
    assert model.output_shape == (None, 2)
    assert len(model.trainable_weights) == 4  # two Dense layers
    unfreeze_top(base, 0.3)
    assert len(model.trainable_weights) > 4
    assert not base.layers[0].trainable
    assert not any(
        layer.trainable for layer in base.layers if isinstance(layer, layers.BatchNormalization)
    )
