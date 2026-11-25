"""Stage A data loading from the Sprint 1 split CSVs."""

from collections import Counter
from pathlib import Path

import pandas as pd

# Positive ("drowsy") class goes last in each binary task.
TASKS = {
    "four_class": ["Open", "Closed", "no_yawn", "yawn"],
    "eyes": ["Open", "Closed"],
    "mouth": ["no_yawn", "yawn"],
}


def load_split(splits_dir, split, task):
    """Return the rows of one split that belong to the task, with a `target` column."""
    classes = TASKS[task]
    frame = pd.read_csv(Path(splits_dir) / f"images_{split}.csv")
    unknown = set(frame["label"]) - set(TASKS["four_class"])
    if unknown:
        raise ValueError(f"Unknown labels in {split}: {sorted(unknown)}")
    frame = frame[frame["label"].isin(classes)].reset_index(drop=True)
    frame["target"] = frame["label"].map({name: i for i, name in enumerate(classes)})
    return frame


def class_weights(targets, num_classes, max_ratio=1.2):
    """Balanced weights, or None while the largest/smallest class ratio <= max_ratio."""
    counts = Counter(int(target) for target in targets)
    sizes = [counts[index] for index in range(num_classes)]
    if min(sizes) == 0:
        raise ValueError("Every class needs at least one training image")
    if max(sizes) / min(sizes) <= max_ratio:
        return None
    total = sum(sizes)
    return {index: total / (num_classes * size) for index, size in enumerate(sizes)}


def make_dataset(frame, image_size, batch_size, root=".", shuffle=False, seed=0):
    """tf.data pipeline of uint8 RGB images; normalization happens in the model."""
    import tensorflow as tf

    paths = [str(Path(root) / path) for path in frame["path"]]
    targets = frame["target"].to_numpy("int32")

    def load(path, target):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image = tf.image.resize(image, (image_size, image_size), antialias=True)
        return tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8), target

    dataset = tf.data.Dataset.from_tensor_slices((paths, targets))
    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        dataset = dataset.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
