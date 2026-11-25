from collections import Counter
from pathlib import Path

import numpy as np

from scripts.build_splits import (
    assign_clusters,
    cluster_hashes,
    dhash,
    parse_video_labels,
    thumbnail,
)


def random_image(seed, size=64):
    generator = np.random.default_rng(seed)
    return generator.integers(0, 255, (size, size, 3), dtype=np.uint8)


def build_clusters(images, hamming_threshold=6, ncc_threshold=0.98):
    hashes = [dhash(image) for image in images]
    thumbs = [thumbnail(image) for image in images]
    return cluster_hashes(hashes, thumbs, hamming_threshold, ncc_threshold)


def test_identical_images_share_a_cluster():
    base = random_image(0)
    clusters = build_clusters([base, base.copy()])
    assert len(clusters) == 1
    assert clusters[0] == [0, 1]


def test_noisy_copy_shares_a_cluster():
    base = random_image(1)
    noisy = np.clip(
        base.astype(np.int16) + np.random.default_rng(2).integers(-2, 3, base.shape), 0, 255
    ).astype(np.uint8)
    clusters = build_clusters([base, noisy])
    assert len(clusters) == 1


def test_different_images_stay_separate():
    clusters = build_clusters([random_image(3), random_image(4)])
    assert sorted(len(cluster) for cluster in clusters) == [1, 1]


def test_assign_clusters_is_a_partition():
    labels = ["a", "a", "b", "b", "c", "c", "c", "d"]
    clusters = [[0, 1], [2], [3, 4], [5], [6], [7]]
    assignment = assign_clusters(clusters, labels, [0.5, 0.25, 0.25], seed=42)

    assert sorted(assignment) == list(range(len(labels)))
    for cluster in clusters:
        assert len({assignment[index] for index in cluster}) == 1
    assert set(assignment.values()) <= {"train", "val", "test"}


def test_assign_clusters_keeps_class_proportions():
    labels = ["a"] * 40 + ["b"] * 40
    clusters = [[index] for index in range(len(labels))]
    assignment = assign_clusters(clusters, labels, [0.7, 0.15, 0.15], seed=0)

    by_split = Counter(
        (assignment[index], label) for index, label in enumerate(labels)
    )
    assert by_split[("train", "a")] == 28
    assert by_split[("train", "b")] == 28
    assert by_split[("val", "a")] == 6
    assert by_split[("test", "b")] == 6


def test_parse_video_labels():
    root = Path("videos")
    path = root / "Microsleep" / "Female" / "HDTV720" / "P1042787_720.mp4"
    assert parse_video_labels(path, root) == ("Microsleep", "Female", "P1042787")
