"""Build leakage-safe train/val/test splits for both pipeline stages."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
VIDEO_CATEGORIES = {"Microsleep", "Yawning"}
GENDERS = {"Female", "Male"}
SPLITS = ("train", "val", "test")


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def dhash(image, size=8):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return int.from_bytes(np.packbits(diff).tobytes(), "big")


def thumbnail(image, size=96):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def hamming(left, right):
    return (left ^ right).bit_count()


def normalized_correlation(left, right):
    left_values = left.astype(np.float32).ravel()
    right_values = right.astype(np.float32).ravel()
    left_values -= left_values.mean()
    right_values -= right_values.mean()
    denominator = np.linalg.norm(left_values) * np.linalg.norm(right_values)
    if denominator == 0:
        return 1.0
    return float(left_values @ right_values / denominator)


def cluster_hashes(hashes, thumbs, hamming_threshold=6, ncc_threshold=0.98):
    union = UnionFind(len(hashes))
    buckets = defaultdict(list)
    for index, digest in enumerate(hashes):
        buckets[digest].append(index)

    bucket_items = list(buckets.items())
    for left_index in range(len(bucket_items)):
        left_hash, left_items = bucket_items[left_index]
        for right_index in range(left_index + 1, len(bucket_items)):
            right_hash, right_items = bucket_items[right_index]
            if hamming(left_hash, right_hash) > hamming_threshold:
                continue
            for left in left_items:
                for right in right_items:
                    if normalized_correlation(thumbs[left], thumbs[right]) >= ncc_threshold:
                        union.union(left, right)

    for _, items in bucket_items:
        for position in range(1, len(items)):
            if normalized_correlation(thumbs[items[0]], thumbs[items[position]]) >= ncc_threshold:
                union.union(items[0], items[position])

    groups = defaultdict(list)
    for index in range(len(hashes)):
        groups[union.find(index)].append(index)
    return [sorted(items) for items in groups.values()]


def assign_clusters(clusters, labels, ratios, seed):
    rng = random.Random(seed)
    totals = Counter(labels)
    targets = {
        split: {label: totals[label] * ratio for label in totals}
        for split, ratio in zip(SPLITS, ratios)
    }
    assigned = {split: Counter() for split in SPLITS}
    order = sorted(clusters, key=lambda items: (-len(items), rng.random()))
    assignment = {}

    for cluster in order:
        composition = Counter(labels[index] for index in cluster)

        def overflow(split):
            return sum(
                max(0, assigned[split][label] + count - targets[split][label])
                for label, count in composition.items()
            )

        def remaining(split):
            return sum(
                targets[split][label] - assigned[split][label] for label in composition
            )

        best = min(SPLITS, key=lambda split: (overflow(split), -remaining(split)))
        for index in cluster:
            assignment[index] = best
        assigned[best].update(composition)

    return assignment


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def relative(path, root):
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return Path(path).as_posix()


def build_image_splits(image_root, out_dir, root, ratios, seed, hamming_threshold, ncc_threshold):
    files = sorted(p for p in image_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"No images found under {image_root}")

    paths = []
    labels = []
    hashes = []
    thumbs = []
    for index, path in enumerate(files, start=1):
        image = cv2.imread(str(path))
        if image is None:
            print(f"  skipping unreadable image: {path}")
            continue
        paths.append(path)
        labels.append(path.parent.name)
        hashes.append(dhash(image))
        thumbs.append(thumbnail(image))
        if index % 1000 == 0:
            print(f"  images loaded: {index}/{len(files)}")

    print(f"Clustering {len(paths)} images")
    clusters = cluster_hashes(hashes, thumbs, hamming_threshold, ncc_threshold)
    sizes = Counter(len(cluster) for cluster in clusters)
    print(f"  clusters: {len(clusters)}, largest: {max(len(c) for c in clusters)}")
    print(f"  cluster sizes: {dict(sorted(sizes.items())[:10])}")

    assignment = assign_clusters(clusters, labels, ratios, seed)

    cluster_of = {}
    for cluster_id, cluster in enumerate(sorted(clusters, key=lambda c: min(c))):
        for index in cluster:
            cluster_of[index] = cluster_id

    split_rows = {split: [] for split in SPLITS}
    for index, path in enumerate(paths):
        split = assignment[index]
        split_rows[split].append(
            [relative(path, root), labels[index], cluster_of[index]]
        )

    for split in SPLITS:
        write_csv(
            out_dir / f"images_{split}.csv",
            ["path", "label", "group_id"],
            split_rows[split],
        )

    distributions = {}
    for split in SPLITS:
        counts = Counter(labels[index] for index in range(len(paths)) if assignment[index] == split)
        distributions[split] = dict(sorted(counts.items()))

    cross_split = defaultdict(set)
    for index, split in assignment.items():
        cross_split[cluster_of[index]].add(split)
    leaked = sum(1 for splits in cross_split.values() if len(splits) > 1)

    cross_class = [
        cluster for cluster in clusters if len({labels[index] for index in cluster}) > 1
    ]

    return {
        "images": len(paths),
        "clusters": len(clusters),
        "largest_cluster": max(len(c) for c in clusters),
        "multi_image_clusters": sum(1 for c in clusters if len(c) > 1),
        "cross_class_clusters": len(cross_class),
        "cross_class_files": sum(len(cluster) for cluster in cross_class),
        "classes": distributions,
        "groups_spanning_splits": leaked,
        "ratios": dict(zip(SPLITS, ratios)),
    }


def parse_video_labels(path, video_root):
    parts = path.relative_to(video_root).parts
    category = next((part for part in parts if part in VIDEO_CATEGORIES), "Unknown")
    gender = next((part for part in parts if part in GENDERS), "Unknown")
    return category, gender, path.stem.replace("_720", "")


def build_video_splits(video_root, out_dir, root, ratios, seed, window, stride):
    videos = sorted(p for p in video_root.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"No videos found under {video_root}")

    records = []
    for path in videos:
        capture = cv2.VideoCapture(str(path))
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        category, gender, subject_id = parse_video_labels(path, video_root)
        records.append(
            {
                "path": path,
                "category": category,
                "gender": gender,
                "subject_id": subject_id,
                "fps": round(fps, 2),
                "frames": frames,
            }
        )

    rng = random.Random(seed)
    strata = defaultdict(list)
    for record in records:
        strata[(record["category"], record["gender"])].append(record)

    for items in strata.values():
        items.sort(key=lambda record: record["subject_id"])
        rng.shuffle(items)
        total = len(items)
        n_val = max(1, round(total * ratios[1])) if total >= 3 else 0
        n_test = max(1, round(total * ratios[2])) if total >= 3 else 0
        while n_val + n_test >= total:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        for position, record in enumerate(items):
            if position < n_val:
                record["split"] = "val"
            elif position < n_val + n_test:
                record["split"] = "test"
            else:
                record["split"] = "train"

    split_rows = {split: [] for split in SPLITS}
    window_rows = {split: [] for split in SPLITS}
    skipped_windows = []
    for record in records:
        split = record["split"]
        split_rows[split].append(
            [
                relative(record["path"], root),
                record["category"],
                record["gender"],
                record["subject_id"],
                record["frames"],
                record["fps"],
            ]
        )
        if record["frames"] < window:
            skipped_windows.append(relative(record["path"], root))
            continue
        for start in range(0, record["frames"] - window + 1, stride):
            window_rows[split].append(
                [
                    relative(record["path"], root),
                    record["category"],
                    start,
                    start + window,
                ]
            )

    for split in SPLITS:
        write_csv(
            out_dir / f"videos_{split}.csv",
            ["path", "category", "gender", "subject_id", "frames", "fps"],
            split_rows[split],
        )
        write_csv(
            out_dir / f"windows_{split}.csv",
            ["path", "category", "start_frame", "end_frame"],
            window_rows[split],
        )

    distributions = {split: Counter() for split in SPLITS}
    for record in records:
        distributions[record["split"]][f"{record['category']}/{record['gender']}"] += 1

    return {
        "videos": len(records),
        "window": window,
        "stride": stride,
        "windows": {split: len(rows) for split, rows in window_rows.items()},
        "skipped_short_videos": skipped_windows,
        "groups": {split: dict(sorted(counts.items())) for split, counts in distributions.items()},
    }


def render_markdown(image_summary, video_summary, ratios, seed, hamming_threshold, ncc_threshold):
    lines = ["# Data Splits", ""]
    lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append(f"- Ratios train/val/test: {ratios}")
    lines.append(f"- Seed: {seed}")
    lines.append(f"- Near-duplicate rule: dHash Hamming <= {hamming_threshold} and NCC >= {ncc_threshold}")
    lines.append("")

    if image_summary:
        lines.append("## Stage A - Images")
        lines.append("")
        lines.append(f"- Images: {image_summary['images']}")
        lines.append(f"- Similarity clusters: {image_summary['clusters']}")
        lines.append(f"- Multi-image clusters: {image_summary['multi_image_clusters']}")
        lines.append(
            f"- Cross-class clusters: {image_summary['cross_class_clusters']} "
            f"({image_summary['cross_class_files']} files)"
        )
        lines.append(f"- Largest cluster: {image_summary['largest_cluster']}")
        lines.append(f"- Clusters spanning splits: {image_summary['groups_spanning_splits']}")
        lines.append("")
        lines.append("| Split | " + " | ".join(next(iter(image_summary['classes'].values()))) + " | Total |")
        lines.append("|---" * (len(next(iter(image_summary['classes'].values()))) + 2) + "|")
        class_names = list(next(iter(image_summary["classes"].values())))
        for split, counts in image_summary["classes"].items():
            values = [str(counts.get(name, 0)) for name in class_names]
            lines.append(f"| {split} | {' | '.join(values)} | {sum(counts.values())} |")
        lines.append("")

    if video_summary:
        lines.append("## Stage B - Videos")
        lines.append("")
        lines.append(f"- Videos: {video_summary['videos']}")
        lines.append(f"- Window: {video_summary['window']} frames, stride {video_summary['stride']} frames")
        lines.append(f"- Windows per split: {video_summary['windows']}")
        if video_summary["skipped_short_videos"]:
            lines.append(f"- Videos shorter than one window: {len(video_summary['skipped_short_videos'])}")
        lines.append("")
        lines.append("| Split | Group | Videos |")
        lines.append("|---|---|---|")
        for split, groups in video_summary["groups"].items():
            for group, count in groups.items():
                lines.append(f"| {split} | {group} | {count} |")
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- Stage A has no subject metadata, so leakage control is similarity-based only.")
    lines.append("- Cross-class clusters are label conflicts in the source data and are kept within one split.")
    lines.append("- Stage B splits are video-level, which prevents frame leakage across splits.")
    lines.append("- Temporal labels remain the dataset categories; the Alert/Drowsy mapping is pending.")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Build leakage-safe dataset splits.")
    parser.add_argument("--image-root", default="data/raw/train")
    parser.add_argument("--video-root", default="data/raw/nitymed/versions/1/DSM_Dataset-HDTV720")
    parser.add_argument("--out-dir", default="data/processed/splits")
    parser.add_argument("--report", default="docs/splits.md")
    parser.add_argument("--summary", default="results/splits_summary.json")
    parser.add_argument("--ratios", default="0.7,0.15,0.15")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hamming-threshold", type=int, default=6)
    parser.add_argument("--ncc-threshold", type=float, default=0.98)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--skip-videos", action="store_true")
    args = parser.parse_args()

    ratios = [float(value) for value in args.ratios.split(",")]
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit("--ratios must be three values summing to 1.0")

    root = Path.cwd().resolve()
    out_dir = Path(args.out_dir)

    image_summary = None
    video_summary = None

    if not args.skip_images:
        print(f"Building image splits from {args.image_root}")
        image_summary = build_image_splits(
            Path(args.image_root),
            out_dir,
            root,
            ratios,
            args.seed,
            args.hamming_threshold,
            args.ncc_threshold,
        )

    if not args.skip_videos:
        print(f"Building video splits from {args.video_root}")
        video_summary = build_video_splits(
            Path(args.video_root),
            out_dir,
            root,
            ratios,
            args.seed,
            args.window,
            args.stride,
        )

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ratios": dict(zip(SPLITS, ratios)),
        "seed": args.seed,
        "images": image_summary,
        "videos": video_summary,
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_markdown(
            image_summary,
            video_summary,
            dict(zip(SPLITS, ratios)),
            args.seed,
            args.hamming_threshold,
            args.ncc_threshold,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
