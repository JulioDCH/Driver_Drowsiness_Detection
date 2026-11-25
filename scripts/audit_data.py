"""Audit raw datasets for the driver drowsiness project."""

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_splits import cluster_hashes, dhash, normalized_correlation, thumbnail

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
VIDEO_CATEGORIES = {"Microsleep", "Yawning"}
GENDERS = {"Female", "Male"}


def mean_correlation(thumbs):
    values = list(thumbs.values())
    scores = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            scores.append(normalized_correlation(values[i], values[j]))
    return round(float(np.mean(scores)), 4) if scores else 1.0


def audit_images(root):
    result = {
        "root": str(root),
        "exists": root.exists(),
        "classes": {},
        "class_sizes": {},
        "readable": 0,
        "corrupt": [],
        "sizes": {},
        "exact_duplicate_groups": [],
        "similarity_clusters": 0,
        "near_duplicate_groups": 0,
        "cross_class_near_duplicates": [],
    }
    if not root.exists():
        return result

    per_class = {}
    class_size_counters = defaultdict(Counter)
    sizes = Counter()
    exact = defaultdict(list)
    paths = []
    labels = []
    hashes = []
    thumbs = []

    class_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    scanned = 0
    for class_dir in class_dirs:
        files = sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        per_class[class_dir.name] = len(files)
        for path in files:
            scanned += 1
            image = cv2.imread(str(path))
            if image is None:
                result["corrupt"].append(str(path))
                continue
            result["readable"] += 1
            height, width = image.shape[:2]
            key = f"{width}x{height}"
            sizes[key] += 1
            class_size_counters[class_dir.name][key] += 1
            exact[hashlib.sha256(path.read_bytes()).hexdigest()].append(str(path))
            paths.append(str(path))
            labels.append(class_dir.name)
            hashes.append(dhash(image))
            thumbs.append(thumbnail(image))
            if scanned % 1000 == 0:
                print(f"  images scanned: {scanned}")

    result["classes"] = per_class
    result["class_sizes"] = {
        name: {
            "distinct": len(counter),
            "mode": counter.most_common(1)[0][0],
            "min": min(counter, key=lambda s: int(s.split("x")[0]) * int(s.split("x")[1])),
            "max": max(counter, key=lambda s: int(s.split("x")[0]) * int(s.split("x")[1])),
        }
        for name, counter in class_size_counters.items()
    }
    result["sizes"] = dict(sizes.most_common())
    result["exact_duplicate_groups"] = [
        {"count": len(items), "paths": items} for items in exact.values() if len(items) > 1
    ]

    clusters = cluster_hashes(hashes, thumbs)
    result["similarity_clusters"] = len(clusters)
    result["near_duplicate_groups"] = sum(1 for cluster in clusters if len(cluster) > 1)
    cross = []
    for cluster in clusters:
        names = sorted({labels[index] for index in cluster})
        if len(names) > 1:
            cross.append(
                {
                    "count": len(cluster),
                    "classes": names,
                    "mean_correlation": mean_correlation(
                        {paths[index]: thumbs[index] for index in cluster}
                    ),
                    "paths": [paths[index] for index in cluster],
                }
            )
    result["cross_class_near_duplicates"] = sorted(
        cross, key=lambda group: -group["mean_correlation"]
    )
    return result


def parse_video_labels(path, root):
    parts = path.relative_to(root).parts
    category = next((p for p in parts if p in VIDEO_CATEGORIES), "Unknown")
    gender = next((p for p in parts if p in GENDERS), "Unknown")
    subject_id = path.stem.replace("_720", "")
    return category, gender, subject_id


def audit_videos(root):
    result = {
        "root": str(root),
        "exists": root.exists(),
        "total": 0,
        "categories": {},
        "genders": {},
        "category_gender": {},
        "subjects": [],
        "subject_overlap": [],
        "unreadable": [],
        "fps_values": {},
        "resolutions": {},
        "durations_sec": {},
    }
    if not root.exists():
        return result

    videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    result["total"] = len(videos)
    subjects = defaultdict(set)
    durations = []
    fps_counter = Counter()
    resolution_counter = Counter()

    for index, path in enumerate(videos, start=1):
        category, gender, subject_id = parse_video_labels(path, root)
        subjects[subject_id].add(category)
        result["categories"][category] = result["categories"].get(category, 0) + 1
        result["genders"][gender] = result["genders"].get(gender, 0) + 1
        key = f"{category}/{gender}"
        result["category_gender"][key] = result["category_gender"].get(key, 0) + 1

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            result["unreadable"].append(str(path))
            capture.release()
            continue

        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        first_ok, _ = capture.read()
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(frames // 2, 0))
        mid_ok, _ = capture.read()
        capture.release()

        if not first_ok or not mid_ok:
            result["unreadable"].append(str(path))
            continue

        fps_counter[round(fps, 2)] += 1
        resolution_counter[f"{width}x{height}"] += 1
        if fps > 0 and frames > 0:
            durations.append(frames / fps)

        if index % 25 == 0:
            print(f"  videos scanned: {index}/{len(videos)}")

    result["subjects"] = sorted(subjects)
    result["subject_overlap"] = sorted(
        subject for subject, categories in subjects.items() if len(categories) > 1
    )
    result["fps_values"] = dict(fps_counter.most_common())
    result["resolutions"] = dict(resolution_counter.most_common())
    if durations:
        result["durations_sec"] = {
            "min": round(min(durations), 2),
            "median": round(statistics.median(durations), 2),
            "max": round(max(durations), 2),
            "total_minutes": round(sum(durations) / 60, 2),
        }
    return result


def render_markdown(images, videos, image_root, video_root):
    lines = []
    lines.append("# Data Audit")
    lines.append("")
    lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")

    lines.append("## Stage A - Image classification")
    lines.append("")
    lines.append(f"- Root: `{image_root}`")
    if not images["exists"]:
        lines.append("- Status: **path not found**")
    else:
        lines.append(f"- Readable images: {images['readable']}")
        lines.append(f"- Corrupt images: {len(images['corrupt'])}")
        lines.append("")
        lines.append("| Class | Images |")
        lines.append("|---|---|")
        for name, count in images["classes"].items():
            lines.append(f"| {name} | {count} |")
        lines.append("")
        lines.append("### Image sizes")
        lines.append("")
        total_sizes = len(images["sizes"])
        lines.append(f"Distinct resolutions: {total_sizes}")
        lines.append("")
        lines.append("| Class | Distinct | Most common | Min area | Max area |")
        lines.append("|---|---|---|---|---|")
        for name, stats in images["class_sizes"].items():
            lines.append(
                f"| {name} | {stats['distinct']} | {stats['mode']} | {stats['min']} | {stats['max']} |"
            )
        lines.append("")
        lines.append("Top resolutions overall:")
        lines.append("")
        lines.append("| Size | Count |")
        lines.append("|---|---|")
        for size, count in list(images["sizes"].items())[:10]:
            lines.append(f"| {size} | {count} |")
        if total_sizes > 10:
            lines.append(f"| ... ({total_sizes - 10} more) | |")
        lines.append("")
        exact_groups = images["exact_duplicate_groups"]
        redundant = sum(group["count"] - 1 for group in exact_groups)
        lines.append("### Duplicates")
        lines.append("")
        lines.append(f"- Exact duplicate groups: {len(exact_groups)} ({redundant} redundant files)")
        lines.append(
            f"- Similarity clusters (dHash Hamming <= 6 + NCC >= 0.98): {images['similarity_clusters']}"
        )
        lines.append(f"- Multi-image clusters: {images['near_duplicate_groups']}")
        cross = images["cross_class_near_duplicates"]
        lines.append(f"- Cross-class clusters (label conflicts / leakage risk): {len(cross)}")
        if cross:
            lines.append("")
            lines.append("| Classes | Files | Mean NCC | Paths |")
            lines.append("|---|---|---|---|")
            for group in cross:
                paths = "<br>".join(
                    f"{Path(p).parent.name}/{Path(p).name}" for p in group["paths"]
                )
                lines.append(
                    f"| {'+'.join(group['classes'])} | {group['count']} | "
                    f"{group['mean_correlation']} | {paths} |"
                )
        if images["corrupt"]:
            lines.append("")
            lines.append("### Corrupt files")
            lines.append("")
            for path in images["corrupt"][:20]:
                lines.append(f"- `{path}`")
    lines.append("")

    lines.append("## Stage B - Temporal videos")
    lines.append("")
    lines.append(f"- Root: `{video_root}`")
    if not videos["exists"]:
        lines.append("- Status: **path not found**")
    else:
        lines.append(f"- Videos found: {videos['total']}")
        lines.append(f"- Unreadable videos: {len(videos['unreadable'])}")
        lines.append(f"- Unique subject/video IDs: {len(videos['subjects'])}")
        lines.append(f"- IDs appearing in multiple categories: {len(videos['subject_overlap'])}")
        lines.append("")
        lines.append("### Category distribution")
        lines.append("")
        lines.append("| Category | Videos |")
        lines.append("|---|---|")
        for name, count in videos["categories"].items():
            lines.append(f"| {name} | {count} |")
        lines.append("")
        lines.append("### Category x gender")
        lines.append("")
        lines.append("| Group | Videos |")
        lines.append("|---|---|")
        for name, count in sorted(videos["category_gender"].items()):
            lines.append(f"| {name} | {count} |")
        lines.append("")
        lines.append("### Technical metadata")
        lines.append("")
        lines.append("| Property | Values |")
        lines.append("|---|---|")
        lines.append(f"| FPS | {videos['fps_values']} |")
        lines.append(f"| Resolution | {videos['resolutions']} |")
        if videos["durations_sec"]:
            d = videos["durations_sec"]
            lines.append(
                f"| Duration (s) | min {d['min']}, median {d['median']}, max {d['max']}, total {d['total_minutes']} min |"
            )
        if videos["subject_overlap"]:
            lines.append("")
            lines.append("### Subject IDs in multiple categories")
            lines.append("")
            for subject in videos["subject_overlap"]:
                lines.append(f"- {subject}")
        if videos["unreadable"]:
            lines.append("")
            lines.append("### Unreadable videos")
            lines.append("")
            for path in videos["unreadable"]:
                lines.append(f"- `{path}`")
    lines.append("")

    lines.append("## Findings")
    lines.append("")
    if images["exists"]:
        lines.append("- Stage A provides only a `train` split; validation/test splits must be created manually.")
        lines.append("- Image resolutions are heterogeneous; resize to 224x224 before training.")
        eye_classes = [name for name in images["class_sizes"] if name not in {"yawn", "no_yawn"}]
        if eye_classes:
            distinct = sum(images["class_sizes"][name]["distinct"] for name in eye_classes)
            lines.append(
                f"- Eye classes ({', '.join(eye_classes)}) have {distinct} distinct resolutions; "
                "mouth classes are a fixed 640x480."
            )
        cross = images["cross_class_near_duplicates"]
        if cross:
            files = sum(group["count"] for group in cross)
            lines.append(
                f"- {len(cross)} cross-class clusters ({files} files) mix `yawn` with `no_yawn`; "
                "they are kept together in the split builder to avoid leakage."
            )
    if videos["exists"]:
        if "Unknown" in videos["categories"] or not videos["categories"]:
            lines.append("- Video categories could not be resolved from paths.")
        if set(videos["categories"]) == {"Microsleep", "Yawning"}:
            lines.append("- No alert/normal class exists; the temporal label strategy must be defined explicitly.")
        if not videos["subject_overlap"]:
            lines.append("- No subject ID overlap across categories; video-level splits are leakage-free.")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Audit image and video datasets.")
    parser.add_argument("--image-root", default="data/raw/train")
    parser.add_argument(
        "--video-root", default="data/raw/nitymed/versions/1/DSM_Dataset-HDTV720"
    )
    parser.add_argument("--md-out", default="docs/data_audit.md")
    parser.add_argument("--json-out", default="results/data_audit.json")
    args = parser.parse_args()

    image_root = Path(args.image_root)
    video_root = Path(args.video_root)

    print(f"Auditing images at {image_root}")
    images = audit_images(image_root)
    print(f"Auditing videos at {video_root}")
    videos = audit_videos(video_root)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "images": images,
        "videos": videos,
    }

    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_out = Path(args.md_out)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(render_markdown(images, videos, image_root, video_root), encoding="utf-8")

    print(f"Wrote {json_out}")
    print(f"Wrote {md_out}")


if __name__ == "__main__":
    main()
