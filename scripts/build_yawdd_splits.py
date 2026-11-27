"""Subject-level splits and sliding windows for the YawDD mirror videos.

    python scripts/build_yawdd_splits.py

YawDD (Abtahi et al., 2014) adds the class NITYMED lacks: drivers who are
awake. Mirror-camera videos are used:
- `*-Normal.avi` and `*-Talking.avi` -> category `Awake`;
- `*-Yawning.avi` -> category `Yawning`;
- `*-Talking&Yawning.avi` mixes both states and is skipped.
All videos of one subject (e.g. "12-Female") go to the same split, so no
person appears in two splits. Windows are counted at 25 fps, the rate the
features are resampled to (the videos are 30 fps).
"""

import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_splits import SPLITS, relative, write_csv  # noqa: E402

PATTERN = re.compile(r"^(\d+)-(Female|Male)[^-]*-(Normal|Talking|Yawning)\.avi$", re.IGNORECASE)
CATEGORY = {"normal": "Awake", "talking": "Awake", "yawning": "Yawning"}


def parse(path):
    match = PATTERN.match(path.name.replace(" ", ""))
    if not match:
        return None
    number, gender, state = match.groups()
    return {
        "subject_id": f"{number}-{gender.capitalize()}",
        "gender": gender.capitalize(),
        "state": state.capitalize(),
        "category": CATEGORY[state.lower()],
    }


def assign_subjects(subjects, ratios, seed):
    """Shuffle subjects per gender and cut them by ratio."""
    rng = random.Random(seed)
    by_gender = defaultdict(list)
    for subject, gender in sorted(subjects.items()):
        by_gender[gender].append(subject)
    assignment = {}
    for gender, items in sorted(by_gender.items()):
        rng.shuffle(items)
        n_val = round(len(items) * ratios[1])
        n_test = round(len(items) * ratios[2])
        for position, subject in enumerate(items):
            assignment[subject] = (
                "val" if position < n_val else "test" if position < n_val + n_test else "train"
            )
    return assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/raw/yawdd/YawDD dataset/Mirror")
    parser.add_argument("--out-dir", default="data/processed/splits")
    parser.add_argument("--ratios", default="0.7,0.15,0.15")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--stride", type=int, default=15)
    args = parser.parse_args()

    ratios = [float(value) for value in args.ratios.split(",")]
    root_dir = Path.cwd().resolve()
    videos, skipped = [], []
    for path in sorted(Path(args.root).rglob("*.avi")):
        info = parse(path)
        if info is None:
            skipped.append(path.name)
            continue
        capture = cv2.VideoCapture(str(path))
        source_fps = capture.get(cv2.CAP_PROP_FPS) or args.fps
        source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        frames = int(source_frames * min(1.0, args.fps / source_fps))
        videos.append({"path": relative(path, root_dir), "frames": frames, "fps": args.fps, **info})

    subjects = {video["subject_id"]: video["gender"] for video in videos}
    assignment = assign_subjects(subjects, ratios, args.seed)
    out_dir = Path(args.out_dir)
    for split in SPLITS:
        rows = [v for v in videos if assignment[v["subject_id"]] == split]
        write_csv(
            out_dir / f"yawdd_videos_{split}.csv",
            ["path", "category", "state", "gender", "subject_id", "frames", "fps"],
            [[v["path"], v["category"], v["state"], v["gender"], v["subject_id"], v["frames"], v["fps"]]
             for v in rows],
        )
        windows = [
            [v["path"], v["category"], start, start + args.window]
            for v in rows
            for start in range(0, v["frames"] - args.window + 1, args.stride)
        ]
        write_csv(out_dir / f"yawdd_windows_{split}.csv",
                  ["path", "category", "start_frame", "end_frame"], windows)
        counts = Counter(v["category"] for v in rows)
        n_subjects = len({v["subject_id"] for v in rows})
        print(f"{split}: {n_subjects} subjects, {len(rows)} videos {dict(counts)}, {len(windows)} windows")
    print(f"skipped (mixed or unparsed): {len(skipped)}")
    leaked = pd.DataFrame(videos).assign(split=lambda d: d["subject_id"].map(assignment))
    assert leaked.groupby("subject_id")["split"].nunique().max() == 1


if __name__ == "__main__":
    main()
