"""Run the three-level demo on one video with cached Stage 3 features.

    python scripts/run_demo.py --list
    python scripts/run_demo.py --video data/raw/nitymed/.../P1042787_720.mp4
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.demo import annotate_video, predict_windows, summarise
from src.utils.config import load_config


def list_videos(features_dir):
    import pandas as pd

    windows = pd.read_csv(Path(features_dir) / "window_features.csv", usecols=["path", "category", "split"])
    table = windows.drop_duplicates("path").sort_values("path")
    for row in table.itertuples(index=False):
        print(f"{row.split:5s} {row.category:10s} {row.path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", help="path to a video with extracted features")
    parser.add_argument("--config", default="configs/stage4_ablation_eyes_mouth_perclos.json")
    parser.add_argument("--features-dir", default="data/processed/features")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out", default="demo/outputs")
    parser.add_argument("--no-video", action="store_true", help="skip the annotated video")
    parser.add_argument("--list", action="store_true", help="list videos with cached features")
    args = parser.parse_args()

    if args.list:
        list_videos(args.features_dir)
        return
    if not args.video:
        parser.error("--video is required unless --list is used")

    config = load_config(args.config)
    table = predict_windows(args.video, config, args.features_dir, args.models_dir)
    summary = summarise(table)

    out_dir = Path(args.out)
    stem = Path(args.video).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{stem}_timeline.csv", index=False)
    summary["video"] = args.video
    summary["config"] = config["name"]
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.no_video:
        output = annotate_video(args.video, table, out_dir / f"{stem}_demo.mp4")
        print(f"Wrote {output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
