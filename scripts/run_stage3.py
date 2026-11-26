import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage2_temporal_analysis.extract import extract_features


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--model", default="models/face_landmarker.task")
    parser.add_argument("--windows-dir", default="data/processed/splits")
    parser.add_argument("--output-dir", default="data/processed/features")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = extract_features(
        root=args.root,
        model_path=args.model,
        windows_dir=args.windows_dir,
        output_dir=args.output_dir,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
