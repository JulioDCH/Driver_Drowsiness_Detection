"""Run every Stage A experiment for one step: train, val or test."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("train", "val", "test"))
    parser.add_argument("--configs", default="configs")
    args = parser.parse_args()

    configs = sorted(
        path for path in Path(args.configs).glob("stage1_*.json") if path.stem != "stage1_base"
    )
    package = "src.stage1_image_classification"
    for config in configs:
        # One process per run so every experiment starts from the same seeded state.
        if args.step == "train":
            command = [f"{package}.train", "--config", str(config)]
        else:
            command = [f"{package}.evaluate", "--config", str(config), "--split", args.step]
        print(f"== {args.step}: {config.stem}", flush=True)
        subprocess.run([sys.executable, "-m", *command], check=True)


if __name__ == "__main__":
    main()
