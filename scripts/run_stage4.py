import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("train", "val", "test"))
    parser.add_argument("--configs", default="configs")
    parser.add_argument("--force-test", action="store_true")
    args = parser.parse_args()

    configs = sorted(
        path
        for path in Path(args.configs).glob("stage4_*.json")
        if path.stem != "stage4_base"
    )
    for config in configs:
        print(f"== {args.step}: {config.stem}", flush=True)
        if args.step == "train":
            command = [sys.executable, "-m", "src.stage2_temporal_analysis.train", "--config", str(config)]
        else:
            command = [
                sys.executable,
                "-m",
                "src.stage2_temporal_analysis.evaluate",
                "--config",
                str(config),
                "--split",
                args.step,
            ]
            if args.force_test:
                command.append("--force-test")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
