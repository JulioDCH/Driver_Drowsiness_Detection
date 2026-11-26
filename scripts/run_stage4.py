"""Run every Stage 4 configuration: `train` (CV + final model) or `test` (once)."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("train", "test"))
    parser.add_argument("--configs", default="configs")
    parser.add_argument("--force-test", action="store_true")
    args = parser.parse_args()

    configs = sorted(
        path for path in Path(args.configs).glob("stage4_*.json") if path.stem != "stage4_base"
    )
    package = "src.stage2_temporal_analysis"
    for config in configs:
        # One process per configuration so each starts from the same seeded state.
        print(f"== {args.step}: {config.stem}", flush=True)
        module = "train" if args.step == "train" else "evaluate"
        command = [sys.executable, "-m", f"{package}.{module}", "--config", str(config)]
        if args.step == "test" and args.force_test:
            command.append("--force-test")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
