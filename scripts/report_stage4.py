import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def run(results_dir="results"):
    results_dir = Path(results_dir)
    reports = sorted(results_dir.glob("*_val.json"))
    rows = []
    for report_path in reports:
        if report_path.name.startswith("stage1"):
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        metrics = report["metrics"]
        rows.append({
            "experiment": report["name"],
            "architecture": report["architecture"],
            "ablation": report["ablation"],
            "with_perclos": report["with_perclos"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "f1_drowsy": metrics["f1_drowsy"],
            "fpr": metrics["fpr"],
            "fnr": metrics["fnr"],
            "video_count": report["video_count"],
        })
    if not rows:
        raise SystemExit("No Stage 4 validation reports found in results/")

    frame = pd.DataFrame(rows).sort_values(["fnr", "f1_drowsy"], ascending=[True, False])
    frame.to_csv(results_dir / "stage4_comparison.csv", index=False)
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "validation_level": "video",
        "experiments": rows,
    }
    (results_dir / "stage4_comparison.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
