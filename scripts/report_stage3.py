"""Experiment 1: EAR / MAR / PERCLOS threshold baseline.

A window is flagged when any enabled rule fires (mean EAR below, mean MAR above,
PERCLOS above); each rule may also be switched off. A video is Drowsy when the
fraction of flagged windows reaches a video threshold. Thresholds are chosen on
train+val videos only, with the same stratified video folds as Stage 4, so the
cross-validated numbers are directly comparable. Test is evaluated once.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage2_temporal_analysis.dataset import video_folds  # noqa: E402
from src.stage2_temporal_analysis.extract import TEMPORAL_LABELS  # noqa: E402
from src.stage2_temporal_analysis.metrics import binary_metrics  # noqa: E402

# Disabled rules (+-inf) come first so that, on ties, the simpler rule wins.
EAR_GRID = np.r_[-np.inf, np.linspace(0.10, 0.30, 21)]
MAR_GRID = np.r_[np.inf, np.linspace(0.05, 0.80, 16)]
PERCLOS_GRID = np.r_[np.inf, np.linspace(0.0, 0.9, 10)]
VIDEO_GRID = np.linspace(0.0, 0.5, 26)[1:]


def predict(frame, ear_threshold, mar_threshold, perclos_threshold):
    """Window-level rule; +-inf thresholds disable a rule."""
    return (
        (frame["ear_mean"].fillna(1.0) < ear_threshold)
        | (frame["mar_mean"].fillna(0.0) > mar_threshold)
        | (frame["perclos"].fillna(0.0) > perclos_threshold)
    ).astype(int)


def video_table(windows):
    return windows.groupby("path")["temporal_label"].first().eq("Drowsy").astype(int)


def search_thresholds(windows):
    """Exhaustive search maximizing video balanced accuracy, then lower FNR, FPR."""
    videos = video_table(windows)
    index = pd.Categorical(windows["path"], categories=videos.index).codes
    sizes = np.bincount(index, minlength=len(videos))
    y = videos.to_numpy()
    ear = windows["ear_mean"].fillna(1.0).to_numpy()
    mar = windows["mar_mean"].fillna(0.0).to_numpy()
    perclos = windows["perclos"].fillna(0.0).to_numpy()
    ear_hits = [ear < t for t in EAR_GRID]
    mar_hits = [mar > t for t in MAR_GRID]
    perclos_hits = [perclos > t for t in PERCLOS_GRID]
    positives, negatives = max(y.sum(), 1), max((1 - y).sum(), 1)

    best = None
    for i, e in enumerate(ear_hits):
        for j, m in enumerate(mar_hits):
            em = e | m
            for k, p in enumerate(perclos_hits):
                fraction = np.bincount(index, weights=em | p, minlength=len(videos)) / sizes
                for t in VIDEO_GRID:
                    pred = fraction >= t
                    tpr = (pred & (y == 1)).sum() / positives
                    tnr = (~pred & (y == 0)).sum() / negatives
                    key = ((tpr + tnr) / 2, tpr, tnr)
                    if best is None or key > best[0]:
                        best = (key, (i, j, k, t))
    i, j, k, t = best[1]
    return {
        "ear_below": float(EAR_GRID[i]),
        "mar_above": float(MAR_GRID[j]),
        "perclos_above": float(PERCLOS_GRID[k]),
        "video_fraction": float(t),
    }


def apply(windows, thresholds):
    flagged = predict(
        windows, thresholds["ear_below"], thresholds["mar_above"], thresholds["perclos_above"]
    )
    fraction = flagged.groupby(windows["path"]).mean()
    videos = video_table(windows).loc[fraction.index]
    video_pred = (fraction >= thresholds["video_fraction"]).astype(int)
    window_true = windows["temporal_label"].eq("Drowsy").astype(int)
    return {
        "video": binary_metrics(videos, video_pred, fraction),
        "window": binary_metrics(window_true, flagged),
    }, fraction


def run(features_dir, results_dir, folds=5, seed=42, force_test=False):
    results_dir = Path(results_dir) / "stage3"
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "baseline.json"
    if report_path.exists() and not force_test:
        raise SystemExit(f"{report_path} exists: test is reported once (use --force-test)")

    windows = pd.read_csv(Path(features_dir) / "window_features.csv")
    missing = {"temporal_label", "ear_mean", "mar_mean", "perclos"} - set(windows.columns)
    if missing:
        raise ValueError(f"Missing window feature columns: {sorted(missing)}")
    windows = windows[windows["detected_frames"] > 0]
    dev = windows[windows["split"].isin(("train", "val"))]
    test = windows[windows["split"] == "test"]

    fold_reports, out_of_fold = [], []
    for number, (fit_videos, held_videos) in enumerate(
        video_folds(dev["path"].to_numpy(), dev["temporal_label"].eq("Drowsy").to_numpy(),
                    folds, seed)
    ):
        thresholds = search_thresholds(dev[dev["path"].isin(fit_videos)])
        held = dev[dev["path"].isin(held_videos)]
        metrics, fraction = apply(held, thresholds)
        fold_reports.append({"fold": number, "thresholds": thresholds, **metrics})
        out_of_fold.append(
            pd.DataFrame({"fraction": fraction, "label": video_table(held).loc[fraction.index]})
        )
        print(f"fold {number}: video bal. acc. {metrics['video']['balanced_accuracy']:.3f}")

    pooled = pd.concat(out_of_fold)
    # Pooled CV: each held-out video was scored with thresholds from its own fold.
    cv_video = binary_metrics(
        pooled["label"],
        np.concatenate(
            [
                (part["fraction"] >= report["thresholds"]["video_fraction"]).astype(int)
                for part, report in zip(out_of_fold, fold_reports)
            ]
        ),
        pooled["fraction"],
    )

    thresholds = search_thresholds(dev)
    test_metrics, _ = apply(test, thresholds)
    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "experiment": "1 - EAR/MAR/PERCLOS threshold baseline",
        "label_mapping": TEMPORAL_LABELS,
        "protocol": f"{folds}-fold stratified CV over train+val videos; test once",
        "cv": {"video": cv_video},
        "folds": fold_reports,
        "final_thresholds": thresholds,
        "test": test_metrics,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"cv": cv_video, "thresholds": thresholds, "test": test_metrics}, indent=2))
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", default="data/processed/features")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.features_dir, args.results_dir, args.folds, args.seed, args.force_test)
