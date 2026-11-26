import numpy as np
import pandas as pd

from src.pipeline.demo import level_for, rolling_mean, summarise, usable_windows


def test_rolling_mean_expands_then_slides():
    values = [1.0, 0.0, 0.0, 0.0, 3.0]
    result = rolling_mean(values, 2)
    assert np.allclose(result, [1.0, 0.5, 0.0, 0.0, 1.5])


def test_level_thresholds():
    assert level_for(0.0) == "Normal"
    assert level_for(0.24) == "Normal"
    assert level_for(0.25) == "Precaucion"
    assert level_for(0.49) == "Precaucion"
    assert level_for(0.50) == "Peligro"


def test_usable_windows_drops_short_and_empty():
    videos = {
        "v.mp4": pd.DataFrame(
            {"face_detected": np.ones(100, dtype=bool)},
        )
    }
    windows = pd.DataFrame(
        {
            "path": ["v.mp4", "v.mp4", "other.mp4"],
            "start_frame": [0, 90, 0],
            "end_frame": [30, 120, 30],
        }
    )
    rows, kept = usable_windows(videos, windows, "v.mp4", 30)
    assert len(rows) == 2
    assert len(kept) == 1

    videos["v.mp4"]["face_detected"] = False
    _, kept_empty = usable_windows(videos, windows, "v.mp4", 30)
    assert kept_empty == []


def test_summarise_reports_level_share():
    table = pd.DataFrame(
        {
            "probability": [0.1, 0.6, 0.9],
            "rolling_probability": [0.1, 0.35, 0.6],
            "level": ["Normal", "Precaucion", "Peligro"],
        }
    )
    summary = summarise(table)
    assert summary["windows"] == 3
    assert summary["final_level"] == "Peligro"
    assert summary["level_share"]["Normal"] == 1 / 3
