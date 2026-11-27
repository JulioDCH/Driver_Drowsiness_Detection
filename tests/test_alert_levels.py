import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.pipeline.alert_levels import GATE, evidence_at, level, run_lengths, video_levels

FPS = 25
AWAKE, YAWNING, MICROSLEEP = 0, 1, 2


def signals(seconds=30, ear=0.28, mar=0.02):
    n = seconds * FPS
    return np.full(n, ear), np.full(n, mar), np.ones(n, bool)


def test_run_lengths():
    assert run_lengths([0, 1, 1, 0, 1, 1, 1]).tolist() == [2, 3]
    assert run_lengths([0, 0]).tolist() == []


def test_smile_is_normal_even_if_the_model_says_yawning():
    # Narrowed eyes (EAR 0.19 for 3 s) and a closed mouth: no closure, no yawn.
    ear, mar, detected = signals()
    ear[200:275] = 0.19
    evidence = evidence_at(GATE, ear, mar, detected, len(ear))
    assert evidence["closures"] == 0 and evidence["yawns"] == 0
    assert level(evidence, YAWNING) == "Normal"


def test_microsleep_needs_eye_evidence():
    ear, mar, detected = signals()
    ear[300:330] = 0.05  # 1.2 s eyes closed
    evidence = evidence_at(GATE, ear, mar, detected, len(ear))
    assert evidence["closures"] == 1
    assert level(evidence, MICROSLEEP) == "Peligro"
    calm = evidence_at(GATE, *signals(), end=30 * FPS)
    assert level(calm, MICROSLEEP) == "Normal"


def test_yawn_needs_an_open_mouth():
    ear, mar, detected = signals()
    mar[300:360] = 0.7  # 2.4 s mouth wide open
    evidence = evidence_at(GATE, ear, mar, detected, len(ear))
    assert evidence["yawns"] == 1
    assert level(evidence, YAWNING) == "Precaución"
    assert level(evidence, AWAKE) == "Normal"


def test_perclos_needs_history():
    ear, mar, detected = signals(seconds=5)
    ear[::5] = 0.10  # 20 % closed frames, but only 5 s of history
    assert not evidence_at(GATE, ear, mar, detected, len(ear))["perclos_high"]


WEB = Path(__file__).resolve().parents[1] / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_browser_levels_match_python():
    rng = np.random.default_rng(0)
    n = 60 * FPS
    ear = 0.28 + 0.02 * rng.standard_normal(n)
    mar = 0.02 + 0.01 * rng.random(n)
    ear[400:440] = 0.05
    mar[900:960] = 0.7
    ends = list(range(30, n + 1, 15))
    probabilities = rng.dirichlet(np.ones(3), size=len(ends))
    probabilities[20:40, 2] += 1.0
    probabilities[60:80, 1] += 1.0
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    script = f"""
const m = require({json.dumps(str(WEB / 'model.js'))});
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const windows = input.ends.map((end, i) => ({{ end, probability: input.probs[i] }}));
const features = {{ ear: input.ear, mar: input.mar, detected: input.ear.map(() => 1) }};
m.addLevels({{ rolling_windows: 20, gate: input.gate }}, windows, features, 25);
console.log(JSON.stringify(windows.map((w) => w.level)));
"""
    payload = json.dumps({"ends": ends, "probs": probabilities.tolist(), "ear": ear.tolist(),
                          "mar": mar.tolist(), "gate": GATE})
    result = subprocess.run(["node", "-e", script], input=payload, capture_output=True,
                            text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stderr
    browser = json.loads(result.stdout)
    python = video_levels(probabilities, ends, ear, mar, np.ones(n, bool))
    assert browser == python
    assert {"Normal", "Precaución", "Peligro"} <= set(python)
