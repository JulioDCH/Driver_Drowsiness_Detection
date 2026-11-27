"""Alert levels from the three-class model plus observed drowsiness evidence.

Python twin of `web/model.js` (`evidenceAt`, `addLevels`), so the rule can be
evaluated on the project's data; tests check both give the same levels.

Evidence in the last `lookback_s` seconds (frames at `fps`):
- eye closures: runs with EAR < ear_closed lasting >= closure_s (microsleep definition).
  ear_closed is 0.18, stricter than the model's 0.21, so the narrowed eyes of a smile
  do not count as closed (chosen on train+val, see docs/threeclass_awake.md);
- PERCLOS: share of closed frames, counted once there are perclos_min_s of history;
- yawns: runs with MAR > yawn_mar lasting >= yawn_s.

Rules (`matched`, used by the web page): each level needs the evidence that
belongs to it, so the model cannot raise an alarm the face does not show.
- Peligro: the model's most probable class is Microsleep and the eyes show it.
- Precaución: the model says Yawning or Microsleep and a yawn was seen.
- Normal: otherwise (e.g. a smile: narrowed eyes, no open mouth).
`any` is the earlier rule (any evidence lets the model decide), kept for comparison.
"""

import numpy as np

LEVELS = ("Normal", "Precaución", "Peligro")
GATE = {
    "lookback_s": 60,
    "ear_closed": 0.18,
    "closure_s": 0.5,
    "perclos": 0.10,
    "perclos_min_s": 10,
    "yawn_mar": 0.5,
    "yawn_s": 1.0,
}


def run_lengths(mask):
    """Lengths of consecutive True runs."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(0, dtype=int)
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return edges[1::2] - edges[::2]


def evidence_at(gate, ear, mar, detected, end, fps=25):
    start = max(0, end - int(round(gate["lookback_s"] * fps)))
    ear, mar, detected = ear[start:end], mar[start:end], detected[start:end].astype(bool)
    closed = detected & (ear < gate["ear_closed"])
    closures = run_lengths(closed) / fps
    yawns = run_lengths(detected & (mar > gate["yawn_mar"])) / fps
    seen = detected.sum()
    perclos = closed.sum() / seen if seen else 0.0
    perclos_high = (end - start) / fps >= gate["perclos_min_s"] and perclos >= gate["perclos"]
    return {
        "closures": int((closures >= gate["closure_s"]).sum()),
        "yawns": int((yawns >= gate["yawn_s"]).sum()),
        "perclos": float(perclos),
        "perclos_high": bool(perclos_high),
    }


def level(evidence, model_class, rule="matched"):
    """model_class: 0 Awake, 1 Yawning, 2 Microsleep (argmax of the rolling mean)."""
    eyes = evidence["closures"] > 0 or evidence["perclos_high"]
    yawn = evidence["yawns"] > 0
    if rule == "any":
        return LEVELS[model_class] if (eyes or yawn) else "Normal"
    if model_class == 2 and eyes:
        return "Peligro"
    if model_class in (1, 2) and yawn:
        return "Precaución"
    return "Normal"


def video_levels(probabilities, ends, ear, mar, detected, rule="matched", gate=GATE,
                 rolling_windows=20, fps=25):
    """Level of every window of one video (windows in time order)."""
    probabilities = np.asarray(probabilities)
    out = []
    for i, end in enumerate(ends):
        mean = probabilities[max(0, i - rolling_windows + 1): i + 1].mean(axis=0)
        evidence = evidence_at(gate, ear, mar, detected, int(end), fps)
        out.append(level(evidence, int(mean.argmax()), rule))
    return out
