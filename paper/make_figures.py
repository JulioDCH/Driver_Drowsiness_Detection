"""Figures for the IEEE paper (paper/figures/*.pdf and *.png), built from the project results.

    python paper/make_figures.py

Needs results/stage4, results/threeclass and web/data.js + web/reference.json
(written by scripts/export_web.py).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.alert_levels import video_levels  # noqa: E402

OUT = ROOT / "paper" / "figures"
LEVEL_COLORS = {"Normal": "#16a34a", "Precaución": "#d97706", "Peligro": "#dc2626"}
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
WIDTH = 3.45  # IEEE column width in inches


def save(fig, name):
    """PDF for LaTeX, 300 dpi PNG for the Word version."""
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300)


def pipeline():
    fig, ax = plt.subplots(figsize=(WIDTH, 1.6))
    ax.set_xlim(-0.1, 10.1)
    ax.set_ylim(0, 3)
    ax.axis("off")
    labels = ["Video\n25 fps", "MediaPipe\n478 puntos", "EAR, MAR\nPERCLOS", "BiLSTM\n3 clases",
              "Regla de\nevidencia"]
    width, gap = 1.86, 0.18
    for i, text in enumerate(labels):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, 1.5), width, 1.0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    linewidth=0.7, edgecolor="#1f2937", facecolor="#eff6ff"))
        ax.text(x + width / 2, 2.0, text, ha="center", va="center", fontsize=6)
        if i < len(labels) - 1:
            ax.add_patch(FancyArrowPatch((x + width + 0.04, 2.0), (x + width + gap - 0.04, 2.0),
                                         arrowstyle="-|>", mutation_scale=6, linewidth=0.7,
                                         color="#1f2937"))
    ax.text(5.0, 1.05, "ventanas de 30 fotogramas (1,2 s) cada 15; media de 20 ventanas (~12 s)",
            ha="center", va="center", color="#4b5563", fontsize=6.5)
    for i, (level, color) in enumerate(LEVEL_COLORS.items()):
        x = 1.15 + i * 2.75
        ax.add_patch(FancyBboxPatch((x, 0.15), 2.2, 0.5, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    linewidth=0, facecolor=color))
        ax.text(x + 1.1, 0.4, level, ha="center", va="center", color="white", fontweight="bold",
                fontsize=6.5)
    save(fig, "pipeline")
    plt.close(fig)


def ablation():
    names = {
        "stage4_ablation_eyes": "Ojos",
        "stage4_ablation_eyes_perclos": "Ojos + PERCLOS",
        "stage4_ablation_eyes_mouth": "Ojos + boca",
        "stage4_ablation_eyes_mouth_perclos": "Ojos + boca + PERCLOS",
        "stage4_ablation_no_perclos": "Ojos + boca + pose",
        "stage4_bilstm": "Ojos + boca + pose + PERCLOS",
    }
    values = []
    for key, label in names.items():
        cv = json.loads((ROOT / "results/stage4" / key / "cv.json").read_text(encoding="utf-8"))
        values.append((label, 100 * cv["cv"]["video"]["balanced_accuracy"]))
    baseline = json.loads((ROOT / "results/stage3/baseline.json").read_text(encoding="utf-8"))
    values.insert(0, ("Umbrales (baseline)", 100 * baseline["cv"]["video"]["balanced_accuracy"]))
    fig, ax = plt.subplots(figsize=(WIDTH, 1.9))
    labels, scores = zip(*values)
    colors = ["#9ca3af"] + ["#2563eb"] * (len(values) - 1)
    best = int(np.argmax(scores))
    colors[best] = "#1e3a8a"
    bars = ax.barh(range(len(values)), scores, color=colors, height=0.65)
    ax.set_yticks(range(len(values)), labels)
    ax.invert_yaxis()
    ax.set_xlim(50, 100)
    ax.set_xlabel("Balanced accuracy por video, validación cruzada (%)")
    for bar, score in zip(bars, scores):
        ax.text(score + 0.6, bar.get_y() + bar.get_height() / 2, f"{score:.1f}".replace(".", ","),
                va="center")
    save(fig, "ablation")
    plt.close(fig)


def confusion():
    cv = json.loads((ROOT / "results/threeclass/threeclass_bilstm/cv.json").read_text(encoding="utf-8"))
    matrix = np.asarray(cv["cv"]["all"]["confusion_matrix"])
    share = matrix / matrix.sum(axis=1, keepdims=True)
    labels = ["Despierto", "Bostezo", "Microsueño"]
    fig, ax = plt.subplots(figsize=(2.3, 2.0))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{matrix[i, j]}\n({100 * share[i, j]:.0f} %)", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "#1f2937", fontsize=7)
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Clase real")
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, "confusion")
    plt.close(fig)


def timeline(video_id="P1043106"):
    text = (ROOT / "web/data.js").read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    video = next(v for v in data["videos"] if v["id"] == video_id)
    reference = json.loads((ROOT / "web/reference.json").read_text(encoding="utf-8"))[video_id]
    ear = pd.Series(video["ear"], dtype=float).interpolate(limit_direction="both").to_numpy()
    mar = pd.Series(video["mar"], dtype=float).interpolate(limit_direction="both").to_numpy()
    detected = np.asarray(video["detected"]) > 0
    ends = np.arange(30, 30 + 15 * len(reference), 15)
    levels = video_levels(reference, ends, ear, mar, detected)
    t = np.arange(len(ear)) / 25
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(WIDTH, 2.3), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 2, 0.6]})
    a1.plot(t, ear, color="#2563eb", linewidth=0.6)
    a1.axhline(data["levels"]["gate"]["ear_closed"], color="#dc2626", linestyle="--", linewidth=0.6)
    a1.set_ylabel("EAR")
    a1.set_ylim(0, 0.45)
    probabilities = np.asarray(reference)
    rolling = np.asarray([probabilities[max(0, i - 19): i + 1].mean(axis=0)
                          for i in range(len(probabilities))])
    for c, (label, color) in enumerate(zip(["Despierto", "Bostezo", "Microsueño"],
                                           LEVEL_COLORS.values())):
        a2.plot(ends / 25, rolling[:, c], color=color, linewidth=0.9, label=label)
    a2.set_ylabel("P (12 s)")
    a2.set_ylim(0, 1.25)
    a2.set_yticks([0, 0.5, 1])
    a2.legend(ncol=3, loc="upper right", frameon=False, handlelength=1.2, columnspacing=0.8)
    for end, level in zip(ends, levels):
        a3.axvspan(end / 25, (end + 15) / 25, color=LEVEL_COLORS[level], linewidth=0)
    a3.set_yticks([])
    a3.set_ylabel("Nivel", rotation=0, ha="right", va="center")
    a3.set_xlabel("Tiempo (s)")
    a3.set_xlim(0, t[-1])
    save(fig, "timeline")
    plt.close(fig)
    shares = pd.Series(levels).value_counts(normalize=True).round(3).to_dict()
    print(f"timeline {video_id}: {len(levels)} windows, level shares {shares}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    ablation()
    confusion()
    timeline()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
