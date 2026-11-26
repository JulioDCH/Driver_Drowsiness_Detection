"""Build docs/stage4_results.md from results/stage3 and results/stage4."""

import argparse
import json
from pathlib import Path

import pandas as pd


def percent(value):
    return "-" if value is None or pd.isna(value) else f"{100 * value:.1f}"


def counts(metrics):
    matrix = metrics["confusion_matrix"]
    return f"{matrix['tp_drowsy']}/{matrix['tp_drowsy'] + matrix['fn_drowsy_as_alert']}"


def row(name, architecture, features, metrics):
    return [
        name, architecture, features, percent(metrics["balanced_accuracy"]),
        percent(metrics["fnr"]), percent(metrics["fpr"]), percent(metrics["f1_drowsy"]),
        "-" if "auc" not in metrics else f"{metrics['auc']:.3f}", counts(metrics),
    ]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return lines + ["| " + " | ".join(str(cell) for cell in r) + " |" for r in rows]


def features_label(config):
    return config["ablation"] + (" + PERCLOS" if config["with_perclos"] else "")


def load(results):
    runs = []
    for path in sorted((results / "stage4").glob("*/cv.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        test = path.parent / "test.json"
        run["test"] = json.loads(test.read_text(encoding="utf-8")) if test.exists() else None
        runs.append(run)
    baseline_path = results / "stage3" / "baseline.json"
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    )
    return runs, baseline


def render(runs, baseline):
    header = ["Experimento", "Modelo", "Features", "Bal. acc.", "FNR", "FPR", "F1 Drowsy",
              "AUC", "Drowsy detectados"]
    lines = [
        "# Etapa B - Resultados (Sprints 3 y 4)",
        "",
        "Generado por `scripts/report_stage4.py`; no editar. Métricas a nivel de video, en %.",
        "Positivo = video `Microsleep` (`Drowsy`); negativo = video `Yawning` (`Alert`).",
        "",
        "## Validación cruzada (5 pliegues estratificados por video, train+val)",
        "",
    ]
    rows = []
    if baseline:
        rows.append(row("baseline (Exp. 1)", "umbrales", "EAR/MAR/PERCLOS", baseline["cv"]["video"]))
    for run in runs:
        config = run["config"]
        rows.append(row(run["name"], config["architecture"], features_label(config),
                        run["cv"]["video"]))
    lines += table(header, rows)

    lines += ["", "## Test (evaluado una sola vez)", ""]
    rows = []
    if baseline:
        rows.append(row("baseline (Exp. 1)", "umbrales", "EAR/MAR/PERCLOS",
                        baseline["test"]["video"]))
    for run in runs:
        if run["test"]:
            config = run["config"]
            rows.append(row(run["name"], config["architecture"], features_label(config),
                            run["test"]["video"]))
    lines += table(header, rows)

    lines += ["", "## Coste", ""]
    lines += table(
        ["Experimento", "Parámetros", "Tamaño (KB)", "Latencia por ventana (ms)",
         "Entrenamiento CV + final (min)"],
        [
            [run["name"], f"{run['parameters']:,}",
             f"{run['test']['model_size_kb']:.0f}" if run["test"] else "-",
             f"{run['test']['latency_ms_per_window']:.2f}" if run["test"] else "-",
             f"{run['train_seconds'] / 60:.1f}"]
            for run in runs
        ],
    )
    if baseline:
        thresholds = baseline["final_thresholds"]

        def rule(label, key, sign):
            value = thresholds[key]
            return f"{label} desactivado" if abs(value) == float("inf") else f"{label} {sign} {value:.2f}"

        lines += [
            "",
            "Reglas finales del baseline (elegidas con train+val): "
            f"{rule('EAR', 'ear_below', '<')}, {rule('MAR', 'mar_above', '>')}, "
            f"{rule('PERCLOS', 'perclos_above', '>')}; video Drowsy si la fracción de "
            f"ventanas marcadas es >= {thresholds['video_fraction']:.2f}.",
        ]
    lines += ["", "Interpretación y limitaciones: [sprint4_temporal_models.md](sprint4_temporal_models.md).", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="docs/stage4_results.md")
    args = parser.parse_args()
    runs, baseline = load(Path(args.results))
    if not runs and not baseline:
        raise SystemExit("No Stage 3/4 results found")
    Path(args.out).write_text(render(runs, baseline), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
