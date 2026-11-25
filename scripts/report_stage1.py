"""Build docs/stage1_results.md from the Stage A artifacts in results/stage1."""

import argparse
import json
from pathlib import Path

NOTES = Path("docs/stage1_notes.md")


def load_runs(root):
    runs = []
    for path in sorted(Path(root).glob("*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        run["name"] = path.parent.name
        for split in ("val", "test"):
            metrics = path.parent / f"metrics_{split}.json"
            run[split] = (
                json.loads(metrics.read_text(encoding="utf-8")) if metrics.exists() else None
            )
        runs.append(run)
    return runs


def percent(value):
    return "-" if value is None else f"{100 * value:.2f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def overall_rows(runs, split):
    for run in runs:
        m = run[split]
        if m:
            yield [
                run["name"], m["n"], percent(m["accuracy"]), percent(m["macro_precision"]),
                percent(m["macro_recall"]), percent(m["macro_f1"]), f"{m['cohen_kappa']:.4f}",
            ]


def safety_rows(runs, split):
    for run in runs:
        m = run[split]
        if not m:
            continue
        tasks = m.get("as_binary") or {m["task"]: m}
        for task, values in tasks.items():
            positive = values["classes"][-1]
            scores = values["per_class"][positive]
            (tn, fp), (fn, tp) = values["confusion_matrix"]
            yield [
                task, run["name"], positive, percent(values["accuracy"]), percent(scores["fpr"]),
                percent(scores["fnr"]), tn, fp, fn, tp,
            ]


def render(runs):
    lines = ["# Etapa A - Resultados", "", "Generado por `scripts/report_stage1.py`; no editar.", ""]
    for split in ("val", "test"):
        lines += [f"## Métricas globales en {split} (%, kappa sin escalar)", ""]
        lines += table(
            ["Experimento", "N", "Accuracy", "Precision", "Recall", "F1 macro", "Kappa"],
            overall_rows(runs, split),
        )
        lines += ["", f"## Métricas de seguridad en {split}", ""]
        lines += table(
            ["Tarea", "Experimento", "Positiva", "Accuracy", "FPR", "FNR", "TN", "FP", "FN", "TP"],
            sorted(safety_rows(runs, split), key=lambda row: (row[0], row[1])),
        )
        lines.append("")
    lines += ["## Coste", ""]
    lines += table(
        ["Experimento", "Parámetros", "Tamaño (MB)", "Latencia CPU (ms)", "Entrenamiento (min)",
         "Épocas", "Mejor época", "Mejor val_loss"],
        [
            [
                run["name"], f"{run['parameters']:,}", f"{run['val']['model_size_mb']:.1f}",
                f"{run['val']['latency_ms']:.1f}", f"{run['train_seconds'] / 60:.1f}",
                run["total_epochs"], run["best_epoch"], f"{run['best_val_loss']:.4f}",
            ]
            for run in runs
            if run["val"]
        ],
    )
    environment = runs[0]["environment"]
    lines += [
        "",
        f"Entorno: Python {environment['python']}, TensorFlow {environment['tensorflow']}, "
        f"Keras {environment['keras']}, {'GPU' if environment['gpus'] else 'solo CPU'}. "
        f"Semilla {runs[0]['config']['seed']}.",
        "",
    ]
    if NOTES.exists():
        lines.append(f"La interpretación y las limitaciones están en [{NOTES.name}]({NOTES.name}).")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/stage1")
    parser.add_argument("--out", default="docs/stage1_results.md")
    args = parser.parse_args()
    runs = load_runs(args.results)
    if not runs:
        raise SystemExit(f"No runs found under {args.results}")
    Path(args.out).write_text(render(runs), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
