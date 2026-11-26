"""Build docs/experiment6_cross_dataset.md from results/experiment6."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

SIGNALS = {
    "p_closed": "Ojos (CNN): P(Closed) alto indica microsueño",
    "p_yawn_face": "Boca sobre recorte de cara: P(yawn)",
    "p_yawn_frame": "Boca sobre frame completo: P(yawn)",
}
SPLITS = ("train", "val", "test", "all")


def percent(value):
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    return f"{100 * value:.1f}"


def auc_value(value):
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    return f"{value:.3f}"


def signal_table(evaluation):
    lines = ["| Señal | Split | Videos | Positivos | AUC | Bal. acc. | FNR | FPR |", "|---|---|---|---|---|---|---|---|"]
    for column, _ in SIGNALS.items():
        result = evaluation[column]
        for split in SPLITS:
            if split not in result:
                continue
            metrics = result[split]
            lines.append(
                f"| {column} | {split} | {metrics['n']} | {metrics['positives']} | "
                f"{auc_value(metrics['auc'])} | {percent(metrics['balanced_accuracy'])} | "
                f"{percent(metrics['fnr'])} | {percent(metrics['fpr'])} |"
            )
    return lines


def category_summary(videos):
    grouped = videos.groupby("category")
    lines = [
        "| Categoría | Videos | P(Closed) media | P(yawn) cara media | P(yawn) frame media |",
        "|---|---|---|---|---|",
    ]
    for category, group in grouped:
        lines.append(
            f"| {category} | {len(group)} | {group['mean_p_closed'].mean():.3f} | "
            f"{group['mean_p_yawn_face'].mean():.3f} | {group['mean_p_yawn_frame'].mean():.3f} |"
        )
    return lines


def interpretation(summary, videos):
    closed = summary["evaluation"]["p_closed"]
    face = summary["evaluation"]["p_yawn_face"]
    frame = summary["evaluation"]["p_yawn_frame"]
    correlations = summary.get("video_correlations") or {}
    mean_closed = videos["mean_p_closed"].mean()

    lines = ["## Lectura", ""]
    lines.append(
        f"- **Ojos:** AUC global {auc_value(closed['all']['auc'])}, "
        f"val {auc_value(closed['val']['auc'])}, test {auc_value(closed['test']['auc'])}. "
        f"El umbral elegido en train deja FNR {percent(closed['all']['fnr'])} % y "
        f"FPR {percent(closed['all']['fpr'])} %."
    )
    lines.append(
        f"  La probabilidad media de ojo cerrado es {mean_closed:.2f} en todos los videos, "
        "así que el clasificador se sesga hacia `Closed` fuera de su dominio."
    )
    if "mean_p_closed_vs_mean_ear" in correlations:
        lines.append(
            f"- **Ojos vs EAR:** correlación {correlations['mean_p_closed_vs_mean_ear']:.2f} "
            "a nivel de video; el orden se conserva aunque el umbral no."
        )
    lines.append(
        f"- **Boca (cara):** AUC global {auc_value(face['all']['auc'])}; "
        f"val {auc_value(face['val']['auc'])}, test {auc_value(face['test']['auc'])}."
    )
    lines.append(
        f"- **Boca (frame):** AUC global {auc_value(frame['all']['auc'])}; "
        f"val {auc_value(frame['val']['auc'])}, test {auc_value(frame['test']['auc'])}."
    )
    if "mean_p_yawn_face_vs_mean_mar" in correlations:
        lines.append(
            f"  La predicción de boca no sigue al MAR (correlación "
            f"{correlations['mean_p_yawn_face_vs_mean_mar']:.2f})."
        )
    lines.append(
        "- **Conclusión:** los clasificadores de Etapa A no son directamente usables sobre "
        "NITYMED. El demo debe apoyarse en la Etapa B y presentarse como microsueño vs bostezo, "
        "no como alerta vs somnolencia."
    )
    lines.append("")
    return lines


def render(summary, videos):
    lines = ["# Experimento 6 - Generalización entre datasets", ""]
    lines.append(f"Generado: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append(
        "Los clasificadores de Etapa A, entrenados con imágenes controladas de ojos y boca, "
        "se aplican a fotogramas de los videos nocturnos de NITYMED. Las etiquetas son la "
        "categoría del video, no el estado real por frame: miden si la señal separa "
        "videos de microsueño de videos de bostezo."
    )
    lines.append("")
    lines.append("## Protocolo")
    lines.append("")
    lines.append(f"- Videos procesados: {summary['videos']} ({summary['splits']}).")
    lines.append(
        f"- Muestreo: un frame cada {summary['frame_stride']} "
        f"(máximo {summary['max_frames_per_video']} por video)."
    )
    lines.append(
        f"- Frames evaluados: {summary['sampled_frames']}, con cara detectada "
        f"{summary['frames_with_face']} ({percent(summary['frame_detection_rate'])} %)."
    )
    lines.append(
        f"- Entrada de los clasificadores: {summary['classifier_image_size']}x"
        f"{summary['classifier_image_size']}, normalización dentro del modelo."
    )
    lines.append(
        "- Ojos: recorte independiente de cada ojo a partir de landmarks, probabilidad media."
    )
    lines.append(
        "- Boca: dos variantes, recorte de cara con margen y frame completo redimensionado."
    )
    lines.append("")
    lines.append("## Resultados a nivel de video")
    lines.append("")
    lines += signal_table(summary["evaluation"])
    lines.append("")
    lines.append(
        "El umbral de cada señal se elige en `train` maximizando balanced accuracy "
        "(empates: el más cercano a 0,5); `val`, `test` y `all` usan ese mismo umbral."
    )
    lines.append("")
    lines.append("## Medias por categoría")
    lines.append("")
    lines += category_summary(videos)
    lines.append("")
    lines += interpretation(summary, videos)
    reference = summary.get("in_domain_reference") or {}
    if reference:
        lines.append("## Contraste con el dominio original (test de Etapa A)")
        lines.append("")
        lines.append("| Tarea | Experimento | Accuracy | Bal. acc. | FNR | FPR |")
        lines.append("|---|---|---|---|---|---|")
        for task, metrics in reference.items():
            lines.append(
                f"| {task} | {metrics['experiment']} | {percent(metrics['accuracy'])} | "
                f"{percent(metrics['balanced_accuracy'])} | {percent(metrics['fnr'])} | "
                f"{percent(metrics['fpr'])} |"
            )
        lines.append("")
    agreement = summary.get("frame_agreement")
    if agreement:
        lines.append("## Acuerdo con la heurística EAR")
        lines.append("")
        lines.append(
            f"- Frames comparados: {agreement['frames']} (P(Closed) >= 0,5 frente a "
            f"EAR < {agreement['ear_closed_threshold']})."
        )
        lines.append(f"- Acuerdo: {percent(agreement['agreement'])} %.")
        lines.append(f"- Cohen's kappa: {agreement['cohen_kappa']:.3f}.")
        lines.append(f"- Correlación P(Closed) vs EAR: {agreement['pearson_p_closed_vs_ear']:.3f}.")
        lines.append(
            "- Referencia no independiente: el umbral EAR se fijó con estos mismos videos."
        )
        lines.append("")
    correlations = summary.get("video_correlations") or {}
    if correlations:
        lines.append("## Correlaciones a nivel de video")
        lines.append("")
        for name, value in correlations.items():
            lines.append(f"- `{name}`: {value:.3f}")
        lines.append("")
    lines.append("## Limitaciones")
    lines.append("")
    lines.append(
        "- Las etiquetas de video (microsueño vs bostezo) no son el estado ocular o bucal por frame."
    )
    lines.append(
        "- Los ojos de NITYMED son recortes de una cámara nocturna; el dataset original son primeros planos diurnos."
    )
    lines.append(
        "- Un solo umbral por señal, elegido en train; val y test contienen pocos videos positivos."
    )
    lines.append(
        "- La comparación con EAR no es una validación independiente."
    )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/experiment6")
    parser.add_argument("--out", default="docs/experiment6_cross_dataset.md")
    args = parser.parse_args()

    results = Path(args.results)
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    videos = pd.read_csv(results / "video_predictions.csv")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(summary, videos), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
