"""Binary safety metrics shared by the Stage 3 baseline and Stage 4 models."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def binary_metrics(y_true, y_pred, scores=None):
    """Positive class is Drowsy (1). FNR = missed drowsy, FPR = false alarm."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    metrics = {
        "n": tn + fp + fn + tp,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_drowsy": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "tn_alert": tn,
            "fp_alert_as_drowsy": fp,
            "fn_drowsy_as_alert": fn,
            "tp_drowsy": tp,
        },
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fnr": float(fn / (fn + tp)) if fn + tp else 0.0,
    }
    if scores is not None and len(set(np.asarray(y_true).tolist())) == 2:
        metrics["auc"] = float(roc_auc_score(y_true, scores))
    return metrics


def video_level_predictions(probabilities, paths, y_true, threshold=0.5):
    """Average window scores per video, then threshold."""
    grouped = (
        pd.DataFrame({"path": paths, "probability": probabilities, "label": y_true})
        .groupby("path", sort=True)
        .agg(probability=("probability", "mean"), label=("label", "first"))
    )
    predictions = (grouped["probability"].to_numpy() >= threshold).astype(int)
    return (
        grouped.index.to_numpy(),
        grouped["label"].to_numpy(),
        predictions,
        grouped["probability"].to_numpy(),
    )
