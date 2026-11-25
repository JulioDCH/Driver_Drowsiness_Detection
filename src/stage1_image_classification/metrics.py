"""Classification and safety metrics for Stage A."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def _rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def compute_metrics(targets, predictions, classes):
    """Overall metrics plus one-vs-rest FPR/FNR per class.

    In binary tasks the safety rates of interest are those of the last class
    (Closed / yawn): FNR is a missed drowsiness cue, FPR is a false alarm.
    """
    labels = list(range(len(classes)))
    matrix = confusion_matrix(targets, predictions, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=labels, zero_division=0
    )
    total = matrix.sum()
    per_class = {}
    for index, name in enumerate(classes):
        tp = matrix[index, index]
        fn = matrix[index].sum() - tp
        fp = matrix[:, index].sum() - tp
        tn = total - tp - fn - fp
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "fpr": _rate(fp, fp + tn),
            "fnr": _rate(fn, fn + tp),
            "support": int(support[index]),
        }
    return {
        "n": int(total),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "cohen_kappa": float(cohen_kappa_score(targets, predictions, labels=labels)),
        "per_class": per_class,
        "classes": list(classes),
        "confusion_matrix": matrix.tolist(),
    }


def restrict_to_pair(targets, predictions, classes, pair):
    """Score a four-class model on one binary task.

    Only images whose true label is in `pair` are kept. A prediction outside the
    pair counts as "not positive", exactly as a deployed detector would treat it.
    """
    negative, positive = (classes.index(name) for name in pair)
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    mask = np.isin(targets, (negative, positive))
    return (targets[mask] == positive).astype(int), (predictions[mask] == positive).astype(int)
