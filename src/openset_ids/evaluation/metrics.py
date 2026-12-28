"""Evaluation metrics (Section IV-B)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from ..openset.detector import Prediction


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy and macro-averaged precision, recall and F1 over the classes in ``y_true``."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def open_set_metrics(y_true: np.ndarray, pred: Prediction, n_known: int) -> dict[str, float]:
    """Eq. (17)-(21) with "unknown" as the positive class, plus (n+1)-class metrics.

    Table IV of the paper does not use the binary definition. In all 16 of its rows
    AUC = (TPR + 1 - FPR) / 2, FPR is close to (1 - accuracy) / n, and the mean diagonal of
    Fig. 6 matches the recall. Those are one-vs-rest averages over the n+1 classes, computed
    from hard labels. The ``multi_*`` metrics follow that definition.
    """
    truth = y_true == n_known
    flagged = pred.labels == n_known
    tp, fp = int((truth & flagged).sum()), int((~truth & flagged).sum())
    fn, tn = int((truth & ~flagged).sum()), int((~truth & ~flagged).sum())
    precision = tp / max(tp + fp, 1)
    tpr = tp / max(tp + fn, 1)
    out = {
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "f1": 2 * precision * tpr / max(precision + tpr, 1e-12),
        "tpr": tpr,
        "fpr": fp / max(fp + tn, 1),
        "auc": float(roc_auc_score(truth, pred.scores)),
    }
    # Each method picks its own threshold, so TPR at a common FPR is the fair comparison.
    fpr, tprs, _ = roc_curve(truth, pred.scores)
    out["tpr_at_5fpr"] = float(tprs[fpr <= 0.05].max())
    multi = classification_metrics(y_true, pred.labels)
    multi["fpr"] = float(np.mean([
        np.mean(pred.labels[y_true != c] == c) for c in np.unique(y_true)
    ]))
    multi["auc"] = (multi["recall"] + 1 - multi["fpr"]) / 2
    return out | {f"multi_{k}": v for k, v in multi.items()}


def openness(n_train: int, n_test: int, n_target: int) -> float:
    """Eq. (22). Fig. 8 of the paper corresponds to ``n_target = n_train``."""
    return 1 - float(np.sqrt(2 * n_train / (n_test + n_target)))
