
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def compute_image_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        raise ValueError(
            f"AUROC requires at least two classes, got {np.unique(labels).tolist()}"
        )
    return float(roc_auc_score(labels, scores))


def compute_image_ap(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        raise ValueError(
            f"AP requires at least two classes, got {np.unique(labels).tolist()}"
        )
    return float(average_precision_score(labels, scores))


def compute_image_f1_max(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[float, float]:
    precisions, recalls, thresholds = _compute_precision_recall_curve(
        scores, labels
    )

    f1_scores = 2 * precisions * recalls / np.maximum(
        precisions + recalls, np.finfo(float).eps
    )

    best_idx = np.argmax(f1_scores)
    f1_max = float(f1_scores[best_idx])
    optimal_threshold = float(thresholds[best_idx])

    return f1_max, optimal_threshold


def compute_image_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    auroc = compute_image_auroc(scores, labels)
    ap = compute_image_ap(scores, labels)
    f1_max, f1_threshold = compute_image_f1_max(scores, labels)

    return {
        "auroc": auroc,
        "ap": ap,
        "f1_max": f1_max,
        "f1_threshold": f1_threshold,
    }


def compute_false_positive_rate(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float | None = None,
) -> float:
    if threshold is None:
        _, threshold = compute_image_f1_max(scores, labels)

    normal_mask = labels == 0
    if not np.any(normal_mask):
        raise ValueError("No normal samples (label=0) found; cannot compute FPR")

    normal_scores = scores[normal_mask]
    fpr = float(np.mean(normal_scores >= threshold))
    return fpr


# ------------------------------------------------------------------
# ------------------------------------------------------------------


def _compute_precision_recall_curve(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.metrics import precision_recall_curve

    precisions, recalls, thresholds = precision_recall_curve(labels, scores)

    precisions = precisions[:-1]
    recalls = recalls[:-1]

    return precisions, recalls, thresholds
