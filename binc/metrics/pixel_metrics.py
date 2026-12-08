
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_pixel_auroc(
    anomaly_maps: np.ndarray,
    gt_masks: np.ndarray,
) -> float:
    anomaly_maps_flat = _flatten_inputs(anomaly_maps)
    gt_masks_flat = _flatten_inputs(gt_masks).astype(np.int32)

    if len(np.unique(gt_masks_flat)) < 2:
        raise ValueError(
            f"Pixel AUROC requires at least two classes, "
            f"got mask labels {np.unique(gt_masks_flat).tolist()}"
        )

    return float(roc_auc_score(gt_masks_flat, anomaly_maps_flat))


def compute_pixel_ap(
    anomaly_maps: np.ndarray,
    gt_masks: np.ndarray,
) -> float:
    anomaly_maps_flat = _flatten_inputs(anomaly_maps)
    gt_masks_flat = _flatten_inputs(gt_masks).astype(np.int32)

    if len(np.unique(gt_masks_flat)) < 2:
        raise ValueError(
            f"Pixel AP requires at least two classes, "
            f"got mask labels {np.unique(gt_masks_flat).tolist()}"
        )

    return float(average_precision_score(gt_masks_flat, anomaly_maps_flat))


def compute_pixel_metrics(
    anomaly_maps: np.ndarray,
    gt_masks: np.ndarray,
) -> dict[str, float]:
    pixel_auroc = compute_pixel_auroc(anomaly_maps, gt_masks)
    pixel_ap = compute_pixel_ap(anomaly_maps, gt_masks)

    return {
        "pixel_auroc": pixel_auroc,
        "pixel_ap": pixel_ap,
    }


# ------------------------------------------------------------------
# ------------------------------------------------------------------


def _flatten_inputs(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 1:
        return arr
    if arr.ndim == 3:
        return arr.flatten()
    raise ValueError(
        f"Expected array ndim 1 or 3, got {arr.ndim}"
    )
