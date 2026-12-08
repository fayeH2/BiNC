
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import label as connected_components

if hasattr(np, "trapezoid"):
    _trapz = np.trapezoid
else:
    _trapz = np.trapz  # type: ignore[attr-defined]


def compute_aupro_legacy(
    anomaly_maps: np.ndarray,
    gt_masks: np.ndarray,
    num_thresholds: int = 300,
) -> float:
    if anomaly_maps.ndim != 3 or gt_masks.ndim != 3:
        raise ValueError(
            f"Expected shape [N, H, W], "
            f"got anomaly_maps: {anomaly_maps.shape}, gt_masks: {gt_masks.shape}"
        )

    N = anomaly_maps.shape[0]

    score_min = float(anomaly_maps.min())
    score_max = float(anomaly_maps.max())
    if score_min == score_max:
        return 0.0
    thresholds = np.linspace(score_max, score_min, num_thresholds + 1)

    all_pro_values: list[np.ndarray] = []
    all_fpr_values: list[np.ndarray] = []

    for i in range(N):
        amap = anomaly_maps[i]
        gt = gt_masks[i]

        labeled_mask, num_regions = connected_components(gt.astype(np.int32))

        if num_regions == 0:
            continue

        normal_mask = gt == 0
        num_normal_pixels = int(np.sum(normal_mask))
        if num_normal_pixels == 0:
            continue

        pro_per_threshold = []
        fpr_per_threshold = []

        for thresh in thresholds:
            binary_pred = amap >= thresh

            fp = np.sum(binary_pred & normal_mask)
            fpr = fp / num_normal_pixels
            fpr_per_threshold.append(fpr)

            region_overlaps = []
            for region_id in range(1, num_regions + 1):
                region_mask = labeled_mask == region_id
                region_size = np.sum(region_mask)
                if region_size == 0:
                    continue
                tp_in_region = np.sum(binary_pred & region_mask)
                overlap = tp_in_region / region_size
                region_overlaps.append(overlap)

            pro_per_threshold.append(np.mean(region_overlaps))

        all_pro_values.append(np.array(pro_per_threshold))
        all_fpr_values.append(np.array(fpr_per_threshold))

    if len(all_pro_values) == 0:
        return 0.0

    pro_matrix = np.stack(all_pro_values, axis=0)  # [num_images, num_thresholds+1]
    fpr_matrix = np.stack(all_fpr_values, axis=0)

    mean_pro = np.mean(pro_matrix, axis=0)
    mean_fpr = np.mean(fpr_matrix, axis=0)

    aupro = _compute_normalized_area(mean_fpr, mean_pro)

    return aupro


def compute_spro(
    anomaly_maps: np.ndarray,
    gt_masks: np.ndarray,
    num_thresholds: int = 300,
) -> float:
    if anomaly_maps.ndim != 3 or gt_masks.ndim != 3:
        raise ValueError(
            f"Expected shape [N, H, W], "
            f"got anomaly_maps: {anomaly_maps.shape}, gt_masks: {gt_masks.shape}"
        )

    N = anomaly_maps.shape[0]

    score_min = float(anomaly_maps.min())
    score_max = float(anomaly_maps.max())
    if score_min == score_max:
        return 0.0
    thresholds = np.linspace(score_max, score_min, num_thresholds + 1)

    image_regions: list[list[np.ndarray]] = []
    image_normal_counts: list[int] = []

    for i in range(N):
        gt = gt_masks[i]
        labeled_mask, num_regions = connected_components(gt.astype(np.int32))
        regions = []
        for region_id in range(1, num_regions + 1):
            region_mask = labeled_mask == region_id
            regions.append(region_mask)
        image_regions.append(regions)

        normal_mask = gt == 0
        image_normal_counts.append(int(np.sum(normal_mask)))

    total_normal_pixels = sum(image_normal_counts)
    if total_normal_pixels == 0:
        return 0.0

    total_regions = sum(len(r) for r in image_regions)
    if total_regions == 0:
        return 0.0

    pro_per_threshold = []
    fpr_per_threshold = []

    for thresh in thresholds:
        total_fp = 0
        total_overlap = 0.0
        total_region_count = 0

        for i in range(N):
            amap = anomaly_maps[i]
            binary_pred = amap >= thresh

            normal_mask = gt_masks[i] == 0
            fp = np.sum(binary_pred & normal_mask)
            total_fp += fp

            # Per-Region Overlap
            for region_mask in image_regions[i]:
                region_size = np.sum(region_mask)
                if region_size == 0:
                    continue
                tp_in_region = np.sum(binary_pred & region_mask)
                overlap = tp_in_region / region_size
                total_overlap += overlap
                total_region_count += 1

        fpr = total_fp / total_normal_pixels
        fpr_per_threshold.append(fpr)

        if total_region_count > 0:
            pro = total_overlap / total_region_count
        else:
            pro = 0.0
        pro_per_threshold.append(pro)

    pro_arr = np.array(pro_per_threshold)
    fpr_arr = np.array(fpr_per_threshold)

    spro = _compute_normalized_area(fpr_arr, pro_arr)

    return spro


# ------------------------------------------------------------------
# ------------------------------------------------------------------


def _compute_normalized_area(
    fpr: np.ndarray, pro: np.ndarray
) -> float:
    sort_idx = np.argsort(fpr)
    sorted_fpr = fpr[sort_idx]
    sorted_pro = pro[sort_idx]

    unique_fpr_list: list[float] = []
    unique_pro_list: list[float] = []
    prev_fpr = None
    for j in range(len(sorted_fpr) - 1, -1, -1):
        if prev_fpr is None or sorted_fpr[j] != prev_fpr:
            unique_fpr_list.append(float(sorted_fpr[j]))
            unique_pro_list.append(float(sorted_pro[j]))
            prev_fpr = float(sorted_fpr[j])

    unique_fpr_list.reverse()
    unique_pro_list.reverse()

    final_fpr = np.array(unique_fpr_list)
    final_pro = np.array(unique_pro_list)

    if final_fpr[0] > 0:
        final_fpr = np.concatenate([[0.0], final_fpr])
        final_pro = np.concatenate([[0.0], final_pro])

    if final_fpr[-1] < 1.0:
        final_fpr = np.concatenate([final_fpr, [1.0]])
        final_pro = np.concatenate([final_pro, [1.0]])

    area = float(_trapz(final_pro, final_fpr))

    area = max(0.0, min(area, 1.0))

    return area


def region_weights(masks):
    """Return one weight per positive pixel, with equal mass for each region."""
    weights, count = [], 0
    for mask in masks:
        labels, components = connected_components(mask)
        if components:
            sizes = np.bincount(labels.ravel())
            weights.append(1.0 / sizes[labels[mask]])
            count += components
    return np.concatenate(weights) / count


def pixel_metrics(maps, mask, weights, fpr_limit=.30):
    """Exact AUROC and normalized, region-weighted partial area with tied scores."""
    flat_maps = maps.flatten()
    flat_mask = mask.flatten()
    positive = flat_maps[flat_mask]
    negative = flat_maps[~flat_mask]
    negative = negative.sort().values
    less = torch.searchsorted(negative, positive, out_int32=True)
    at_most = torch.searchsorted(negative, positive, right=True, out_int32=True)
    n = negative.numel()
    auroc = (less.double() + at_most).mean() / (2 * n)

    # Each weighted positive pixel contributes a step to PRO, or a ramp over
    # the false-positive interval occupied by negatives with the same score.
    left = (n - at_most).double() / n
    right = (n - less).double() / n
    width = right - left
    span = (fpr_limit - left).clamp_min(0).minimum(width)
    ramp = .5 * span.square() / torch.where(width > 0, width, 1)
    area = (fpr_limit - right).clamp_min(0) + ramp
    aupro = (weights * area).sum() / fpr_limit
    return float(auroc), float(aupro)


def compute_aupro(anomaly_maps: np.ndarray, gt_masks: np.ndarray) -> float:
    """Compute the paper's exact AUPRO@0.30 from merged binary masks."""
    mask = np.asarray(gt_masks, dtype=bool)
    if mask.ndim != 3 or np.shape(anomaly_maps) != mask.shape:
        raise ValueError("Expected matching [N, H, W] anomaly maps and masks.")
    if not mask.any() or mask.all():
        raise ValueError("Pixel metrics require positive and negative pixels.")
    return pixel_metrics(torch.as_tensor(anomaly_maps), torch.from_numpy(mask),
                         torch.from_numpy(region_weights(mask)))[1]
