# Anonymous supplementary code

This package provides a dataset reader and evaluation utilities for industrial anomaly detection. It accepts precomputed predictions. The model and inference implementation are withheld from this package.

## Installation

```bash
pip install -r requirements.txt
```

## Evaluation

Use one image score per test image and a pixel-level anomaly map aligned with each binary ground-truth mask. Larger values indicate stronger anomaly evidence. Image labels are binary, with 1 denoting an anomaly. For pixel evaluation, include normal test images with all-zero masks. Remove anomalous images with missing or empty annotations from the pixel inputs.

```python
from binc.metrics import compute_aupro, compute_image_ap, compute_image_auroc, compute_pixel_auroc

image_auroc = compute_image_auroc(image_scores, image_labels)
image_ap = compute_image_ap(image_scores, image_labels)
pixel_auroc = compute_pixel_auroc(anomaly_maps, gt_masks)
pixel_aupro = compute_aupro(anomaly_maps, gt_masks)
```

The metrics return fractions in [0, 1]. P-AUPRO integrates the region-overlap curve up to an FPR of 0.30 and normalizes by 0.30. Compute metrics separately for each category and support draw before aggregating results.

`binc.dataset.load_mvtec_samples` reads sample paths from the MVTec AD directory layout and from VisA organized with the one-class split in the same layout. Set the dataset root from your environment.

## License

This project is released under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).
