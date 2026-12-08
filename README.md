# BINC: Bidirectional Normality Coverage with Visual Priors for Training-Free Few-Shot Industrial Anomaly Detection

## 📖 Overview

We propose **BiNC**, a training-free and vision-only framework for few-shot industrial anomaly detection (FSAD). Unlike conventional one-way query-centered matching, BiNC assesses normality through asymmetric bidirectional coverage, jointly considering query explainability and support completeness. It requires only a few normal reference images, without additional anomaly-specific training or textual prompts.


## 📢 News

- 2026-12-08: The source code is available.


## 🔑 Method

<p align="center">
    <img src="./images/arch.png" alt="vis" style="width:100%"/>
</p>

BiNC extracts hierarchical visual priors from a frozen DINOv2 encoder and integrates complementary anomaly evidence through three key designs:

- **Bidirectional Normality Coverage:** Forward coverage seeks plausible normal explanations for observed query content, while backward coverage examines whether expected normal structures are preserved.
- **Contextual Coverage Refinement (CCR):** Exploits visual relationships within the query to distinguish localized coverage failures from shared matching difficulties.
- **Hierarchical Evidence Reasoning:** Integrates multi-level anomaly cues through asymmetric aggregation while preserving cross-level support consistency in backward coverage.




## Installation

```bash
pip install -r requirements.txt
```

## Evaluation

Use MVTec AD or VisA reorganized with the official one-class split into the MVTec directory layout. Pass the directory containing the object categories. Each category should contain `train/good`, `test` and `ground_truth`.

```bash
python train.py --dataset-root /path/to/MVTec --output-root results/mvtec
python train.py --dataset-root /path/to/VisA --output-root results/visa
```

For a single 1-shot run on selected categories:

```bash
python train.py --dataset-root /path/to/MVTec --category cable transistor \
    --shots 1 --seed 12 --output-root results/mvtec_seed12
```

The entry point uses frozen DINOv2 ViT-B/14-Reg, layers −9, −5 and −1, and direct 518 × 518 resizing. It evaluates 1, 2 and 4 shots with support seeds 12–16 by default. Each seed draws only normal training images and scores test queries independently.

Forward coverage searches the complete support grid and adds the support compatibility penalty. It minimizes over support images at each encoder depth, then takes the maximum over depths. Backward coverage uses local soft top-3 matching and applies CCR before taking the maximum over depths within each support and the minimum over supports. The fused map is `forward + 0.5 × backward_residual`.

Image scores average the top 2% of the raw map (28 patches). Pixel scores use bilinear resizing and Gaussian smoothing with σ=4. The four reported metrics are I-AUROC, I-AP, P-AUROC and exact P-AUPRO@0.30. Pixel evaluation includes normal test images and records the number of anomalous queries with empty masks. Metrics are computed independently for each category and seed. The summary first macro-averages categories for each seed and then reports the mean and sample standard deviation across seeds.

The output contains `by_category_seed.csv`, `by_seed.csv`, `summary.csv` and `support_manifest.csv`. Use a separate output directory per dataset. The historical attention and transport ablations remain available in the source tree. The full-FPR historical PRO helper is available as `compute_aupro_legacy` in `binc.metrics.pro`.

## 🏷️License

This project is released under the [**Apache 2.0**](https://www.apache.org/licenses/) license.