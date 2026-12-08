# BINC: Bidirectional Normality Coverage with Visual Priors for Training-Free Few-Shot Industrial Anomaly Detection

## 📖 Overview

We propose **BiNC**, a training-free and vision-only framework for few-shot industrial anomaly detection (FSAD). Unlike conventional one-way query-centered matching, BiNC assesses normality through asymmetric bidirectional coverage, jointly considering query explainability and support completeness. It requires only a few normal reference images, without additional anomaly-specific training or textual prompts.


## 📢 News

- **2026-12-08**: The source code is available.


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

## 🏷️License

This project is released under the [**Apache 2.0**](https://www.apache.org/licenses/) license.
