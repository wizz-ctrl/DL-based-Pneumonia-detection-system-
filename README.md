# CS-419 Deep Learning Project: Chest X-Ray Pneumonia Detection

## Overview

A deep learning pipeline for automated pneumonia detection from chest X-ray images, achieving **90.87% test accuracy** and **0.931 F1 score** through systematic experimentation across five phases.

## Quick Start

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA support (tested on RTX 4050, 6 GB VRAM)
- ~2 GB disk space for the dataset, ~1.5 GB for saved models

### Installation
```bash
pip install torch torchvision pandas scikit-learn matplotlib seaborn tqdm pillow
```

### Dataset Setup
1. Download from [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
2. Extract to `./data/chest_xray/` so the structure is:
```
data/chest_xray/
├── train/
│   ├── NORMAL/    (1,341 images)
│   └── PNEUMONIA/ (3,875 images)
├── val/
│   ├── NORMAL/    (8 images)
│   └── PNEUMONIA/ (8 images)
└── test/
    ├── NORMAL/    (234 images)
    └── PNEUMONIA/ (390 images)
```

### Running the Notebooks
Execute notebooks **in order** (each day depends on the previous day's results):

```
1. day1_baseline_models.ipynb      →  Baseline MLP & CNN
2. day2_optimization.ipynb         →  Optimizer & activation search
3. day3_regularization.ipynb       →  Dropout, L2, augmentation, batch norm
4. day4_transfer_learning.ipynb    →  Pre-trained models & fine-tuning
5. day5_analysis.ipynb             →  Error analysis & final report figures
```

Each notebook runs **top-to-bottom** without modification. Progress bars display training status.

## Project Structure

```
DL Project/
├── data/chest_xray/              # Dataset (train/val/test splits)
├── results/
│   ├── day1_baseline/            # MLP & CNN baselines
│   ├── day2_optimization/        # Optimizer & activation comparisons
│   ├── day3_regularization/      # Regularization experiments
│   ├── day4_transfer_learning/   # Transfer learning models
│   ├── day5_analysis/            # Error analysis outputs
│   └── report_figures/           # Publication-ready visualizations
├── day1_baseline_models.ipynb
├── day2_optimization.ipynb
├── day3_regularization.ipynb
├── day4_transfer_learning.ipynb
├── day5_analysis.ipynb
├── project_report.txt            # Full written report
└── README.md                     # This file
```

## Results Summary

| Day | Technique | Test Accuracy | F1 Score | Key Change |
|-----|-----------|--------------|----------|------------|
| 1 | Baseline CNN | 82.05% | 0.8713 | 3-layer CNN, SGD |
| 2 | Optimization | 83.65% | 0.8819 | Adam + LeakyReLU |
| 3 | Regularization | 87.98% | 0.9064 | L2=0.001 + Augmentation |
| 4 | Transfer Learning | **90.87%** | **0.9311** | ResNet18, last 2 layers |

**Total improvement: +8.81 percentage points**

## Final Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 90.87% |
| Precision | 0.8810 |
| Recall (Sensitivity) | 0.9872 |
| Specificity | 0.7778 |
| F1 Score | 0.9311 |
| AUC-ROC | 0.9715 |
| False Negative Rate | 1.28% |

## Configuration

- **Random Seed:** 42 (set for PyTorch, NumPy, CUDA)
- **Image Size:** 224×224 pixels
- **Batch Size:** 32
- **Epochs:** 10 per experiment
- **Hardware:** NVIDIA RTX 4050 (6 GB VRAM), CUDA 12.1

## License

This project is for educational purposes (CS-419 coursework).
Dataset credit: Paul Timothy Mooney / Kaggle.
