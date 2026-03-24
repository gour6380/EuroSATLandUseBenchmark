# EuroSAT Land Use Benchmark

> Benchmark study for EuroSAT land-use classification across multiple Sentinel-2 band configurations, reaching 98.60% test accuracy with pretrained ResNet-50 and test-time augmentation.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](#tech-stack)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](#tech-stack)
[![Workflow](https://img.shields.io/badge/Workflow-Notebook--First-green.svg)](#how-to-run)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)](#results)

## Overview

This project benchmarks deep learning approaches for EuroSAT land-use classification using Sentinel-2 satellite imagery. It compares simple baselines, transfer learning, and post-hoc enhancement techniques across RGB, full multispectral, color-infrared, and SWIR band configurations.

The repository is organized around four Jupyter notebooks supported by reusable PyTorch modules for dataset loading, augmentation, training, evaluation, test-time augmentation, Grad-CAM, and error analysis. The strongest final result is **98.60% test accuracy** using **ImageNet-pretrained ResNet-50 on RGB input with test-time augmentation**, slightly exceeding the cited literature benchmark of 98.57%.

## Key Features

### Core Capabilities

- **Multi-band benchmarking**: Evaluates `RGB`, `ALL`, `CI`, and `SWIR` Sentinel-2 band configurations.
- **Model comparison pipeline**: Compares MLP, SimpleCNN, ResNet-50, and a simplified hybrid CNN-attention model.
- **Notebook-driven experimentation**: Separates EDA, baseline training, transfer learning, and final enhancement into clear phases.

### Advanced Features

- **Balanced split generation**: Uses class-balanced train and validation splits while preserving an imbalanced test set for realistic evaluation.
- **Post-training analysis**: Includes test-time augmentation, Grad-CAM visualizations, confusion analysis, and misclassification inspection.

## Problem Statement

Given a 64x64 Sentinel-2 image tile, classify it into one of 10 EuroSAT land-use categories such as `Forest`, `AnnualCrop`, `Residential`, `River`, and `SeaLake`.

This is challenging because satellite imagery differs from natural-image benchmarks, some classes have very similar vegetation signatures, and the project must test whether added spectral information beats RGB transfer learning in practice.

## Objectives

- Build strong baseline models for EuroSAT classification.
- Compare RGB and multispectral band combinations under a common training pipeline.
- Measure the value of transfer learning against training from scratch.
- Analyze failure modes and model attention after training.

## Results

| Metric | Value |
|--------|-------|
| Classical baseline (Random Forest on spectral means) | 76.60% accuracy |
| Best Phase 1 baseline | SimpleCNN ALL at 95.90% accuracy |
| Best Phase 2 model | ResNet-50 RGB at 98.31% accuracy |
| Final enhanced model | ResNet-50 RGB + TTA at 98.60% accuracy |

Interpretation:

- Best model/system: **Pretrained ResNet-50 on RGB with 5-view TTA**
- Main takeaway: **RGB transfer learning outperformed non-pretrained multispectral training in this setup**
- Limitation: **Dataset paths are hardcoded in notebooks and the best checkpoint is not versioned in the repository**

### Selected Benchmark Table

| Model | Bands | Pretrained | Accuracy | F1-Score |
|------|-------|------------|----------|----------|
| MLP | RGB | No | 59.70% | 55.12% |
| MLP | ALL | No | 72.97% | 68.42% |
| SimpleCNN | ALL | No | 95.90% | 94.67% |
| ResNet-50 | RGB | Yes | 98.31% | 97.87% |
| ResNet-50 | ALL | No | 97.31% | 96.60% |
| SimplifiedMaxViT | ALL | No | 97.49% | 96.83% |
| ResNet-50 RGB + TTA | RGB | Yes | 98.60% | 98.60% |

## Demo / Outputs

Real outputs included in this repository:

- Notebook workflows in `notebooks/`
- Phase result summaries in `results/phase1_results.csv` and `results/phase2_results.csv`
- Comparison plots in `results/phase1_accuracy_comparison.png` and `results/phase2_accuracy_comparison.png`
- Final evaluation artifacts in `results/confusion_matrix.png`, `results/misclassified_samples.png`, `results/tta_results.pt`, and `results/error_analysis.pt`
- Grad-CAM visualizations in `results/gradcam/`
- Final project report in [`capstone_report.pdf`](capstone_report.pdf)

## Tech Stack

**Languages & Tools**

- Python
- Jupyter Notebook
- Git and GitHub
- AWS-hosted notebook or GPU environment

**Libraries / Frameworks**

- PyTorch and torchvision
- rasterio
- NumPy and pandas
- scikit-learn
- matplotlib and seaborn
- tqdm
- OpenCV (`cv2`)
- `timm` for MaxViT experiments

## Project Structure

```text
EuroSATLandUseBenchmark/
├── README.md
├── capstone_report.pdf
├── proposal.pdf
├── models/
│   ├── __init__.py
│   ├── maxvit.py
│   ├── mlp.py
│   ├── resnet.py
│   └── simple_cnn.py
├── notebooks/
│   ├── 0 EDA.ipynb
│   ├── 1 Baseline_models.ipynb
│   ├── 2 Transfer_learning.ipynb
│   └── 3 Model_enhancement.ipynb
├── results/
│   ├── confusion_matrix.png
│   ├── gradcam/
│   ├── misclassified_samples.png
│   ├── phase1_accuracy_comparison.png
│   ├── phase1_results.csv
│   ├── phase2_accuracy_comparison.png
│   ├── phase2_results.csv
└── utils/
    ├── __init__.py
    ├── dataset.py
    ├── error_analysis.py
    ├── gradcam.py
    ├── notebook_setup.py
    ├── training.py
    ├── transforms.py
    ├── tta.py
    └── utils.py
```

## File Guide

| File / Folder | Purpose |
|---------------|---------|
| `notebooks/0 EDA.ipynb` | Exploratory data analysis and classical Random Forest baseline |
| `notebooks/1 Baseline_models.ipynb` | Phase 1 training for MLP and SimpleCNN |
| `notebooks/2 Transfer_learning.ipynb` | Phase 2 training for ResNet-50 and SimplifiedMaxViT |
| `notebooks/3 Model_enhancement.ipynb` | TTA, Grad-CAM, and error analysis for the best model |
| `models/` | Reusable model definitions |
| `utils/` | Dataset loading, transforms, training loops, and analysis utilities |
| `results/` | Saved result tables, plots, and post-training analysis artifacts |
| `capstone_report.pdf` | Final written project report |

## Dataset

- **Dataset name:** EuroSAT
- **Source:** [EuroSAT dataset](http://madm.dfki.de/downloads)
- **Size:** 27,000 labeled Sentinel-2 image patches
- **Input shape:** 64x64 pixels with up to 13 spectral bands
- **Target labels:** 10 land-use classes
- **Split used in code:** 14,000 train / 3,000 validation / 10,597 test
- **Usage note:** The dataset is not stored in this repository. Download it separately and place it on your AWS instance or notebook environment.

## Methodology

1. Inspect class balance, spectral signatures, vegetation indices, and PCA structure in the EDA notebook.
2. Build balanced train and validation splits from the class minimum while keeping the remaining test data imbalanced.
3. Train baseline models from scratch on multiple band configurations.
4. Run transfer learning experiments with ResNet-50 and hybrid CNN-attention modeling.
5. Evaluate all models on the held-out test set with accuracy, precision, recall, F1-score, and confusion matrices.
6. Apply test-time augmentation and interpret the best model with Grad-CAM and error analysis.

## Architecture / Pipeline

```text
EuroSAT .tif tiles
-> Band selection and normalization
-> Balanced train/validation loaders
-> Model training (MLP / SimpleCNN / ResNet-50 / SimplifiedMaxViT)
-> Held-out test evaluation
-> TTA / Grad-CAM / error analysis
-> Saved results and report artifacts
```

## Setup

### Prerequisites

- Python 3.9+
- JupyterLab or Jupyter Notebook
- AWS environment recommended for training; GPU is strongly recommended for Phase 2

### Installation

```bash
pip3 install torch torchvision rasterio timm tqdm scikit-learn numpy pandas matplotlib seaborn opencv-python jupyterlab
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/gour6380/EuroSATLandUseBenchmark.git
cd EuroSATLandUseBenchmark
```

### 2. Download and place the dataset

Download EuroSAT from the official source and place the extracted `EuroSATallBands` directory somewhere accessible in your AWS environment.

### 3. Update dataset paths in the notebooks

The notebooks currently use local absolute paths. Replace them with your AWS path before running:

- `notebooks/0 EDA.ipynb`: `EUROSAT_ROOT` and `EUROSAT_ALL`
- `notebooks/1 Baseline_models.ipynb`: `DATA_ROOT`
- `notebooks/2 Transfer_learning.ipynb`: `DATA_ROOT`
- `notebooks/3 Model_enhancement.ipynb`: `DATASET_ROOT`

### 4. Launch Jupyter

```bash
jupyter lab
```

### 5. Run the workflow in order

1. `notebooks/0 EDA.ipynb`
2. `notebooks/1 Baseline_models.ipynb`
3. `notebooks/2 Transfer_learning.ipynb`
4. `notebooks/3 Model_enhancement.ipynb`

Notes:

- Phase 3 expects the best `ResNet50_RGB_best.pth` checkpoint to be available locally under `checkpoints/`.
- If you do not already have that checkpoint, run Phase 2 first to generate it.

## Configuration

- **Band configurations:** `RGB`, `ALL`, `CI`, `SWIR`
- **Phase 1 defaults:** batch size `64`, epochs `30`, learning rate `1e-3`, patience `10`
- **Phase 2 defaults:** batch size `64`, epochs `30`, learning rate `1e-4` for pretrained RGB ResNet and `1e-3` for from-scratch runs
- **Device handling:** utility code auto-detects available hardware; on AWS this will typically resolve to `cuda` or `cpu`

## Expected Outcome

Running the notebooks produces benchmark tables, comparison plots, and final analysis artifacts in `results/`.

### Outcome Files Produced

| File / Folder | What It Contains | Why It Matters |
|---------------|------------------|----------------|
| `results/phase1_results.csv` | Phase 1 benchmark summary | Baseline comparison across MLP and SimpleCNN |
| `results/phase2_results.csv` | Phase 2 benchmark summary | Transfer-learning comparison across architectures and band settings |
| `results/phase1_accuracy_comparison.png` | Phase 1 accuracy chart | Quick visual comparison of baseline performance |
| `results/phase2_accuracy_comparison.png` | Phase 2 accuracy chart | Quick visual comparison of transfer-learning performance |
| `results/tta_results.pt` | Standard vs TTA evaluation results | Confirms the final performance boost from test-time augmentation |
| `results/error_analysis.pt` | Structured error analysis output | Preserves top confusions and per-class analysis |
| `results/confusion_matrix.png` | Final confusion matrix visualization | Shows where the best model still fails |
| `results/misclassified_samples.png` | Grid of failure examples | Helps inspect difficult classes qualitatively |
| `results/gradcam/` | Grad-CAM image set | Visualizes model attention on test samples |

## Example Commands

```bash
pip3 install torch torchvision rasterio timm tqdm scikit-learn numpy pandas matplotlib seaborn opencv-python jupyterlab
jupyter lab
```

## Limitations

- The workflow is notebook-first and does not yet provide script-based training or evaluation entrypoints.
- Dataset paths are hardcoded in the notebooks and must be updated manually.
- A `requirements.txt` file is not included yet.
- The best model checkpoint is not stored in the repository.
- MaxViT support depends on `timm`, and the simplified attention approach still trails the best pretrained ResNet result.

## Future Improvements

- Replace hardcoded paths with config files or environment variables.
- Add `requirements.txt` and scriptable training/evaluation entrypoints.
- Version checkpoints and document a cleaner inference workflow.
- Explore self-supervised multispectral pretraining for 13-band inputs.
- Add AWS-focused automation for reproducible training runs.

## Acknowledgements

- EuroSAT dataset and benchmark paper by Helber et al.
- ESA Copernicus Sentinel-2 imagery program
- Udacity Machine Learning Engineer Nanodegree capstone framework

## License

This repository currently does not include an open-source license file.
