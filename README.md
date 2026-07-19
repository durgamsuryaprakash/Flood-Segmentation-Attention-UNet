# 🌊 Flood Segmentation in Satellite Images Using Attention U-Net

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![QuickStart](https://img.shields.io/badge/QuickStart-Guide-orange.svg)](QUICKSTART.md)

> **Production-ready deep learning project for binary flood segmentation in post-disaster satellite imagery using Attention U-Net architecture.**

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dataset Setup](#dataset-setup)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Training](#training)
- [Inference & Prediction](#inference--prediction)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Results](#results)
- [Troubleshooting](#troubleshooting)

---

## 🌍 Project Overview

Flood disasters cause devastating damage worldwide. This project implements a complete **AI pipeline** for automatically identifying flooded regions in post-hurricane satellite imagery using **Attention U-Net** — a state-of-the-art semantic segmentation architecture.

### Key Features
- ✅ Full **Attention U-Net** with attention gates, encoder/decoder, skip connections
- ✅ **FloodNet Dataset** integration (post-hurricane aerial images)
- ✅ Mixed Precision Training (AMP) for faster GPU training
- ✅ Complete augmentation pipeline with **Albumentations**
- ✅ Dice + BCE combined loss function
- ✅ Early stopping, cosine LR scheduling
- ✅ TensorBoard logging
- ✅ Checkpoint save/resume
- ✅ Batch prediction with overlay visualizations
- ✅ Automatic CPU/GPU detection

---

## 🧠 Architecture

### Attention U-Net
```
Input (3×512×512)
    │
    ├── Encoder Block 1 → [64, H/2, W/2]  ──────────────────────┐
    ├── Encoder Block 2 → [128, H/4, W/4] ──────────────────┐   │
    ├── Encoder Block 3 → [256, H/8, W/8] ──────────────┐   │   │
    ├── Encoder Block 4 → [512, H/16,W/16]──────────┐   │   │   │
    │                                                │   │   │   │
    └── Bottleneck     → [1024, H/32,W/32]          │   │   │   │
                                                     ↓   ↓   ↓   ↓
    ┌── Decoder Block 4 ← AttentionGate(g,s4) ──────┘   │   │   │
    ├── Decoder Block 3 ← AttentionGate(g,s3) ──────────┘   │   │
    ├── Decoder Block 2 ← AttentionGate(g,s2) ──────────────┘   │
    └── Decoder Block 1 ← AttentionGate(g,s1) ──────────────────┘
            │
    Output Conv (1×H×W) → Sigmoid → Flood Probability Map
```

### Attention Gate
The attention gate adaptively suppresses irrelevant background activations and focuses on target flood structures:
```
g (gating signal from decoder)
x (skip connection from encoder)
    ↓
Wg(g) + Wx(x) → ReLU → ψ(·) → Sigmoid → α
    ↓
x × α   [attended feature map]
```

---

## 📁 Project Structure

```
Flood-Segmentation-Attention-UNet/
├── config.py                 ← Central configuration (hyperparams, paths)
├── train.py                  ← Main training script
├── predict.py                ← Batch prediction on image folder
├── inference.py              ← Single-image inference with visualization
├── evaluation.py             ← Model evaluation & report generation
├── visualization.py          ← Training curves & prediction gallery
├── utils.py                  ← Utilities (logging, seeding, checkpoints)
├── requirements.txt          ← Python dependencies
│
├── models/
│   └── attention_unet.py     ← Attention U-Net architecture
│
├── datasets/
│   └── floodnet_dataset.py   ← Dataset class + DataLoader factory
│
├── losses/
│   └── loss_functions.py     ← Dice, BCE, Combined losses
│
├── metrics/
│   └── segmentation_metrics.py ← IoU, Dice, Precision, Recall, F1, PA
│
├── data/
│   ├── train/
│   │   ├── images/           ← ⬅ Place training satellite images here
│   │   └── masks/            ← ⬅ Place training flood masks here
│   ├── val/
│   │   ├── images/           ← ⬅ Place validation images here
│   │   └── masks/            ← ⬅ Place validation masks here
│   └── test/
│       ├── images/           ← ⬅ Place test images here
│       └── masks/            ← ⬅ Place test masks here
│
├── weights/                  ← Best model saved here (best_model.pth)
├── checkpoints/              ← Periodic + last checkpoints
├── outputs/                  ← Batch prediction masks
├── results/                  ← Visualizations, curves, evaluation reports
├── logs/                     ← Training logs + TensorBoard
├── notebooks/
│   └── 01_EDA.ipynb          ← Exploratory data analysis
├── scripts/
│   ├── download_floodnet.py  ← Dataset setup instructions
│   ├── verify_setup.py       ← Environment verification
│   ├── generate_synthetic_data.py ← Quick-test synthetic data
│   └── run_pipeline.py       ← One-command end-to-end demo
└── docs/
    ├── ARCHITECTURE.md       ← Detailed architecture reference
    ├── PROJECT_EXPLANATION.md ← Faculty presentation guide
    └── VIVA_QA.md            ← 40+ viva questions with answers
```

---

## 📦 Dataset Setup

### FloodNet Dataset
FloodNet is a high-resolution post-Hurricane Harvey aerial imagery dataset.

**Download from:** https://github.com/BinaLab/FloodNet-Supervised_v1.0

After downloading, place files as follows:

| Split | Images | Masks |
|-------|--------|-------|
| Train | `data/train/images/` | `data/train/masks/` |
| Val   | `data/val/images/`   | `data/val/masks/`   |
| Test  | `data/test/images/`  | `data/test/masks/`  |

**Note:** Masks must be single-channel (grayscale) images where flood pixels are non-zero.

### Quick Test with Synthetic Data
If you don't have the dataset yet, generate synthetic data to test the pipeline:
```bash
python scripts/generate_synthetic_data.py --n 100 --size 256
```

---

## ⚙️ Installation

```bash
# 1. Clone repository (or open in VS Code)
cd Flood-Segmentation-Attention-UNet

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. For GPU support (CUDA 11.8):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 5. Verify setup
python scripts/verify_setup.py
```

---

## 🚀 Quick Start

```bash
# Step 1: Generate synthetic data (skip if using FloodNet)
python scripts/generate_synthetic_data.py --n 50

# Step 2: Train the model
python train.py --epochs 30 --batch 4

# Step 3: Run predictions
python predict.py --input data/test/images --output outputs/ --overlay

# Step 4: Evaluate
python evaluation.py --split test

# Step 5: Visualize results
python visualization.py --split test --n 8
```

## 🧾 Streamlit Demo (Interactive)

Launch the lightweight demo UI to try single-image inference and optional evaluation with a ground-truth mask:

```bash
# From project root
pip install -r requirements.txt
streamlit run streamlit_app.py --server.headless true --server.port 8501
```

Features of the demo:
- Upload a satellite image (PNG/JPG/TIFF)
- Optional: upload a ground-truth mask for evaluation
- Shows: probability map, binary mask, flood overlay, inference time, flood coverage
- Downloads: binary mask, overlay, probability heatmap, raw probability (.npy)

Note: If you upload a ground-truth mask, the app attempts a quick heuristic check to verify it belongs to the same image. If verification is inconclusive the UI will display a clear warning:
"Evaluation metrics (Dice, IoU, Precision, Recall, F1, Pixel Accuracy) are only valid when the uploaded ground truth mask belongs to the same satellite image." 

Add screenshots to `results/` and update these links:
- `results/overlay_gallery.png` ← example overlays
- `results/metrics_bar.png`     ← example metrics

---

## 🏋️ Training

```bash
# Basic training
python train.py

# Custom hyperparameters
python train.py --epochs 100 --batch 8 --lr 0.0001 --loss combined

# Resume from checkpoint
python train.py --resume

# Train without mixed precision (CPU)
python train.py --no-amp

# Monitor with TensorBoard
tensorboard --logdir logs/tensorboard
```

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 100 | Number of training epochs |
| `--batch` | 4 | Batch size |
| `--lr` | 1e-4 | Initial learning rate |
| `--loss` | combined | Loss: `dice`, `bce`, `combined` |
| `--resume` | False | Resume from last checkpoint |
| `--no-amp` | False | Disable mixed precision |

---

## 🔍 Inference & Prediction

```bash
# Single image inference (saves 4-panel visualization)
python inference.py --image data/test/images/sample.png

# Batch prediction (entire folder)
python predict.py --input data/test/images --output outputs/

# Batch prediction with overlays
python predict.py --input data/test/images --output outputs/ --overlay

# Custom threshold
python inference.py --image sample.png --threshold 0.4
```

---

## 📊 Evaluation

```bash
# Evaluate on test split
python evaluation.py --split test

# Evaluate on validation split
python evaluation.py --split val

# Evaluate with specific weights
python evaluation.py --split test --weights weights/best_model.pth
```

Generates `results/evaluation_test.txt` and `results/evaluation_test.json` with:
- IoU (Jaccard Index)
- Dice Score
- Precision
- Recall
- F1 Score
- Pixel Accuracy

---

## 🎨 Visualization

```bash
# Generate all visualizations from test split
python visualization.py --split test --n 8

# Generates:
#   results/combined_curves.png       ← Training metric curves
#   results/prediction_gallery.png    ← 5-row prediction gallery
#   results/difference_maps.png       ← TP/FP/FN error analysis
#   results/confidence_heatmaps.png   ← Probability heat-maps
```

---

## 📈 Results

| Metric | Expected (FloodNet) |
|--------|---------------------|
| IoU | ~0.82 |
| Dice Score | ~0.90 |
| Precision | ~0.89 |
| Recall | ~0.91 |
| F1 Score | ~0.90 |
| Pixel Accuracy | ~0.96 |

*Results vary with dataset size and training duration.*

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| `CUDA out of memory` | Reduce `--batch` size or image size in `config.py` |
| `No images found` | Populate `data/` directories or run `generate_synthetic_data.py` |
| `FileNotFoundError: weights` | Run `python train.py` first |
| `Import error: albumentations` | Run `pip install albumentations` |
| `NaN loss during training` | Reduce learning rate or enable gradient clipping |
| Slow training on CPU | Expected; reduce image size to 256×256 in `config.py` |
| Checkpoint loading error | Ensure same model architecture as when saved |

---

## 📚 References

1. Oktay et al., **"Attention U-Net: Learning Where to Look for the Pancreas"**, MIDL 2018
2. Ronneberger et al., **"U-Net: Convolutional Networks for Biomedical Image Segmentation"**, MICCAI 2015
3. Rahnemoonfar et al., **"FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding"**, IEEE Access 2021

---

## 🤝 Acknowledgements
- FloodNet dataset creators at Stony Brook University
- PyTorch and Albumentations open-source communities
