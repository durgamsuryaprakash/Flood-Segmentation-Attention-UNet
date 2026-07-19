"""
Helper script to generate the 02_Results_Analysis.ipynb notebook file.
Run: python scripts/_write_results_notebook.py
"""
import json
import os

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(ROOT, "notebooks", "02_Results_Analysis.ipynb")


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [source],
    }


cells = [
    md("""# 📊 Flood Segmentation — Results Analysis

**Project:** Flood Segmentation in Satellite Images Using Attention U-Net  

This notebook covers:
1. Training curve analysis (loss, IoU, Dice)
2. Evaluation metrics summary
3. Confusion matrix
4. Threshold sensitivity analysis
5. Prediction gallery from saved model
6. Error analysis (TP/FP/FN maps)
"""),

    code("""import os, sys, json
sys.path.insert(0, os.path.join(os.getcwd(), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

import config
from utils import denormalize, overlay_mask, get_device
from models import build_model
from datasets import FloodNetDataset, get_val_transforms

os.makedirs("../results", exist_ok=True)
device = get_device()
print("Setup OK | Device:", device)
"""),

    md("## 1. Training Curves"),

    code("""# Look for saved curve PNGs from training
results_dir = Path("../results")
curve_files = sorted(results_dir.glob("*_curve.png"))

if curve_files:
    n = len(curve_files)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 4), squeeze=False)
    for ax, cf in zip(axes[0], curve_files):
        img = plt.imread(str(cf))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(cf.stem.replace("_curve","").replace("_"," ").title(), fontsize=11)
    fig.suptitle("Training Metric Curves", fontsize=14, fontweight="bold")
    fig.tight_layout()
    plt.savefig("../results/combined_training_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Found {n} curve files")
else:
    print("No training curves found. Run python train.py first.")
    print("Displaying placeholder analysis...")
"""),

    md("## 2. Evaluation Metrics Summary"),

    code("""# Load evaluation JSON if exists
eval_files = list(Path("../results").glob("evaluation_*.json"))

if eval_files:
    for ef in eval_files:
        with open(ef) as f:
            metrics = json.load(f)
        split = ef.stem.replace("evaluation_","").upper()
        print(f"\\n{'='*50}")
        print(f"  Evaluation Results ({split})")
        print(f"{'='*50}")
        for k, v in metrics.items():
            bar_len = int(v * 30)
            bar = "█" * bar_len + "░" * (30 - bar_len)
            print(f"  {k:<20}: {v:.4f}  [{bar}]")
        print(f"{'='*50}")

    # Bar chart of best eval
    with open(eval_files[-1]) as f:
        metrics = json.load(f)

    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(metrics.keys())
    values = [metrics[k] for k in names]
    colors = ["#1e88e5","#43a047","#e53935","#fb8c00","#8e24aa","#00acc1"][:len(names)]

    bars = ax.barh(names, values, color=colors, edgecolor="white", height=0.6)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score", fontsize=12)
    ax.set_title(f"Evaluation Metrics — {eval_files[-1].stem.replace('evaluation_','').upper()} Set",
                 fontsize=14, fontweight="bold")
    ax.axvline(x=0.9, color="red", linestyle="--", alpha=0.5, label="0.9 target")
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=10)
    ax.legend(); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    plt.savefig("../results/metrics_bar_chart.png", dpi=150, bbox_inches="tight")
    plt.show()
else:
    print("No evaluation JSON found. Run: python evaluation.py --split test")
"""),

    md("## 3. Threshold Sensitivity Analysis"),

    code("""weights_path = config.BEST_MODEL_PATH
img_dir      = config.VAL_IMG_DIR
mask_dir     = config.VAL_MASK_DIR

if not os.path.exists(weights_path):
    print(f"Weights not found: {weights_path}")
    print("Run: python train.py")
else:
    model = build_model(
        in_channels  = config.IMAGE_CHANNELS,
        out_channels = config.NUM_CLASSES,
        features     = config.ENCODER_FEATURES,
        device       = str(device),
    )
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    print(f"Model loaded: {weights_path}")

    try:
        dataset = FloodNetDataset(
            img_dir   = img_dir,
            mask_dir  = mask_dir,
            transform = get_val_transforms(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        )
        # Sample 50 images max
        n_samples = min(50, len(dataset))
        thresholds = np.arange(0.1, 1.0, 0.05)

        all_probs, all_gt = [], []
        with torch.no_grad():
            for idx in range(n_samples):
                img_t, mask_t = dataset[idx]
                logit = model(img_t.unsqueeze(0).to(device))
                prob  = torch.sigmoid(logit).squeeze().cpu().numpy().flatten()
                gt    = mask_t.squeeze().numpy().flatten()
                all_probs.append(prob)
                all_gt.append(gt)

        all_probs = np.concatenate(all_probs)
        all_gt    = np.concatenate(all_gt)

        ious, dices = [], []
        for t in thresholds:
            pred = (all_probs > t).astype(float)
            inter = (pred * all_gt).sum()
            union = pred.sum() + all_gt.sum() - inter
            iou   = (inter + 1e-6) / (union + 1e-6)
            dice  = (2*inter + 1e-6) / (pred.sum() + all_gt.sum() + 1e-6)
            ious.append(iou); dices.append(dice)

        best_t = thresholds[np.argmax(ious)]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(thresholds, ious,  "b-o", label="IoU",  linewidth=2, markersize=5)
        ax.plot(thresholds, dices, "g-s", label="Dice", linewidth=2, markersize=5)
        ax.axvline(config.PREDICTION_THRESHOLD, color="red", linestyle="--", label=f"Config threshold={config.PREDICTION_THRESHOLD}")
        ax.axvline(best_t, color="orange", linestyle=":", label=f"Best IoU threshold={best_t:.2f}")
        ax.set_xlabel("Decision Threshold", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Threshold Sensitivity Analysis (Val Set)", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10); ax.grid(alpha=0.3)
        fig.tight_layout()
        plt.savefig("../results/threshold_analysis.png", dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Best threshold for IoU: {best_t:.2f} (IoU={max(ious):.4f})")
    except RuntimeError as e:
        print(f"Dataset error: {e}")
"""),

    md("## 4. Prediction Gallery"),

    code("""weights_path = config.BEST_MODEL_PATH
img_dir      = config.VAL_IMG_DIR
mask_dir     = config.VAL_MASK_DIR

if os.path.exists(weights_path):
    try:
        model = build_model(
            in_channels  = config.IMAGE_CHANNELS,
            out_channels = config.NUM_CLASSES,
            features     = config.ENCODER_FEATURES,
            device       = str(device),
        )
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        model.eval()

        dataset = FloodNetDataset(
            img_dir   = img_dir,
            mask_dir  = mask_dir,
            transform = get_val_transforms(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        )

        n = min(6, len(dataset))
        indices = np.linspace(0, len(dataset)-1, n, dtype=int)

        fig, axes = plt.subplots(4, n, figsize=(3.5*n, 14), squeeze=False)
        row_labels = ["Original", "Ground Truth", "Prediction", "Overlay"]

        with torch.no_grad():
            for col, idx in enumerate(indices):
                img_t, mask_t = dataset[idx]
                logit = model(img_t.unsqueeze(0).to(device))
                prob  = torch.sigmoid(logit).squeeze().cpu().numpy()
                pred  = (prob > config.PREDICTION_THRESHOLD).astype(np.uint8) * 255
                orig  = denormalize(img_t)
                gt    = mask_t.squeeze().numpy() * 255
                ov    = overlay_mask(orig, pred, alpha=0.45)

                for row, (rim, rcm) in enumerate(zip([orig, gt, pred, ov], [None,"gray","gray",None])):
                    ax = axes[row][col]
                    ax.imshow(rim, cmap=rcm); ax.axis("off")
                    if col == 0:
                        ax.set_ylabel(row_labels[row], fontsize=10, fontweight="bold")

        fig.suptitle("Prediction Gallery (Val Set)", fontsize=14, fontweight="bold")
        fig.tight_layout()
        plt.savefig("../results/results_gallery.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("Saved: results/results_gallery.png")
    except Exception as e:
        print(f"Error: {e}")
else:
    print(f"Weights not found: {weights_path}. Run python train.py first.")
"""),

    md("## 5. Error Analysis (TP / FP / FN Maps)"),

    code("""weights_path = config.BEST_MODEL_PATH

if os.path.exists(weights_path):
    try:
        model = build_model(
            in_channels  = config.IMAGE_CHANNELS,
            out_channels = config.NUM_CLASSES,
            features     = config.ENCODER_FEATURES,
            device       = str(device),
        )
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        model.eval()

        dataset = FloodNetDataset(
            img_dir   = config.VAL_IMG_DIR,
            mask_dir  = config.VAL_MASK_DIR,
            transform = get_val_transforms(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        )

        n = min(4, len(dataset))
        indices = np.linspace(0, len(dataset)-1, n, dtype=int)

        fig, axes = plt.subplots(4, n, figsize=(3.5*n, 14), squeeze=False)
        row_labels = ["Original", "Ground Truth", "Prediction", "TP/FP/FN Map"]

        with torch.no_grad():
            for col, idx in enumerate(indices):
                img_t, mask_t = dataset[idx]
                logit = model(img_t.unsqueeze(0).to(device))
                prob  = torch.sigmoid(logit).squeeze().cpu().numpy()
                pred  = (prob > config.PREDICTION_THRESHOLD).astype(np.uint8)
                gt    = mask_t.squeeze().numpy().astype(np.uint8)

                tp = (pred==1) & (gt==1)
                fp = (pred==1) & (gt==0)
                fn = (pred==0) & (gt==1)

                diff = np.zeros((*gt.shape, 3), dtype=np.uint8)
                diff[tp] = [0, 200, 0]
                diff[fp] = [220, 0, 0]
                diff[fn] = [0, 0, 220]

                orig = denormalize(img_t)
                for row, (rim, rcm) in enumerate(zip(
                    [orig, gt*255, pred*255, diff],
                    [None, "gray", "gray", None]
                )):
                    ax = axes[row][col]
                    ax.imshow(rim, cmap=rcm); ax.axis("off")
                    if col == 0:
                        ax.set_ylabel(row_labels[row], fontsize=10, fontweight="bold")

        from matplotlib.patches import Patch
        legend = [
            Patch(facecolor=[0,200/255,0],   label="TP - Correct Flood"),
            Patch(facecolor=[220/255,0,0],   label="FP - False Alarm"),
            Patch(facecolor=[0,0,220/255],   label="FN - Missed Flood"),
        ]
        fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=10)
        fig.suptitle("Error Analysis: TP / FP / FN Maps", fontsize=13, fontweight="bold")
        fig.tight_layout()
        plt.savefig("../results/error_analysis.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("Saved: results/error_analysis.png")
    except Exception as e:
        print(f"Error: {e}")
else:
    print(f"Weights not found: {weights_path}. Run python train.py first.")
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Written: {NB_PATH}")
