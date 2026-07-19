"""
Helper script to generate the 01_EDA.ipynb notebook file.
Run: python scripts/_write_eda_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(ROOT, "notebooks", "01_EDA.ipynb")

# ── Cell helpers ─────────────────────────────────────────────
def md(source: str):
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}

def code(source: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [source],
    }

# ── Cells ─────────────────────────────────────────────────────
cells = [
    md("""# 🌊 Flood Segmentation — Exploratory Data Analysis

**Project:** Flood Segmentation in Satellite Images Using Attention U-Net  
**Dataset:** FloodNet (post-Hurricane Harvey UAV imagery)

This notebook covers:
1. Dataset statistics (split sizes)
2. Sample image–mask pairs with overlays
3. Class distribution (flood vs. non-flood pixel ratio)
4. Pixel intensity distributions (RGB channels)
5. Augmentation preview
6. DataLoader smoke test
7. Model architecture summary
"""),

    code("""import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

import config
from datasets import FloodNetDataset, get_train_transforms, get_val_transforms
from utils import denormalize

os.makedirs("../results", exist_ok=True)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

print("Imports OK")
print(f"Device : {config.DEVICE}")
print(f"Train  : {config.TRAIN_IMG_DIR}")
"""),

    md("## 1. Dataset Split Sizes"),

    code("""def count_files(directory):
    p = Path(directory)
    if not p.exists():
        return 0
    return len([f for f in p.iterdir() if f.suffix.lower() in IMG_EXTS])

splits = {
    "Train": (config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR),
    "Val"  : (config.VAL_IMG_DIR,   config.VAL_MASK_DIR),
    "Test" : (config.TEST_IMG_DIR,  config.TEST_MASK_DIR),
}

print(f"{'Split':<10} {'Images':>10} {'Masks':>10}")
print("-" * 34)
total = 0
for name, (img_dir, msk_dir) in splits.items():
    n_i = count_files(img_dir)
    n_m = count_files(msk_dir)
    total += n_i
    ok = "[OK]  " if n_i == n_m and n_i > 0 else "[WARN]"
    print(f"{ok} {name:<6} {n_i:>10} {n_m:>10}")
print("-" * 34)
print(f"  TOTAL      {total:>10}")
if total == 0:
    print("\\n No data. Run: python scripts/generate_synthetic_data.py --n 100")
"""),

    md("## 2. Sample Image–Mask Pairs"),

    code("""def load_samples(img_dir, mask_dir, n=4):
    imgs  = sorted([p for p in Path(img_dir).glob("*")  if p.suffix.lower() in IMG_EXTS])[:n]
    masks = sorted([p for p in Path(mask_dir).glob("*") if p.suffix.lower() in IMG_EXTS])[:n]
    out = []
    for ip, mp in zip(imgs, masks):
        img  = cv2.cvtColor(cv2.imread(str(ip),  cv2.IMREAD_COLOR),  cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if img is not None and mask is not None:
            out.append((img, mask, ip.name))
    return out

samples = load_samples(config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR, n=4)

if samples:
    fig, axes = plt.subplots(len(samples), 3, figsize=(15, 4*len(samples)), squeeze=False)
    for row, (img, mask, name) in enumerate(samples):
        pct = (mask > 0).sum() / mask.size * 100
        ov  = img.copy()
        ov[mask > 0] = (0.6*ov[mask > 0] + 0.4*np.array([0,80,255],np.float32)).astype(np.uint8)
        axes[row,0].imshow(img);      axes[row,0].set_title(name[:28], fontsize=8); axes[row,0].axis("off")
        axes[row,1].imshow(mask, cmap="gray"); axes[row,1].set_title(f"Mask flood={pct:.1f}%", fontsize=8); axes[row,1].axis("off")
        axes[row,2].imshow(ov);       axes[row,2].set_title("Flood Overlay", fontsize=8); axes[row,2].axis("off")
    fig.suptitle("Train Set — Sample Image–Mask Pairs", fontsize=14, fontweight="bold")
    fig.tight_layout()
    plt.savefig("../results/eda_samples.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: results/eda_samples.png")
else:
    print("No samples. Populate data/train/ first.")
"""),

    md("## 3. Class Distribution (Flood vs. Non-Flood Pixels)"),

    code("""mask_paths = sorted([p for p in Path(config.TRAIN_MASK_DIR).glob("*") if p.suffix.lower() in IMG_EXTS])[:200]

if mask_paths:
    flood_px, total_px, pcts = 0, 0, []
    for mp in mask_paths:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None: continue
        n_f = (m > 0).sum()
        flood_px += n_f; total_px += m.size
        pcts.append(n_f / m.size * 100)

    overall = flood_px / total_px * 100 if total_px else 0

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].pie(
        [flood_px, total_px - flood_px],
        labels=[f"Flood {overall:.1f}%", f"Non-Flood {100-overall:.1f}%"],
        colors=["#0070e0","#5c8a3c"], explode=[0.05,0],
        autopct="%1.1f%%", startangle=90, textprops={"fontsize":12}
    )
    axes[0].set_title("Overall Pixel Class Distribution", fontsize=13, fontweight="bold")

    axes[1].hist(pcts, bins=30, color="#0070e0", edgecolor="white", alpha=0.85)
    axes[1].axvline(np.mean(pcts), color="red", linestyle="--", label=f"Mean={np.mean(pcts):.1f}%")
    axes[1].set_xlabel("Flood Pixel % per Image"); axes[1].set_ylabel("Images")
    axes[1].set_title("Per-Image Flood Distribution", fontsize=13, fontweight="bold")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.tight_layout()
    plt.savefig("../results/eda_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Analysed {len(pcts)} masks | Overall flood={overall:.2f}%")
    print(f"Per-image mean±std : {np.mean(pcts):.2f}% +- {np.std(pcts):.2f}%")
else:
    print("No masks found.")
"""),

    md("## 4. RGB Pixel Intensity Distributions"),

    code("""img_paths = sorted([p for p in Path(config.TRAIN_IMG_DIR).glob("*") if p.suffix.lower() in IMG_EXTS])[:50]

if img_paths:
    ch = [[], [], []]
    for ip in img_paths:
        img = cv2.cvtColor(cv2.imread(str(ip), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if img is None: continue
        for c in range(3):
            ch[c].extend(img[:,:,c].flatten().tolist())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for c, (ax, vals, color, name) in enumerate(zip(axes, ch,
            ["#e53935","#43a047","#1e88e5"], ["Red","Green","Blue"])):
        arr = np.array(vals)
        ax.hist(arr, bins=64, color=color, alpha=0.8, edgecolor="none")
        ax.axvline(arr.mean(), color="black", linestyle="--",
                   label=f"mu={arr.mean():.1f}  sd={arr.std():.1f}")
        ax.set_title(f"{name} Channel", fontsize=12, fontweight="bold")
        ax.set_xlabel("Pixel Value 0-255"); ax.set_ylabel("Count")
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

    fig.suptitle("RGB Channel Intensity Distributions (Train Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.savefig("../results/eda_pixel_intensity.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: results/eda_pixel_intensity.png")
else:
    print("No images found.")
"""),

    md("## 5. Augmentation Preview"),

    code("""train_tf  = get_train_transforms(512, 512)
img_list  = sorted([p for p in Path(config.TRAIN_IMG_DIR).glob("*")  if p.suffix.lower() in IMG_EXTS])
mask_list = sorted([p for p in Path(config.TRAIN_MASK_DIR).glob("*") if p.suffix.lower() in IMG_EXTS])

if img_list and mask_list:
    img  = cv2.cvtColor(cv2.imread(str(img_list[0]),  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = (cv2.imread(str(mask_list[0]), cv2.IMREAD_GRAYSCALE) > 0).astype(np.float32)

    N = 6
    fig, axes = plt.subplots(2, N, figsize=(3.5*N, 7), squeeze=False)
    for col in range(N):
        aug = train_tf(image=img, mask=mask)
        axes[0][col].imshow(denormalize(aug["image"])); axes[0][col].axis("off")
        axes[1][col].imshow(aug["mask"].numpy()*255, cmap="gray"); axes[1][col].axis("off")
    axes[0][0].set_ylabel("Augmented Image", fontsize=9, fontweight="bold")
    axes[1][0].set_ylabel("Augmented Mask",  fontsize=9, fontweight="bold")
    fig.suptitle("Training Augmentation Samples (6 random versions of same image)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.savefig("../results/eda_augmentations.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: results/eda_augmentations.png")
else:
    print("No data found.")
"""),

    md("## 6. DataLoader Smoke Test"),

    code("""from datasets import build_dataloaders

try:
    loaders = build_dataloaders(
        train_img_dir  = config.TRAIN_IMG_DIR,
        train_mask_dir = config.TRAIN_MASK_DIR,
        val_img_dir    = config.VAL_IMG_DIR,
        val_mask_dir   = config.VAL_MASK_DIR,
        img_h=256, img_w=256, batch_size=2, num_workers=0,
    )
    images, masks = next(iter(loaders["train"]))
    print("DataLoader smoke test PASSED")
    print(f"  Images shape : {tuple(images.shape)}")
    print(f"  Masks  shape : {tuple(masks.shape)}")
    print(f"  Images range : [{images.min():.3f}, {images.max():.3f}]")
    print(f"  Masks  range : [{masks.min():.3f}, {masks.max():.3f}]")
except RuntimeError as e:
    print(f"DataLoader test skipped: {e}")
    print("  Run: python scripts/generate_synthetic_data.py --n 50")
"""),

    md("## 7. Model Architecture Summary"),

    code("""import torch
from models import build_model

device = config.DEVICE
model  = build_model(device=device)

total     = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("=" * 50)
print("  Attention U-Net Architecture Summary")
print("=" * 50)
print(f"  Total parameters     : {total:>12,}")
print(f"  Trainable parameters : {trainable:>12,}")
print(f"  Model size (MB)      : {total * 4 / 1024**2:>10.1f}")
print("=" * 50)

dummy = torch.randn(1, 3, 512, 512).to(device)
with torch.no_grad():
    out = model(dummy)
print(f"  Input  : {tuple(dummy.shape)}")
print(f"  Output : {tuple(out.shape)}")
print("Forward pass PASSED")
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
