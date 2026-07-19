"""
visualization.py — Comprehensive Result Visualization
Flood Segmentation using Attention U-Net

Generates:
  • Training curves (loss, IoU, Dice, LR)
  • Prediction gallery
  • Ground truth vs prediction comparison grid
  • Difference / error maps
  • Confidence probability heat-maps

Usage:
  python visualization.py
  python visualization.py --split test --n 16
"""

import os
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from tqdm import tqdm

import config
from utils    import get_device, denormalize, overlay_mask
from models   import build_model
from datasets import FloodNetDataset, get_val_transforms


# ─────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Visualise Flood Segmentation Results")
    parser.add_argument("--split",   type=str, default="val",
                        choices=["train", "val", "test"])
    parser.add_argument("--weights", type=str, default=config.BEST_MODEL_PATH)
    parser.add_argument("--n",       type=int, default=8,
                        help="Number of samples to visualise")
    parser.add_argument("--output",  type=str, default=config.RESULTS_DIR)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# COLOUR MAP
# ─────────────────────────────────────────────────────────────
FLOOD_CMAP = LinearSegmentedColormap.from_list(
    "flood", ["#0a0a2a", "#003580", "#0070e0", "#00cfff", "#ffffff"]
)


# ─────────────────────────────────────────────────────────────
# TRAINING CURVE PLOTS (from log JSON if present)
# ─────────────────────────────────────────────────────────────
def plot_all_curves(results_dir: str, output_dir: str) -> None:
    """Read *_curve.png files and re-save a combined figure."""
    curve_files = list(Path(results_dir).glob("*_curve.png"))
    if not curve_files:
        print("[Visualization] No curve files found in results/. Run training first.")
        return

    n = len(curve_files)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, cf in zip(axes, curve_files):
        img = plt.imread(str(cf))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(cf.stem.replace("_curve", "").replace("_", " ").title())

    fig.suptitle("Training Metric Curves", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = os.path.join(output_dir, "combined_curves.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualization] Combined curves → {out_path}")


# ─────────────────────────────────────────────────────────────
# PREDICTION GALLERY
# ─────────────────────────────────────────────────────────────
def generate_prediction_gallery(
    model   : torch.nn.Module,
    dataset : FloodNetDataset,
    device  : torch.device,
    n       : int,
    output_dir: str,
) -> None:
    """
    Create a grid showing:
      Row 1: Original images
      Row 2: Ground truth masks
      Row 3: Predicted probability maps
      Row 4: Binary predictions
      Row 5: Overlay (pred on original)
    """
    model.eval()
    n = min(n, len(dataset))
    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    fig, axes = plt.subplots(5, n, figsize=(3.5 * n, 18), squeeze=False)
    row_labels = ["Original", "Ground Truth", "Probability", "Prediction", "Overlay"]

    with torch.no_grad():
        for col, idx in enumerate(indices):
            img_tensor, mask_tensor = dataset[idx]
            img_batch  = img_tensor.unsqueeze(0).to(device)
            logits     = model(img_batch)
            prob       = torch.sigmoid(logits).squeeze().cpu().numpy()
            binary     = (prob > config.PREDICTION_THRESHOLD).astype(np.uint8) * 255

            orig_np    = denormalize(img_tensor)
            gt_np      = mask_tensor.squeeze().numpy() * 255
            ov_np      = overlay_mask(orig_np, binary, alpha=0.45)

            row_imgs  = [orig_np, gt_np, prob, binary, ov_np]
            row_cmaps = [None, "gray", FLOOD_CMAP, "gray", None]

            for row, (r_img, r_cmap) in enumerate(zip(row_imgs, row_cmaps)):
                ax = axes[row][col]
                ax.imshow(r_img, cmap=r_cmap,
                          vmin=0 if r_cmap else None,
                          vmax=1 if r_cmap == FLOOD_CMAP else None)
                ax.axis("off")
                if col == 0:
                    ax.set_ylabel(row_labels[row], fontsize=10, fontweight="bold")

    fig.suptitle(f"Prediction Gallery ({n} samples)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = os.path.join(output_dir, "prediction_gallery.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualization] Gallery saved → {out_path}")


# ─────────────────────────────────────────────────────────────
# DIFFERENCE MAPS
# ─────────────────────────────────────────────────────────────
def generate_difference_maps(
    model     : torch.nn.Module,
    dataset   : FloodNetDataset,
    device    : torch.device,
    n         : int,
    output_dir: str,
) -> None:
    """
    Visualise TP / FP / FN for each sample.
    TP → green, FP → red, FN → blue
    """
    model.eval()
    n = min(n, len(dataset))
    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    fig, axes = plt.subplots(3, n, figsize=(3.5 * n, 10), squeeze=False)

    with torch.no_grad():
        for col, idx in enumerate(indices):
            img_tensor, mask_tensor = dataset[idx]
            gt = mask_tensor.squeeze().numpy().astype(np.uint8)   # 0 or 1

            img_batch = img_tensor.unsqueeze(0).to(device)
            logits    = model(img_batch)
            prob      = torch.sigmoid(logits).squeeze().cpu().numpy()
            pred      = (prob > config.PREDICTION_THRESHOLD).astype(np.uint8)

            # TP / FP / FN
            tp = (pred == 1) & (gt == 1)
            fp = (pred == 1) & (gt == 0)
            fn = (pred == 0) & (gt == 1)

            diff_map = np.zeros((*gt.shape, 3), dtype=np.uint8)
            diff_map[tp] = [0, 200, 0]      # green
            diff_map[fp] = [220, 0, 0]      # red
            diff_map[fn] = [0, 0, 220]      # blue

            orig_np = denormalize(img_tensor)

            for row, (r_img, title) in enumerate([
                (orig_np, "Original"),
                (gt * 255, "Ground Truth"),
                (diff_map, "TP/FP/FN"),
            ]):
                ax = axes[row][col]
                ax.imshow(r_img, cmap="gray" if r_img.ndim == 2 else None)
                ax.axis("off")
                if col == 0:
                    ax.set_ylabel(title, fontsize=9, fontweight="bold")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=[0, 200/255, 0],    label="TP (Correct Flood)"),
        Patch(facecolor=[220/255, 0, 0],    label="FP (False Alarm)"),
        Patch(facecolor=[0, 0, 220/255],    label="FN (Missed Flood)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Error Analysis: TP / FP / FN Maps", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = os.path.join(output_dir, "difference_maps.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualization] Difference maps → {out_path}")


# ─────────────────────────────────────────────────────────────
# CONFIDENCE HEAT-MAPS
# ─────────────────────────────────────────────────────────────
def generate_confidence_heatmaps(
    model     : torch.nn.Module,
    dataset   : FloodNetDataset,
    device    : torch.device,
    n         : int,
    output_dir: str,
) -> None:
    model.eval()
    n = min(n, len(dataset))
    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    fig, axes = plt.subplots(2, n, figsize=(3.5 * n, 7), squeeze=False)

    with torch.no_grad():
        for col, idx in enumerate(indices):
            img_tensor, _ = dataset[idx]
            img_batch = img_tensor.unsqueeze(0).to(device)
            logits    = model(img_batch)
            prob      = torch.sigmoid(logits).squeeze().cpu().numpy()

            orig_np = denormalize(img_tensor)
            axes[0][col].imshow(orig_np)
            axes[0][col].axis("off")
            if col == 0:
                axes[0][col].set_ylabel("Original", fontsize=9, fontweight="bold")

            im = axes[1][col].imshow(prob, cmap="hot", vmin=0, vmax=1)
            axes[1][col].axis("off")
            if col == 0:
                axes[1][col].set_ylabel("Flood Prob.", fontsize=9, fontweight="bold")

    plt.colorbar(im, ax=axes[1][-1], fraction=0.046, pad=0.04)
    fig.suptitle("Flood Probability Heat-Maps", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = os.path.join(output_dir, "confidence_heatmaps.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualization] Heatmaps → {out_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = get_device()
    os.makedirs(args.output, exist_ok=True)

    # Training curves (if available)
    plot_all_curves(config.RESULTS_DIR, args.output)

    # Load model
    model = build_model(
        in_channels  = config.IMAGE_CHANNELS,
        out_channels = config.NUM_CLASSES,
        features     = config.ENCODER_FEATURES,
        device       = str(device),
    )
    if not os.path.exists(args.weights):
        print(f"[Visualization] Weights not found: {args.weights}")
        print("[Visualization] Skipping prediction visuals — train the model first.")
        return

    ckpt       = torch.load(args.weights, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    # Dataset
    split_dirs = {
        "train": (config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR),
        "val"  : (config.VAL_IMG_DIR,   config.VAL_MASK_DIR),
        "test" : (config.TEST_IMG_DIR,  config.TEST_MASK_DIR),
    }
    img_dir, mask_dir = split_dirs[args.split]

    try:
        dataset = FloodNetDataset(
            img_dir   = img_dir,
            mask_dir  = mask_dir,
            transform = get_val_transforms(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        )
    except RuntimeError as e:
        print(f"[Visualization] Dataset error: {e}")
        return

    # Generate visualisations
    generate_prediction_gallery(model, dataset, device, args.n, args.output)
    generate_difference_maps   (model, dataset, device, args.n, args.output)
    generate_confidence_heatmaps(model, dataset, device, args.n, args.output)

    print(f"\n[Visualization] All figures saved to: {args.output}")


if __name__ == "__main__":
    main()
