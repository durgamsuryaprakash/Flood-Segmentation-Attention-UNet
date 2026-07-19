"""
inference.py — Single-Image Inference Script
Flood Segmentation using Attention U-Net

Usage:
  python inference.py --image path/to/image.png
  python inference.py --image path/to/image.png --output results/pred.png
"""

import os
import sys
import argparse

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from utils    import get_device, denormalize, overlay_mask
from models   import build_model
from datasets import get_val_transforms


# ─────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Single-image Flood Segmentation Inference")
    parser.add_argument("--image",     type=str, required=True,
                        help="Path to input satellite image")
    parser.add_argument("--output",    type=str, default=None,
                        help="Path to save result figure (default: results/inference_result.png)")
    parser.add_argument("--weights",   type=str, default=config.BEST_MODEL_PATH,
                        help="Path to model weights")
    parser.add_argument("--threshold", type=float, default=config.PREDICTION_THRESHOLD,
                        help="Prediction threshold")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────
def run_inference(
    image_path : str,
    weights    : str,
    threshold  : float,
    output_path: str,
    device     : torch.device,
) -> np.ndarray:
    """
    Perform single-image inference and save a figure with:
      Original | Probability Map | Binary Mask | Overlay
    """

    # ── Load image ────────────────────────────────────────────
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # ── Preprocess ────────────────────────────────────────────
    transform = get_val_transforms(config.IMAGE_HEIGHT, config.IMAGE_WIDTH)
    dummy_mask = np.zeros(rgb.shape[:2], dtype=np.float32)
    aug        = transform(image=rgb, mask=dummy_mask)
    tensor     = aug["image"].unsqueeze(0).to(device)   # [1, 3, H, W]

    # ── Build model and load weights ──────────────────────────
    model = build_model(
        in_channels  = config.IMAGE_CHANNELS,
        out_channels = config.NUM_CLASSES,
        features     = config.ENCODER_FEATURES,
        device       = str(device),
    )
    if not os.path.exists(weights):
        raise FileNotFoundError(
            f"Weights not found: {weights}\n"
            "Run 'python train.py' first to train the model."
        )
    ckpt       = torch.load(weights, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    # ── Predict ───────────────────────────────────────────────
    with torch.no_grad():
        logits = model(tensor)
        prob   = torch.sigmoid(logits).squeeze().cpu().numpy()   # [H, W]
    binary = (prob > threshold).astype(np.uint8) * 255

    # ── Reconstruct original (denormalised) for display ───────
    orig_disp = denormalize(aug["image"])          # [H, W, 3]
    ov_img    = overlay_mask(orig_disp, binary, alpha=0.45, color=(0, 100, 255))

    # ── Figure ────────────────────────────────────────────────
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    titles    = ["Original Image", "Probability Map", "Binary Mask", "Flood Overlay"]
    imgs      = [orig_disp, prob, binary, ov_img]
    cmaps     = [None, "RdYlBu_r", "gray", None]

    for ax, title, img, cmap in zip(axes, titles, imgs, cmaps):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")

    # Colour bar for probability map
    sm = plt.cm.ScalarMappable(cmap="RdYlBu_r", norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle("Attention U-Net — Flood Segmentation", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"[Inference] Result saved to: {output_path}")
    return binary


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = get_device()

    output = args.output or os.path.join(config.RESULTS_DIR, "inference_result.png")

    run_inference(
        image_path  = args.image,
        weights     = args.weights,
        threshold   = args.threshold,
        output_path = output,
        device      = device,
    )


if __name__ == "__main__":
    main()
