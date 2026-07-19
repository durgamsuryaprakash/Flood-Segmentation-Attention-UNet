"""
predict.py — Batch Prediction Script
Flood Segmentation using Attention U-Net

Usage:
  python predict.py --input data/test/images --output outputs/predictions
  python predict.py --input data/test/images --output outputs/predictions --overlay
"""

import os
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image

import config
from utils       import get_logger, get_device, denormalize, overlay_mask
from models      import build_model
from datasets    import get_val_transforms


# ─────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Flood Segmentation — Batch Prediction")
    parser.add_argument("--input",     type=str, default=config.TEST_IMG_DIR,
                        help="Path to directory containing input images")
    parser.add_argument("--output",    type=str, default=config.OUTPUT_DIR,
                        help="Directory to save prediction masks")
    parser.add_argument("--weights",   type=str, default=config.BEST_MODEL_PATH,
                        help="Path to trained model weights (.pth)")
    parser.add_argument("--threshold", type=float, default=config.PREDICTION_THRESHOLD,
                        help="Binarisation threshold for sigmoid output")
    parser.add_argument("--overlay",   action="store_true",
                        help="Save side-by-side overlay visualisations")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# IMAGE LOADING
# ─────────────────────────────────────────────────────────────
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def load_image(path: str) -> np.ndarray:
    """Load an image as RGB numpy array."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────────────────────────────
# PREDICTOR CLASS
# ─────────────────────────────────────────────────────────────
class FloodPredictor:
    """
    Loads a trained Attention U-Net and runs single-image inference.
    """

    def __init__(self, weights: str, device: torch.device, threshold: float = 0.5):
        self.device    = device
        self.threshold = threshold

        # Build model
        self.model = build_model(
            in_channels  = config.IMAGE_CHANNELS,
            out_channels = config.NUM_CLASSES,
            features     = config.ENCODER_FEATURES,
            device       = str(device),
        )

        # Load weights
        if not os.path.exists(weights):
            raise FileNotFoundError(
                f"Model weights not found: {weights}\n"
                "Train the model first: python train.py"
            )
        ckpt = torch.load(weights, map_location=device, weights_only=False)
        # Support both raw state_dict and checkpoint dict
        state_dict = ckpt.get("model_state_dict", ckpt)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(f"[Predictor] Loaded weights from: {weights}")

        self.transform = get_val_transforms(config.IMAGE_HEIGHT, config.IMAGE_WIDTH)

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Run inference on a single RGB numpy image.
        Returns:
            prob_mask  : float32 numpy array [H, W] ∈ [0, 1]
        """
        augmented = self.transform(image=image, mask=np.zeros(image.shape[:2], np.float32))
        tensor = augmented["image"].unsqueeze(0).to(self.device)   # [1, 3, H, W]

        logits = self.model(tensor)                                 # [1, 1, H, W]
        prob   = torch.sigmoid(logits).squeeze().cpu().numpy()      # [H, W]
        return prob

    def predict_binary(self, image: np.ndarray) -> np.ndarray:
        """Return binary uint8 mask (0 or 255)."""
        prob = self.predict(image)
        return ((prob > self.threshold) * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────
# BATCH PREDICTION
# ─────────────────────────────────────────────────────────────
def batch_predict(
    predictor  : FloodPredictor,
    input_dir  : str,
    output_dir : str,
    overlay    : bool = False,
) -> None:
    """Run inference on every image in input_dir and save results."""
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if overlay:
        overlay_path = output_path / "overlays"
        overlay_path.mkdir(exist_ok=True)

    # Collect images
    image_files = sorted([
        p for p in input_path.iterdir()
        if p.suffix.lower() in _IMG_EXTS
    ])

    if not image_files:
        print(f"[Predict] No images found in {input_dir}")
        return

    print(f"[Predict] Processing {len(image_files)} images …")

    for img_file in tqdm(image_files, desc="Predicting", unit="img"):
        # Load original image
        orig_image = load_image(str(img_file))

        # Predict
        binary_mask = predictor.predict_binary(orig_image)

        # Save binary mask
        mask_path = output_path / f"{img_file.stem}_mask.png"
        cv2.imwrite(str(mask_path), binary_mask)

        # Save overlay if requested
        if overlay:
            # Resize original to match mask dimensions
            h, w = binary_mask.shape
            orig_resized = cv2.resize(orig_image, (w, h))
            ov = overlay_mask(orig_resized, binary_mask, alpha=0.4, color=(0, 120, 255))

            # Side-by-side comparison
            side_by_side = np.concatenate(
                [orig_resized,
                 cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2RGB),
                 ov],
                axis=1
            )
            ov_path = overlay_path / f"{img_file.stem}_overlay.png"
            cv2.imwrite(str(ov_path), cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))

    print(f"\n[Predict] Masks saved to    : {output_path}")
    if overlay:
        print(f"[Predict] Overlays saved to : {overlay_path}")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = get_device()
    logger = get_logger("predict")

    logger.info("=" * 50)
    logger.info("  Flood Segmentation — Batch Prediction")
    logger.info("=" * 50)

    predictor = FloodPredictor(
        weights   = args.weights,
        device    = device,
        threshold = args.threshold,
    )

    batch_predict(
        predictor  = predictor,
        input_dir  = args.input,
        output_dir = args.output,
        overlay    = args.overlay,
    )

    logger.info("Prediction complete ✓")


if __name__ == "__main__":
    main()
