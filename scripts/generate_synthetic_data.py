"""
scripts/generate_synthetic_data.py
Generates synthetic flood segmentation data for quick testing
when FloodNet dataset is not yet downloaded.

Usage:
  python scripts/generate_synthetic_data.py --n 50
  python scripts/generate_synthetic_data.py --n 200 --size 512
"""

import os
import sys
import argparse
import random
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
from flood_segmentation import config

def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic flood data for testing")
    parser.add_argument("--n",    type=int, default=50, help="Number of images per split")
    parser.add_argument("--size", type=int, default=256, help="Image size (square)")
    return parser.parse_args()

def make_synthetic_image(size: int) -> np.ndarray:
    """Generate a realistic-looking synthetic satellite image."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Background land
    land_color = np.array([
        random.randint(80, 160),
        random.randint(100, 180),
        random.randint(60, 120)
    ])
    img[:] = land_color
    # Add texture noise
    noise = np.random.randint(-30, 30, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Add water/flood patches (blue-ish)
    for _ in range(random.randint(1, 5)):
        cx, cy = random.randint(0, size), random.randint(0, size)
        rx, ry = random.randint(20, size // 3), random.randint(20, size // 3)
        mask_patch = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(mask_patch, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        water_color = np.array([
            random.randint(20, 80),
            random.randint(80, 160),
            random.randint(160, 240)
        ])
        for c in range(3):
            img[:, :, c] = np.where(mask_patch > 0, water_color[c], img[:, :, c])
    return img

def make_synthetic_mask(img: np.ndarray, size: int) -> np.ndarray:
    """Generate a binary mask from blue-dominant regions."""
    # Blue channel dominance -> flood
    b, g, r = img[:,:,2], img[:,:,1], img[:,:,0]
    flood = ((b.astype(int) - r.astype(int)) > 40) & ((b.astype(int) - g.astype(int)) > 30)
    mask = (flood * 255).astype(np.uint8)
    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def generate_split(img_dir, mask_dir, n, size):
    os.makedirs(img_dir,  exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    for i in range(n):
        img  = make_synthetic_image(size)
        mask = make_synthetic_mask(img, size)
        img_path  = os.path.join(img_dir,  f"synthetic_{i:04d}.png")
        mask_path = os.path.join(mask_dir, f"synthetic_{i:04d}.png")
        cv2.imwrite(img_path,  img)
        cv2.imwrite(mask_path, mask)
    print(f"  [OK] {n} images -> {img_dir}")
    print(f"  [OK] {n} masks  -> {mask_dir}")

def main():
    args = parse_args()
    print(f"\n[SyntheticData] Generating {args.n} samples per split at {args.size}x{args.size}...")

    splits = [
        (config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR, args.n),
        (config.VAL_IMG_DIR,   config.VAL_MASK_DIR,   max(5, args.n // 5)),
        (config.TEST_IMG_DIR,  config.TEST_MASK_DIR,  max(5, args.n // 5)),
    ]
    for img_dir, mask_dir, n in splits:
        generate_split(img_dir, mask_dir, n, args.size)

    print(f"\n[SyntheticData] Done! You can now run:")
    print("  python train.py")
    print("  python evaluation.py")

if __name__ == "__main__":
    main()
