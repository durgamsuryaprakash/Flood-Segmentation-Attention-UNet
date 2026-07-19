"""
scripts/download_floodnet.py
Helper script to show FloodNet dataset download instructions
and verify the expected directory structure.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils import validate_dataset_paths

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║       FloodNet Dataset Setup — Flood Segmentation Project    ║
╚══════════════════════════════════════════════════════════════╝

DATASET SOURCE
  FloodNet is a high-resolution post-hurricane aerial image dataset.

  Official Repository:
    https://github.com/BinaLab/FloodNet-Supervised_v1.0

  Kaggle Mirror (if available):
    https://www.kaggle.com/datasets/

DOWNLOAD INSTRUCTIONS
  1. Download FloodNet dataset from the official source above.
  2. Extract the archive.
  3. Copy files into the following project directories:

     TRAINING SET
       Images → {train_img}
       Masks  → {train_mask}

     VALIDATION SET
       Images → {val_img}
       Masks  → {val_mask}

     TEST SET
       Images → {test_img}
       Masks  → {test_mask}

MASK FORMAT
  • Masks must be single-channel (grayscale) PNG or TIFF files.
  • Any non-zero pixel is treated as flood (binary segmentation).
  • File names must correspond 1-to-1 with their image files
    (sorted alphabetically).

EXPECTED FILE COUNT (FloodNet v1.0)
  Train  : ~2343 image-mask pairs
  Val    :  ~391 image-mask pairs
  Test   :  ~448 image-mask pairs

""".format(
    train_img  = config.TRAIN_IMG_DIR,
    train_mask = config.TRAIN_MASK_DIR,
    val_img    = config.VAL_IMG_DIR,
    val_mask   = config.VAL_MASK_DIR,
    test_img   = config.TEST_IMG_DIR,
    test_mask  = config.TEST_MASK_DIR,
)

if __name__ == "__main__":
    print(BANNER)

    print("VERIFYING CURRENT DATASET DIRECTORIES …\n")
    dirs_to_check = [
        config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR,
        config.VAL_IMG_DIR,   config.VAL_MASK_DIR,
        config.TEST_IMG_DIR,  config.TEST_MASK_DIR,
    ]
    ok = validate_dataset_paths(dirs_to_check)

    if ok:
        print("\n✓ All dataset directories are populated. You can run training now.")
        print("  python train.py")
    else:
        print("\n⚠  Some directories are missing or empty.")
        print("   Please download and place the FloodNet dataset as described above.")
