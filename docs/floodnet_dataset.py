"""
datasets/floodnet_dataset.py — FloodNet Dataset Class
Flood Segmentation with Attention U-Net

Dataset structure expected:
  data/
    train/
      images/   ← RGB satellite images (.png / .jpg / .tif)
      masks/    ← Binary flood masks  (.png / .jpg / .tif)
    val/
      images/
      masks/
    test/
      images/
      masks/
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ─────────────────────────────────────────────────────────────
# AUGMENTATION PIPELINES
# ─────────────────────────────────────────────────────────────

def get_train_transforms(height: int = 512, width: int = 512) -> A.Compose:
    """Strong augmentation pipeline for training."""
    return A.Compose([
        A.Resize(height, width),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=0.5
        ),
        A.GaussNoise(p=0.2),
        A.ElasticTransform(p=0.2),
        A.GridDistortion(p=0.2),
        A.CoarseDropout(
            num_holes_range=(1, 8),
            hole_height_range=(8, 32),
            hole_width_range=(8, 32),
            fill=0,
            fill_mask=0,
            p=0.2
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std =(0.229, 0.224, 0.225),
        ),
        ToTensorV2(),
    ])


def get_val_transforms(height: int = 512, width: int = 512) -> A.Compose:
    """Minimal transforms for validation / test."""
    return A.Compose([
        A.Resize(height, width),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std =(0.229, 0.224, 0.225),
        ),
        ToTensorV2(),
    ])


# ─────────────────────────────────────────────────────────────
# DATASET CLASS
# ─────────────────────────────────────────────────────────────

class FloodNetDataset(Dataset):
    """
    PyTorch Dataset for the FloodNet binary segmentation task.

    Args:
        img_dir    : directory of input RGB satellite images
        mask_dir   : directory of binary flood segmentation masks
        transform  : Albumentations transform pipeline
        img_exts   : supported image file extensions
    """

    _IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    def __init__(
        self,
        img_dir   : str,
        mask_dir  : str,
        transform : Optional[A.Compose] = None,
        img_exts  : Optional[set]       = None,
    ):
        super().__init__()
        self.img_dir   = Path(img_dir)
        self.mask_dir  = Path(mask_dir)
        self.transform = transform
        self._exts     = img_exts or self._IMG_EXTS

        self.image_paths = self._collect_files(self.img_dir)
        self.mask_paths  = self._collect_files(self.mask_dir)

        # Ensure lists are sorted for deterministic pairing
        self.image_paths.sort()
        self.mask_paths.sort()

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No images found in {img_dir}.\n"
                "Please place your dataset images in the correct directories.\n"
                "See README.md → Dataset Setup for instructions."
            )
        if len(self.image_paths) != len(self.mask_paths):
            raise RuntimeError(
                f"Image/mask count mismatch: {len(self.image_paths)} images vs "
                f"{len(self.mask_paths)} masks in {img_dir} / {mask_dir}"
            )

    def _collect_files(self, directory: Path) -> List[Path]:
        if not directory.exists():
            return []
        return [
            p for p in directory.iterdir()
            if p.suffix.lower() in self._exts
        ]

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path  = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # Load image (BGR → RGB)
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Cannot read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load mask (grayscale)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise IOError(f"Cannot read mask: {mask_path}")

        # Binarise mask: any non-zero pixel → flood
        mask = (mask > 0).astype(np.float32)

        # Apply transforms
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]    # tensor [3, H, W]
            mask  = augmented["mask"]     # tensor [H, W]

        mask = mask.unsqueeze(0)  # → [1, H, W]
        return image, mask

    def get_image_path(self, idx: int) -> str:
        return str(self.image_paths[idx])


# ─────────────────────────────────────────────────────────────
# DATALOADER FACTORY
# ─────────────────────────────────────────────────────────────

def build_dataloaders(
    train_img_dir : str,
    train_mask_dir: str,
    val_img_dir   : str,
    val_mask_dir  : str,
    test_img_dir  : str  = None,
    test_mask_dir : str  = None,
    img_h         : int  = 512,
    img_w         : int  = 512,
    batch_size    : int  = 4,
    num_workers   : int  = 0,
    pin_memory    : bool = False,
    val_split     : float = 0.15,
) -> dict:
    """
    Construct train / val / test DataLoaders.

    If val directories are empty, a fraction (val_split) of the
    training data is automatically used for validation.
    """

    train_tf = get_train_transforms(img_h, img_w)
    val_tf   = get_val_transforms  (img_h, img_w)

    # ── Training dataset ──────────────────────────────────────
    train_dataset = FloodNetDataset(train_img_dir, train_mask_dir, transform=train_tf)

    # ── Validation dataset (auto-split fallback) ──────────────
    val_count = 0
    try:
        val_dataset = FloodNetDataset(val_img_dir, val_mask_dir, transform=val_tf)
        val_count   = len(val_dataset)
    except RuntimeError:
        print(f"[Dataset] Val directory empty — auto-splitting {val_split*100:.0f}% from train.")
        n_val   = max(1, int(len(train_dataset) * val_split))
        n_train = len(train_dataset) - n_val
        train_dataset, val_subset = random_split(
            train_dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(42)
        )
        val_dataset = val_subset
        val_count   = n_val

    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size  = batch_size,
            shuffle     = True,
            num_workers = num_workers,
            pin_memory  = pin_memory,
            drop_last   = True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size  = batch_size,
            shuffle     = False,
            num_workers = num_workers,
            pin_memory  = pin_memory,
        ),
    }

    # ── Test dataset (optional) ───────────────────────────────
    if test_img_dir and test_mask_dir:
        try:
            test_dataset = FloodNetDataset(test_img_dir, test_mask_dir, transform=val_tf)
            loaders["test"] = DataLoader(
                test_dataset,
                batch_size  = batch_size,
                shuffle     = False,
                num_workers = num_workers,
                pin_memory  = pin_memory,
            )
            print(f"[Dataset] Test  : {len(test_dataset)} images")
        except RuntimeError as e:
            print(f"[Dataset] Test set skipped: {e}")

    print(f"[Dataset] Train : {len(train_dataset)} images")
    print(f"[Dataset] Val   : {val_count} images")
    return loaders
