"""
utils.py — Utility Functions
Flood Segmentation using Attention U-Net
"""

import os
import random
import logging
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union


# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
def get_logger(name: str, log_file: Optional[str] = None, level=logging.INFO) -> logging.Logger:
    """Create and return a configured logger."""
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger
    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    # File handler (optional)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


# ─────────────────────────────────────────────────────────────
# SEED
# ─────────────────────────────────────────────────────────────
def set_seed(seed: int = 42) -> None:
    """Fix random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"[Device] GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("[Device] No GPU found, using CPU.")
    return dev


# ─────────────────────────────────────────────────────────────
# DIRECTORY HELPERS
# ─────────────────────────────────────────────────────────────
def ensure_dirs(*dirs: str) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# MODEL UTILITIES
# ─────────────────────────────────────────────────────────────
def count_parameters(model: nn.Module) -> int:
    """Return total and trainable parameter counts."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total parameters    : {total:,}")
    print(f"[Model] Trainable parameters: {trainable:,}")
    return trainable


def init_weights(model: nn.Module) -> None:
    """Apply Kaiming initialisation to Conv2d and BatchNorm layers."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)


# ─────────────────────────────────────────────────────────────
# CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────
def save_checkpoint(
    state: dict,
    filepath: str,
    is_best: bool = False,
    best_path: Optional[str] = None
) -> None:
    """Save a training checkpoint."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)
    if is_best and best_path:
        import shutil
        os.makedirs(os.path.dirname(best_path), exist_ok=True)
        shutil.copyfile(filepath, best_path)
        print(f"[Checkpoint] Best model saved → {best_path}")


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer=None,
    scheduler=None,
    device: str = "cpu"
) -> dict:
    """Load checkpoint into model (and optionally optimizer/scheduler)."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    print(f"[Checkpoint] Loaded from {filepath} (epoch {checkpoint.get('epoch', '?')})")
    return checkpoint


# ─────────────────────────────────────────────────────────────
# EARLY STOPPING
# ─────────────────────────────────────────────────────────────
class EarlyStopping:
    """Stops training when validation loss doesn't improve."""

    def __init__(self, patience: int = 20, min_delta: float = 1e-4, verbose: bool = True):
        self.patience  = patience
        self.min_delta = min_delta
        self.verbose   = verbose
        self.counter   = 0
        self.best_loss = None
        self.stop      = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            return False
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"[EarlyStopping] No improvement for {self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                self.stop = True
                if self.verbose:
                    print("[EarlyStopping] Training stopped early.")
                return True
        return False


# ─────────────────────────────────────────────────────────────
# METRIC HISTORY TRACKER
# ─────────────────────────────────────────────────────────────
class MetricTracker:
    """Accumulate metric values per epoch and compute averages."""

    def __init__(self, *keys: str):
        self._history: Dict[str, List[float]] = {k: [] for k in keys}
        self._epoch_vals: Dict[str, List[float]] = {k: [] for k in keys}

    def update(self, **kwargs: float) -> None:
        for k, v in kwargs.items():
            if k not in self._epoch_vals:
                self._epoch_vals[k] = []
            self._epoch_vals[k].append(float(v))

    def epoch_end(self) -> Dict[str, float]:
        avgs = {}
        for k, vs in self._epoch_vals.items():
            avg = np.mean(vs) if vs else 0.0
            if k not in self._history:
                self._history[k] = []
            self._history[k].append(avg)
            avgs[k] = avg
        self._epoch_vals = {k: [] for k in self._epoch_vals}
        return avgs

    def get_history(self, key: str) -> List[float]:
        return self._history.get(key, [])


# ─────────────────────────────────────────────────────────────
# VISUALIZATION HELPERS
# ─────────────────────────────────────────────────────────────
def denormalize(
    tensor: torch.Tensor,
    mean: Tuple = (0.485, 0.456, 0.406),
    std:  Tuple = (0.229, 0.224, 0.225)
) -> np.ndarray:
    """Denormalize an image tensor to uint8 numpy array [H,W,3]."""
    t = tensor.clone().cpu().numpy()
    if t.ndim == 3:
        t = np.transpose(t, (1, 2, 0))
    t = t * np.array(std) + np.array(mean)
    t = np.clip(t * 255, 0, 255).astype(np.uint8)
    return t


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.4, color=(0, 120, 255)):
    """Overlay a binary mask on an RGB image with transparency."""
    overlay = image.copy()
    flood_region = mask > 0
    overlay[flood_region] = (
        (1 - alpha) * overlay[flood_region] + alpha * np.array(color, dtype=np.float32)
    ).astype(np.uint8)
    return overlay


def plot_training_curves(history: dict, save_dir: str) -> None:
    """Save individual training curve plots."""
    os.makedirs(save_dir, exist_ok=True)
    for key, values in history.items():
        if not values:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(values, linewidth=2, color="royalblue")
        ax.set_title(f"{key.replace('_', ' ').title()} Curve", fontsize=14)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key.replace("_", " ").title())
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = os.path.join(save_dir, f"{key}_curve.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[Plot] Saved → {path}")


def validate_dataset_paths(dirs: List[str]) -> bool:
    """Check that dataset directories exist and have image files."""
    all_ok = True
    image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    for d in dirs:
        if not os.path.exists(d):
            print(f"[Dataset] [WARN] Directory missing: {d}")
            all_ok = False
        else:
            files = [
                f for f in os.listdir(d)
                if os.path.splitext(f)[1].lower() in image_extensions
            ]
            if not files:
                print(f"[Dataset] [WARN] No image files found in: {d}")
                all_ok = False
            else:
                print(f"[Dataset] [OK]   {len(files)} images in: {d}")
    return all_ok
