"""
metrics/segmentation_metrics.py — Segmentation Evaluation Metrics
IoU, Dice, Precision, Recall, F1, Pixel Accuracy
"""

import torch
import numpy as np
from typing import Dict


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def _to_binary(tensor: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Apply sigmoid (if logits) and threshold to produce binary mask."""
    # If values are not in [0,1] assume logits
    if tensor.min() < 0 or tensor.max() > 1:
        tensor = torch.sigmoid(tensor)
    return (tensor > threshold).float()


def _flatten(preds: torch.Tensor, targets: torch.Tensor):
    return preds.view(-1), targets.view(-1).float()


# ─────────────────────────────────────────────────────────────
# INDIVIDUAL METRICS
# ─────────────────────────────────────────────────────────────

def iou_score(
    preds  : torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth   : float = 1e-6,
) -> float:
    """Intersection over Union (Jaccard Index)."""
    p, t = _flatten(_to_binary(preds, threshold), targets)
    intersection = (p * t).sum()
    union        = p.sum() + t.sum() - intersection
    return ((intersection + smooth) / (union + smooth)).item()


def dice_score(
    preds  : torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth   : float = 1e-6,
) -> float:
    """Dice Similarity Coefficient (F1 for segmentation)."""
    p, t = _flatten(_to_binary(preds, threshold), targets)
    intersection = (p * t).sum()
    return ((2.0 * intersection + smooth) / (p.sum() + t.sum() + smooth)).item()


def precision_score(
    preds  : torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth   : float = 1e-6,
) -> float:
    """Precision = TP / (TP + FP)."""
    p, t = _flatten(_to_binary(preds, threshold), targets)
    tp = (p * t).sum()
    fp = (p * (1 - t)).sum()
    return ((tp + smooth) / (tp + fp + smooth)).item()


def recall_score(
    preds  : torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth   : float = 1e-6,
) -> float:
    """Recall (Sensitivity) = TP / (TP + FN)."""
    p, t = _flatten(_to_binary(preds, threshold), targets)
    tp = (p * t).sum()
    fn = ((1 - p) * t).sum()
    return ((tp + smooth) / (tp + fn + smooth)).item()


def f1_score(
    preds  : torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth   : float = 1e-6,
) -> float:
    """F1 Score = harmonic mean of precision and recall."""
    prec = precision_score(preds, targets, threshold, smooth)
    rec  = recall_score   (preds, targets, threshold, smooth)
    return (2 * prec * rec) / (prec + rec + smooth)


def pixel_accuracy(
    preds  : torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> float:
    """Pixel-wise accuracy."""
    p, t = _flatten(_to_binary(preds, threshold), targets)
    correct = (p == t).float().sum()
    return (correct / t.numel()).item()


# ─────────────────────────────────────────────────────────────
# COMBINED METRIC COMPUTATION
# ─────────────────────────────────────────────────────────────

def compute_all_metrics(
    preds    : torch.Tensor,
    targets  : torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute all segmentation metrics in one call."""
    with torch.no_grad():
        return {
            "iou"            : iou_score      (preds, targets, threshold),
            "dice"           : dice_score     (preds, targets, threshold),
            "precision"      : precision_score(preds, targets, threshold),
            "recall"         : recall_score   (preds, targets, threshold),
            "f1"             : f1_score       (preds, targets, threshold),
            "pixel_accuracy" : pixel_accuracy (preds, targets, threshold),
        }


# ─────────────────────────────────────────────────────────────
# NUMPY EQUIVALENTS (for evaluation on saved predictions)
# ─────────────────────────────────────────────────────────────

class SegmentationMetrics:
    """
    Accumulates batch-level metrics across a full dataset split.
    Use in validation / evaluation loops.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._metrics = {k: [] for k in
                         ["iou", "dice", "precision", "recall", "f1", "pixel_accuracy"]}

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        m = compute_all_metrics(preds, targets, self.threshold)
        for k, v in m.items():
            self._metrics[k].append(v)

    def compute(self) -> Dict[str, float]:
        return {k: float(np.mean(vs)) for k, vs in self._metrics.items()}

    def print_report(self, prefix: str = "Metrics") -> None:
        r = self.compute()
        print(f"\n{'─'*40}")
        print(f"  {prefix}")
        print(f"{'─'*40}")
        for k, v in r.items():
            print(f"  {k:<20s}: {v:.4f}")
        print(f"{'─'*40}\n")


# ─────────────────────────────────────────────────────────────
# SMOKE TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    preds   = torch.rand(4, 1, 256, 256)
    targets = torch.randint(0, 2, (4, 1, 256, 256)).float()

    m = compute_all_metrics(preds, targets)
    for k, v in m.items():
        print(f"  {k:<20s}: {v:.4f}")
    print("Metrics smoke test PASSED")
