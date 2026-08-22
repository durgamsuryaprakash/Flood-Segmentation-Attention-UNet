"""
losses/loss_functions.py - Loss Functions for Flood Segmentation
Dice Loss, BCE Loss, and Combined Dice+BCE Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# DICE LOSS

class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation with stable numerics."""

    def __init__(self, smooth: float = 1.0, sigmoid: bool = True):
        super().__init__()
        self.smooth = smooth
        self.sigmoid = sigmoid

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.sigmoid:
            preds = torch.sigmoid(preds)
        preds = preds.view(-1)
        targets = targets.view(-1).float()

        intersection = (preds * targets).sum()
        union = preds.sum() + targets.sum()
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice

# BINARY CROSS-ENTROPY LOSS (with logits)

class BCELoss(nn.Module):
    """Binary cross-entropy loss with optional class imbalance handling."""

    def __init__(self, pos_weight: torch.Tensor = None, sigmoid: bool = True):
        super().__init__()
        if sigmoid:
            self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            self.loss_fn = nn.BCELoss()

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
        return self.loss_fn(preds, targets)

# COMBINED DICE + BCE LOSS

class CombinedLoss(nn.Module):
    """Balanced combined Dice + BCE loss for imbalanced segmentation tasks."""

    def __init__(
        self,
        dice_weight: float = 0.7,
        bce_weight: float = 0.3,
        smooth: float = 1.0,
        pos_weight: torch.Tensor = None,
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss(smooth=smooth, sigmoid=True)
        self.bce_loss = BCELoss(pos_weight=pos_weight, sigmoid=True)

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
        d = self.dice_loss(preds, targets)
        b = self.bce_loss(preds, targets)
        return self.dice_weight * d + self.bce_weight * b

# FACTORY

def get_loss_function(
    loss_type   : str = "combined",
    dice_weight : float = 0.5,
    bce_weight  : float = 0.5,
    smooth      : float = 1.0,
    pos_weight  : torch.Tensor = None,
) -> nn.Module:
    """
    Return the appropriate loss function.

    Args:
        loss_type : 'dice' | 'bce' | 'combined'
    """
    lt = loss_type.lower()
    if lt == "dice":
        return DiceLoss(smooth=smooth, sigmoid=True)
    elif lt == "bce":
        return BCELoss(pos_weight=pos_weight, sigmoid=True)
    elif lt == "combined":
        return CombinedLoss(dice_weight, bce_weight, smooth, pos_weight)
    else:
        raise ValueError(f"Unknown loss type '{loss_type}'. Choose: 'dice', 'bce', 'combined'.")

# SMOKE TEST

if __name__ == "__main__":
    preds   = torch.randn(4, 1, 256, 256)
    targets = torch.randint(0, 2, (4, 1, 256, 256)).float()

    for name in ["dice", "bce", "combined"]:
        fn   = get_loss_function(name)
        loss = fn(preds, targets)
        print(f"[{name:10s}] Loss = {loss.item():.6f}")
    print("Loss function smoke test PASSED")
