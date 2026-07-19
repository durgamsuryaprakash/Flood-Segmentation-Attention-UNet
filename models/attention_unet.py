"""
models/attention_unet.py — Attention U-Net Architecture
Flood Segmentation in Satellite Images

Reference:
  Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas", MIDL 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# ─────────────────────────────────────────────────────────────
# BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    """Conv2d → BatchNorm2d → ReLU (optionally inplace)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 padding: int = 1, bias: bool = False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=bias),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    """Two consecutive ConvBnRelu blocks (U-Net building block)."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int = None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.block = nn.Sequential(
            ConvBnRelu(in_ch, mid_ch),
            ConvBnRelu(mid_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ─────────────────────────────────────────────────────────────
# ATTENTION GATE
# ─────────────────────────────────────────────────────────────

class AttentionGate(nn.Module):
    """
    Additive attention gate as in Oktay et al. 2018.

    Args:
        F_g  : number of feature maps in gating signal (from decoder)
        F_l  : number of feature maps in skip connection (from encoder)
        F_int: intermediate channel count
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        g : gating signal  (B, F_g, H', W')
        x : skip connection (B, F_l, H, W)  — same spatial as x after alignment
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        # Up-sample g1 to match x1's spatial size if needed
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=True)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


# ─────────────────────────────────────────────────────────────
# ENCODER BLOCK
# ─────────────────────────────────────────────────────────────

class EncoderBlock(nn.Module):
    """Encoder stage: DoubleConv + MaxPool."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor):
        skip = self.conv(x)
        pooled = self.pool(skip)
        return pooled, skip


# ─────────────────────────────────────────────────────────────
# DECODER BLOCK
# ─────────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):
    """
    Decoder stage: Upsample → AttentionGate → Concat → DoubleConv.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.attn = AttentionGate(F_g=in_ch // 2, F_l=skip_ch, F_int=skip_ch // 2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x    = self.up(x)
        skip = self.attn(g=x, x=skip)
        # Pad if sizes don't match exactly (e.g. odd input dimensions)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────────────────────
# ATTENTION U-NET
# ─────────────────────────────────────────────────────────────

class AttentionUNet(nn.Module):
    """
    Full Attention U-Net for binary flood segmentation.

    Architecture:
        Encoder  : 4 stages with feature maps [64, 128, 256, 512]
        Bottleneck: 1024 channels
        Decoder  : 4 stages with attention gates and skip connections
        Output   : 1×H×W logit map (apply sigmoid externally)

    Args:
        in_channels  : number of input channels (3 for RGB satellite imagery)
        out_channels : 1 for binary segmentation, N for multi-class
        features     : list of feature map sizes for each encoder stage
    """

    def __init__(
        self,
        in_channels : int = 3,
        out_channels: int = 1,
        features    : List[int] = None,
    ):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        # ── Encoder ──────────────────────────────────────────
        self.enc1 = EncoderBlock(in_channels,  features[0])
        self.enc2 = EncoderBlock(features[0],  features[1])
        self.enc3 = EncoderBlock(features[1],  features[2])
        self.enc4 = EncoderBlock(features[2],  features[3])

        # ── Bottleneck ───────────────────────────────────────
        self.bottleneck = DoubleConv(features[3], features[3] * 2)

        # ── Decoder ──────────────────────────────────────────
        self.dec4 = DecoderBlock(features[3] * 2, features[3], features[3])
        self.dec3 = DecoderBlock(features[3],     features[2], features[2])
        self.dec2 = DecoderBlock(features[2],     features[1], features[1])
        self.dec1 = DecoderBlock(features[1],     features[0], features[0])

        # ── Output head ──────────────────────────────────────
        self.output_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

        # ── Weight initialisation ────────────────────────────
        self._init_weights()

    # ── Helpers ──────────────────────────────────────────────
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── Encoder ──────────────────────────────────────────
        x, s1 = self.enc1(x)   # s1: [B, 64,  H/2,  W/2]   ... skip
        x, s2 = self.enc2(x)   # s2: [B, 128, H/4,  W/4]
        x, s3 = self.enc3(x)   # s3: [B, 256, H/8,  W/8]
        x, s4 = self.enc4(x)   # s4: [B, 512, H/16, W/16]

        # ── Bottleneck ───────────────────────────────────────
        x = self.bottleneck(x) # [B, 1024, H/32, W/32]

        # ── Decoder ──────────────────────────────────────────
        x = self.dec4(x, s4)   # [B, 512,  H/16, W/16]
        x = self.dec3(x, s3)   # [B, 256,  H/8,  W/8]
        x = self.dec2(x, s2)   # [B, 128,  H/4,  W/4]
        x = self.dec1(x, s1)   # [B, 64,   H/2,  W/2]

        # ── Output ───────────────────────────────────────────
        return self.output_conv(x)  # [B, 1, H, W] — raw logits


# ─────────────────────────────────────────────────────────────
# MODEL FACTORY
# ─────────────────────────────────────────────────────────────

def build_model(
    in_channels : int = 3,
    out_channels: int = 1,
    features    : List[int] = None,
    device      : str = "cpu"
) -> AttentionUNet:
    """Construct and return an AttentionUNet moved to the given device."""
    if features is None:
        features = [64, 128, 256, 512]
    model = AttentionUNet(in_channels, out_channels, features).to(device)
    return model


# ─────────────────────────────────────────────────────────────
# QUICK SMOKE TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = build_model(device=device)

    total   = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters    : {total:,}")
    print(f"Trainable parameters: {train_p:,}")

    dummy  = torch.randn(2, 3, 512, 512).to(device)
    out    = model(dummy)
    print(f"Input  shape : {dummy.shape}")
    print(f"Output shape : {out.shape}")   # expect (2, 1, 512, 512)
    print("Attention U-Net smoke test PASSED")
