# 🏗️ Architecture Reference

## Flood Segmentation Using Attention U-Net

---

## Overview

The model is a **Attention U-Net** (Oktay et al., MIDL 2018) — an encoder-decoder convolutional network augmented with **attention gates** on every skip connection.

---

## Full Architecture Diagram

```
Input: [B, 3, 512, 512]   (B=batch, RGB satellite image)
│
│ ══════════════════════ ENCODER ═════════════════════════════
│
├─ EncoderBlock 1 ──────────────────────────────────────────────────────┐
│    DoubleConv(3 → 64)                                                  │
│    skip s1: [B, 64, 512, 512]                                          │
│    MaxPool(2×2) → [B, 64, 256, 256]                                    │ s1
│                                                                        │
├─ EncoderBlock 2 ──────────────────────────────────────────────────┐   │
│    DoubleConv(64 → 128)                                            │   │
│    skip s2: [B, 128, 256, 256]                                     │   │
│    MaxPool(2×2) → [B, 128, 128, 128]                               │ s2│
│                                                                    │   │
├─ EncoderBlock 3 ──────────────────────────────────────────────┐   │   │
│    DoubleConv(128 → 256)                                       │   │   │
│    skip s3: [B, 256, 128, 128]                                 │   │   │
│    MaxPool(2×2) → [B, 256, 64, 64]                             │ s3│   │
│                                                                │   │   │
├─ EncoderBlock 4 ──────────────────────────────────────────┐   │   │   │
│    DoubleConv(256 → 512)                                   │   │   │   │
│    skip s4: [B, 512, 64, 64]                               │   │   │   │
│    MaxPool(2×2) → [B, 512, 32, 32]                         │ s4│   │   │
│                                                            │   │   │   │
│ ══════════════════════ BOTTLENECK ══════════════════════   │   │   │   │
│                                                            │   │   │   │
├─ Bottleneck                                                │   │   │   │
│    DoubleConv(512 → 1024) → [B, 1024, 32, 32]             │   │   │   │
│                                                            │   │   │   │
│ ══════════════════════ DECODER ═════════════════════════   │   │   │   │
│                                                            ↓   │   │   │
├─ DecoderBlock 4 ←─────────────────────────── AttentionGate(s4) │   │   │
│    ConvTranspose2d(1024→512) → [B, 512, 64, 64]               │   │   │
│    AttentionGate(g=512, x=512) → attended s4                   │   │   │
│    Concat[attended_s4, upsampled] → [B, 1024, 64, 64]         │   │   │
│    DoubleConv(1024 → 512) → [B, 512, 64, 64]                   │   │   │
│                                                                │   │   │
├─ DecoderBlock 3 ←─────────────────────────────────── AttentionGate(s3)│
│    ConvTranspose2d(512→256) → [B, 256, 128, 128]               │   │   │
│    AttentionGate(g=256, x=256) → attended s3                   │   │   │
│    Concat[attended_s3, upsampled] → [B, 512, 128, 128]         │   │   │
│    DoubleConv(512 → 256) → [B, 256, 128, 128]                  │   │   │
│                                                                │   │   │
├─ DecoderBlock 2 ←─────────────────────────────────────────── AttentionGate(s2)
│    ConvTranspose2d(256→128) → [B, 128, 256, 256]               │   │   │
│    AttentionGate(g=128, x=128) → attended s2                   │   │   │
│    Concat[attended_s2, upsampled] → [B, 256, 256, 256]         │   │   │
│    DoubleConv(256 → 128) → [B, 128, 256, 256]                  │   │   │
│                                                                │   │   │
└─ DecoderBlock 1 ←─────────────────────────────────────────────────── AttentionGate(s1)
     ConvTranspose2d(128→64) → [B, 64, 512, 512]
     AttentionGate(g=64, x=64) → attended s1
     Concat[attended_s1, upsampled] → [B, 128, 512, 512]
     DoubleConv(128 → 64) → [B, 64, 512, 512]
     │
     └─ Output Conv1×1 → [B, 1, 512, 512]  (raw logits)
          │
          └─ Sigmoid → Flood Probability Map [B, 1, 512, 512]  ∈ [0,1]
```

---

## Building Block Details

### ConvBnRelu
```
Conv2d(in→out, 3×3, pad=1) → BatchNorm2d → ReLU(inplace)
```

### DoubleConv
```
ConvBnRelu(in→mid) → ConvBnRelu(mid→out)
```
Two consecutive ConvBnRelu blocks. `mid = out` if not specified.

### EncoderBlock
```
x → DoubleConv → skip
skip → MaxPool2d(2,2) → x_down
Returns: (x_down, skip)
```

### AttentionGate
```
g  (gating signal, from decoder)  [B, F_g, H', W']
x  (skip connection, from encoder) [B, F_l, H,  W ]

W_g: Conv1×1(F_g → F_int) + BN
W_x: Conv1×1(F_l → F_int) + BN
ψ  : Conv1×1(F_int → 1)   + BN + Sigmoid

g1 = W_g(g)                    # → [B, F_int, H', W']
x1 = W_x(x)                    # → [B, F_int, H,  W ]
g1 = Upsample(g1, size=x1)     # → [B, F_int, H,  W ] (if sizes differ)
α  = Sigmoid(ψ(ReLU(g1 + x1))) # → [B, 1,     H,  W ] attention map
output = x * α                  # → [B, F_l,   H,  W ] attended features
```

### DecoderBlock
```
x (from deeper decoder)     [B, in_ch, H', W']
skip (encoder skip)         [B, skip_ch, H, W]

up   = ConvTranspose2d(in_ch → in_ch//2, 2×2, stride=2)   → [B, in_ch//2, H, W]
skip = AttentionGate(g=up, x=skip)                          → [B, skip_ch,  H, W]
x    = Concat([skip, up])                                   → [B, in_ch//2 + skip_ch, H, W]
x    = DoubleConv(in_ch//2 + skip_ch → out_ch)             → [B, out_ch, H, W]
```

---

## Parameter Count

| Component       | Parameters   |
|-----------------|-------------|
| Encoder Block 1 | ~74K        |
| Encoder Block 2 | ~295K       |
| Encoder Block 3 | ~1.18M      |
| Encoder Block 4 | ~4.72M      |
| Bottleneck      | ~9.44M      |
| Decoder Block 4 | ~9.44M      |
| Decoder Block 3 | ~2.36M      |
| Decoder Block 2 | ~590K       |
| Decoder Block 1 | ~148K       |
| Attention Gates | ~235K       |
| Output Conv     | ~65         |
| **TOTAL**       | **~28.5M**  |

> Exact count: `python -c "from models import build_model; m=build_model(); print(sum(p.numel() for p in m.parameters()))"`

---

## Channel Flow Summary

| Stage        | Channels | Spatial (512×512 input) |
|-------------|----------|------------------------|
| Input       | 3        | 512×512                |
| Encoder 1   | 64       | 256×256 (after pool)   |
| Encoder 2   | 128      | 128×128 (after pool)   |
| Encoder 3   | 256      | 64×64   (after pool)   |
| Encoder 4   | 512      | 32×32   (after pool)   |
| Bottleneck  | 1024     | 32×32                  |
| Decoder 4   | 512      | 64×64                  |
| Decoder 3   | 256      | 128×128                |
| Decoder 2   | 128      | 256×256                |
| Decoder 1   | 64       | 512×512                |
| Output      | 1        | 512×512                |

---

## Loss Functions

### Dice Loss (Soft)
```
Dice = (2·|P∩G| + ε) / (|P| + |G| + ε)
DiceLoss = 1 - Dice
```

### Binary Cross-Entropy (with Logits)
```
BCELoss = -[y·log σ(x) + (1-y)·log(1-σ(x))]
```
Implemented via `nn.BCEWithLogitsLoss` for numerical stability.

### Combined Loss (default)
```
L = 0.5 × DiceLoss + 0.5 × BCELoss
```

---

## Training Configuration

| Hyperparameter    | Value         |
|------------------|---------------|
| Optimizer        | AdamW         |
| Learning Rate    | 1e-4          |
| Weight Decay     | 1e-5          |
| Scheduler        | CosineAnnealing (T=100) |
| Batch Size       | 4             |
| Input Size       | 512×512       |
| Loss             | Dice + BCE (0.5:0.5) |
| Epochs           | 100 (+ early stopping) |
| Early Stop Pat.  | 20 epochs     |
| Gradient Clip    | max_norm=1.0  |
| Mixed Precision  | AMP (CUDA)    |

---

## References

1. **Oktay et al.** (2018). *Attention U-Net: Learning Where to Look for the Pancreas*. MIDL 2018. [arXiv:1804.03999](https://arxiv.org/abs/1804.03999)
2. **Ronneberger et al.** (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
3. **Rahnemoonfar et al.** (2021). *FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding*. IEEE Access.
