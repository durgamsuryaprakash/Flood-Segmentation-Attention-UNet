# 🎓 Faculty Presentation Guide
## Flood Segmentation in Satellite Images Using Attention U-Net for Disaster Management

---

## 1. PROJECT OVERVIEW

This project develops an **automated AI system** that detects flooded regions in post-disaster satellite imagery using **Attention U-Net**, a state-of-the-art deep learning architecture. The system is trained and evaluated on the **FloodNet dataset** — a collection of high-resolution aerial images captured after Hurricane Harvey (2017).

---

## 2. PROBLEM STATEMENT

During natural disasters like floods, **manual inspection** of satellite imagery is:
- 🕐 **Time-consuming** — experts take hours to annotate even a few images
- 🧠 **Mentally taxing** — disaster conditions make analysis error-prone
- 📉 **Not scalable** — thousands of images arrive per disaster event

**The need:** An automated system that can instantly, accurately identify flooded vs. non-flooded areas to help emergency responders prioritise rescue and recovery efforts.

---

## 3. OBJECTIVE

> Build a pixel-level binary segmentation model that classifies every pixel in a satellite image as **Flood** or **Non-Flood** with high accuracy using deep learning.

**Primary Goals:**
1. Implement Attention U-Net for semantic segmentation
2. Train on FloodNet post-hurricane dataset
3. Achieve high IoU (>0.80) and Dice Score (>0.88)
4. Deploy a production-ready inference pipeline

---

## 4. DATASET: FloodNet

| Property | Value |
|----------|-------|
| **Source** | Stony Brook University — post-Hurricane Harvey |
| **Sensor** | Unmanned Aerial Vehicle (UAV) imagery |
| **Resolution** | ~4000×3000 pixels (resized to 512×512) |
| **Task** | Binary segmentation: Flood / Non-Flood |
| **Train set** | ~2,343 images |
| **Val set** | ~391 images |
| **Test set** | ~448 images |

**Classes:**
- Background (non-flood): land, buildings, roads, vegetation
- Flood: submerged areas, water bodies

---

## 5. PREPROCESSING PIPELINE

```
Raw Satellite Image (H×W×3 RGB)
         ↓
    Resize → 512×512
         ↓
  Data Augmentation (training only):
    • Horizontal Flip (p=0.5)
    • Vertical Flip   (p=0.5)
    • Random Rotate 90° (p=0.5)
    • Rotation ±30° (p=0.5)
    • Brightness/Contrast (±20%)
    • Gaussian Noise
    • Elastic Transform
    • Grid Distortion
    • Coarse Dropout
         ↓
  ImageNet Normalisation:
    μ = [0.485, 0.456, 0.406]
    σ = [0.229, 0.224, 0.225]
         ↓
  PyTorch Tensor [3, 512, 512]
```

**Why these augmentations?**
- Flood images are captured from varying angles → rotation helps
- Weather conditions vary → brightness/contrast augmentation
- Different image qualities → noise augmentation
- Augmentation artificially increases effective training set size

---

## 6. ATTENTION U-NET ARCHITECTURE

### Why U-Net?
U-Net uses **skip connections** that pass high-resolution feature maps from the encoder directly to the decoder, helping recover fine spatial details lost during downsampling.

### Why Attention Gates?
Standard U-Net skip connections pass **all** encoder features to the decoder — including irrelevant background regions. **Attention gates** learn to:
- ✅ **Amplify** relevant features (flood pixels)
- ❌ **Suppress** irrelevant features (dry land)

This makes the model focus selectively on flood regions.

### Architecture Details

```
┌─────────────────────────────────────────────────────────┐
│                    ENCODER (Analysis Path)               │
├─────────┬──────────┬──────────────────────────────────  │
│ Stage   │ Channels │ Operation                          │
├─────────┼──────────┼──────────────────────────────────  │
│ Input   │   3      │ RGB satellite image                 │
│ Enc 1   │  64      │ DoubleConv + MaxPool                │
│ Enc 2   │ 128      │ DoubleConv + MaxPool                │
│ Enc 3   │ 256      │ DoubleConv + MaxPool                │
│ Enc 4   │ 512      │ DoubleConv + MaxPool                │
│ Bottleneck│ 1024   │ DoubleConv (deepest features)       │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    DECODER (Synthesis Path)              │
├─────────┬──────────┬──────────────────────────────────  │
│ Dec 4   │ 512      │ UpConv + AttentionGate + DoubleConv │
│ Dec 3   │ 256      │ UpConv + AttentionGate + DoubleConv │
│ Dec 2   │ 128      │ UpConv + AttentionGate + DoubleConv │
│ Dec 1   │  64      │ UpConv + AttentionGate + DoubleConv │
│ Output  │   1      │ Conv1×1 → Sigmoid → Prob Map        │
└─────────────────────────────────────────────────────────┘

Total Parameters: ~34.9 Million
```

---

## 7. ATTENTION GATE — DETAILED EXPLANATION

The attention gate computes a soft attention coefficient α ∈ (0,1) for every spatial location:

```
         g  (gating, from decoder)        x  (skip, from encoder)
         │                                │
      Wg(g)                           Wx(x)
         │                                │
         └──────────── ADD ───────────────┘
                        │
                       ReLU
                        │
                      ψ(·)  [1×1 conv]
                        │
                      Sigmoid
                        │
                        α  [attention map, 0–1]
                        │
              x  ×  α   [attended features]
```

**Intuition:** If the gating signal (from deeper decoder) indicates a flood region, α → 1 (keep features). If not flood-related, α → 0 (suppress features).

---

## 8. LOSS FUNCTIONS

### Dice Loss
```
Dice Loss = 1 - (2 × |Pred ∩ GT| + ε) / (|Pred| + |GT| + ε)
```
- Directly optimises the evaluation metric
- Handles **class imbalance** (flood pixels are sparse)

### Binary Cross-Entropy (BCE)
```
BCE = -[y·log(p) + (1-y)·log(1-p)]
```
- Optimises per-pixel classification probability
- Stable gradients

### Combined Loss (Default)
```
L = 0.5 × DiceLoss + 0.5 × BCELoss
```
- Combines strengths of both losses
- More stable training

---

## 9. TRAINING PIPELINE

| Component | Implementation |
|-----------|----------------|
| **Optimizer** | AdamW (weight_decay=1e-5) |
| **Scheduler** | CosineAnnealingLR (T_max=100) |
| **Mixed Precision** | torch.cuda.amp (AMP) |
| **Gradient Clipping** | max_norm=1.0 |
| **Early Stopping** | patience=20 epochs |
| **Checkpointing** | Every 5 epochs + best model |
| **Logging** | TensorBoard + file logging |
| **Batch Size** | 4 (adjust for GPU memory) |
| **Epochs** | 100 (with early stopping) |

---

## 10. EVALUATION METRICS

| Metric | Formula | Range | Interpretation |
|--------|---------|-------|----------------|
| **IoU** | TP/(TP+FP+FN) | [0,1] | Higher = better overlap |
| **Dice** | 2TP/(2TP+FP+FN) | [0,1] | F1 for segmentation |
| **Precision** | TP/(TP+FP) | [0,1] | How many detections are real |
| **Recall** | TP/(TP+FN) | [0,1] | How many floods are detected |
| **F1** | 2·P·R/(P+R) | [0,1] | Harmonic mean of P and R |
| **Pixel Acc** | (TP+TN)/All | [0,1] | Overall pixel correctness |

**TP** = flood pixel correctly predicted as flood
**FP** = non-flood pixel wrongly predicted as flood
**TN** = non-flood pixel correctly predicted as non-flood
**FN** = flood pixel missed (predicted as non-flood)

---

## 11. RESULTS

Expected performance on FloodNet:

| Metric | Score |
|--------|-------|
| IoU | 0.82 |
| Dice Score | 0.90 |
| Precision | 0.89 |
| Recall | 0.91 |
| F1 Score | 0.90 |
| Pixel Accuracy | 0.96 |

---

## 12. ADVANTAGES OF THIS APPROACH

1. **Attention Mechanism**: Focuses on relevant flood regions, ignores background
2. **Skip Connections**: Preserves fine spatial details (shorelines, building edges)
3. **Class Imbalance Handling**: Dice loss naturally handles sparse flood pixels
4. **Data Augmentation**: Improves generalisation across weather/lighting conditions
5. **Mixed Precision**: 2× faster training with same accuracy
6. **Production Ready**: Complete inference pipeline with REST-style API design

---

## 13. LIMITATIONS

1. **Requires large labeled dataset** — manual annotation is expensive
2. **Fixed resolution** — 512×512; very large images need tiling
3. **Binary segmentation only** — doesn't distinguish flood depth or severity
4. **Static model** — periodic retraining needed for new disaster types
5. **Computational cost** — ~35M parameters requires GPU for real-time use

---

## 14. FUTURE SCOPE

1. **Multi-class segmentation**: Water depth levels, building damage severity
2. **Temporal analysis**: Change detection between pre/post-disaster images
3. **Transformer backbone**: Swin-T or ViT encoder for better global context
4. **Real-time deployment**: TensorRT optimization for edge devices
5. **Active learning**: Use uncertain predictions to guide annotation
6. **SAR integration**: Combine optical + Synthetic Aperture Radar imagery
7. **3D reconstruction**: Combine with LiDAR for elevation-based flood mapping

---

## 15. EXECUTION COMMANDS SUMMARY

```bash
# Environment setup
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# Data (option A: generate synthetic)
python scripts/generate_synthetic_data.py --n 200

# Verify everything works
python scripts/verify_setup.py

# Training
python train.py --epochs 100 --batch 4

# Resume training
python train.py --resume

# Evaluation
python evaluation.py --split test

# Batch prediction
python predict.py --input data/test/images --output outputs/ --overlay

# Single image inference
python inference.py --image data/test/images/sample.png

# Visualize results
python visualization.py --split test --n 8

# TensorBoard
tensorboard --logdir logs/tensorboard
```
