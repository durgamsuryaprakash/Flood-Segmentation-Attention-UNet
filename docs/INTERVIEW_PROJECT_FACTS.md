# Interview Project Facts

Safe, verified talking points for interviews. Every statement below can be traced to the code or to the repository documentation. Anything that could not be verified is explicitly marked **"Not verified in the repository."**

## Project

Flood Segmentation using Attention U-Net - a PyTorch project that performs binary semantic segmentation of flooded regions in satellite/aerial imagery.

## Problem

After a flood, responders need rapid, pixel-accurate maps of flooded areas. Manual annotation of aerial imagery is slow, error-prone, and does not scale to the thousands of images produced by a single disaster. An automated model that predicts a flood/non-flood mask per pixel addresses this need.

## Task

Binary semantic segmentation: classify every pixel of an RGB satellite image as **Flood** or **Non-Flood**. Input is resized to 512 x 512; the model outputs a single-channel logit map; sigmoid gives probabilities; a threshold converts them to the final binary mask.

## Dataset

- **FloodNet** (Stony Brook University, post-Hurricane Harvey UAV imagery; Rahnemoonfar et al., 2021) is the dataset this project targets. It is described in `docs/PROJECT_EXPLANATION.md`, and `scripts/download_floodnet.py` prints setup instructions.
- **The repository does not bundle the dataset** - `data/` contains only `.gitkeep` placeholders, so "trained on FloodNet" cannot be independently verified from this checkout.
- A synthetic data generator (`scripts/generate_synthetic_data.py`) exists for smoke tests; such images are programmatically generated test data, not real flood imagery.
- Sen1Floods11: **Not used.**

## Model

**Attention U-Net** (Oktay et al., MIDL 2018), built on the classic U-Net (Ronneberger et al., MICCAI 2015):

- Encoder: 4 stages (DoubleConv + MaxPool), channels 3 -> 64 -> 128 -> 256 -> 512, spatial size halves per stage.
- Bottleneck: DoubleConv 512 -> 1024.
- Decoder: 4 stages (ConvTranspose2d upsample + AttentionGate + concat of skip + DoubleConv), channels 1024 -> 512 -> 256 -> 128 -> 64.
- Output head: 1x1 conv -> 1 logit channel.
- Skip connections: encoder features s1..s4 concatenated into the decoder.
- Initialization: Kaiming-normal; about 31.4M trainable parameters (measured from source).

## Input

RGB satellite/aerial image, resized to 512 x 512, ImageNet-normalized (mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]). Loaded as a tensor [1, 3, 512, 512].

## Output

- Raw logits [1, 1, 512, 512] from the model.
- Sigmoid -> probability map [0, 1].
- Threshold 0.38 -> binary mask (flood / non-flood).
- Optional flood overlay on the original image.

## Loss

`CombinedLoss` (default in `config.py`): **L = 0.7 x DiceLoss + 0.3 x BCEWithLogits**. Dice handles class imbalance and optimizes overlap directly; BCE provides stable per-pixel gradients. Pure `DiceLoss` / `BCELoss` also available via `--loss`.

## Optimizer

**AdamW**, learning rate `2e-4`, weight decay `2e-4`, with **CosineAnnealingLR** (T_max=40, eta_min=1e-6). Gradient clipping `max_norm=1.0`.

## Training Techniques

- Data augmentation (train only): horizontal/vertical flips, random 90-degree rotation, rotation +/- 25 deg, brightness/contrast +/- 0.15, Gaussian + ISO noise, JPEG compression.
- Mixed precision (AMP) when CUDA is available.
- Early stopping patience 10 on validation loss.
- Checkpointing every 5 epochs + best model.
- TensorBoard + file logging; seed 42 for reproducibility.
- Batch size 8 default; 40 epochs default.

## Metrics

Implemented for binary predictions: **IoU (Jaccard), Dice, Precision, Recall, F1, Pixel Accuracy** (`src/flood_segmentation/metrics/segmentation_metrics.py`). There is no multi-class mIoU.

## Verified Results

- **Not directly re-verifiable from this checkout**: no trained weights, checkpoints, or evaluation artifacts are committed (`weights/`, `results/`, `outputs/`, `logs/` are gitignored).
- **Documented in `docs/PROJECT_SUMMARY.md`** from a previous local run:
  - Threshold sweep selected **0.38** (persisted to `config.PREDICTION_THRESHOLD`).
  - Dataset-level (single global confusion matrix) metrics at threshold 0.38: **Dice 0.8833, IoU 0.7910, Precision 0.8688, Recall 0.8983, Pixel Accuracy 0.9402**.
  - Per-image averaged Dice ~ **0.793**.
  - The two Dice values differ because of aggregation method (global pixel pool vs. per-image mean), not model retraining; the docs explicitly note both numbers.

## Prediction Threshold

**0.38** (default `config.PREDICTION_THRESHOLD`, used by evaluation, inference, batch prediction, and the Streamlit app). It was chosen via a documented threshold sweep.

## Deployment

Not deployed as a production service (no serving layer in the repository). There is an inference-ready pipeline:

- CLI: `inference.py`, `predict.py`, `visualization.py`.
- Interactive: Streamlit app (`streamlit run streamlit_app.py`) - upload image, optional GT mask, run inference, view probability map / binary mask / overlay / metrics, download outputs.

## Main Challenge

**Class imbalance.** Flood pixels are typically a small fraction of each image; naive per-pixel cross-entropy can be dominated by background. The project addresses this with the Dice + BCE combined loss, and the attention gates amplify flood-relevant skip features while suppressing background (documented in `docs/PROJECT_EXPLANATION.md`).

## Current Limitations

- Binary segmentation only (no flood depth/severity).
- 512 x 512 fixed input size - large imagery needs tiling.
- ~31.4M parameters - GPU recommended for training.
- No weights/dataset committed, so the model cannot be demoed without a local training run.
- Results documented, not reproduced in this checkout.

## Future Work

Clearly planned, **not implemented**:

- Multi-class segmentation (water depth, damage severity).
- Pre/post-disaster change detection.
- Transformer (e.g., Swin-T) encoder.
- ONNX/TensorRT export.
- Active learning.
- SAR fusion.