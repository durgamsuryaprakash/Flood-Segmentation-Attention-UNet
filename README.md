# Flood Segmentation using Attention U-Net

Binary semantic segmentation of flooded regions in satellite imagery using an **Attention U-Net** trained in PyTorch. The repository contains the full pipeline: dataset loading and augmentation, training with mixed precision and early stopping, evaluation with standard segmentation metrics, single-image and batch inference, visualization, and an interactive Streamlit demo app.

---

## 1. Overview

This project teaches a neural network to look at an RGB satellite or aerial image and mark, **pixel by pixel**, which parts are flooded water and which parts are not. The output is a binary mask the same size as the input image.

It uses an **Attention U-Net**, an encoder-decoder convolutional network with **attention gates** that let the model focus on flood-relevant regions while ignoring background. Everything is implemented in PyTorch and packaged so you can generate data, train, evaluate, predict, and demo the model with a few commands.

## 2. Problem Statement

After a flood, emergency responders need accurate maps of flooded areas to prioritize rescue and recovery. Two problems make this hard:

- **Manual mapping is too slow** - experts must inspect hours of aerial imagery and hand-draw flooded regions.
- **Manual mapping does not scale** - a single disaster can produce thousands of images.

An automated system that reads a satellite image and returns a flood map instantly helps responders act faster and more safely.

Mapping flood extent is naturally a **pixel-level problem**: a single image can contain flooded and non-flooded areas side by side. Therefore the model performs **semantic segmentation** - classifying every pixel - rather than image-level classification.

## 3. Task

**Binary semantic segmentation:**

- Input: RGB satellite/aerial image (resized to **512 x 512**).
- Output: per-pixel prediction **Flood** or **Non-Flood**.
- Architecture: Attention U-Net that outputs a single-channel logit map; sigmoid converts logits to probabilities; a threshold (default **0.38**) produces the final binary mask.

## 4. Dataset

- **FloodNet** is the dataset this project targets. It is a high-resolution UAV aerial imagery dataset captured after **Hurricane Harvey (2017)** and released by Stony Brook University (Rahnemoonfar et al., 2021). The dataset is documented in `docs/PROJECT_EXPLANATION.md`, and `scripts/download_floodnet.py` prints download instructions and the expected `data/` layout (train/val/test images + masks).
- **This repository does not bundle the dataset.** Only `.gitkeep` placeholders live under `data/`. Populate `data/train` / `data/val` / `data/test` yourself (see `scripts/download_floodnet.py`).
- A **synthetic data generator** (`scripts/generate_synthetic_data.py`) creates programmatically generated image/mask pairs for smoke tests and demos when no real data is available. These are test images only - not real flood data.
- **Sen1Floods11 is not used in this project.**

## 5. Model

The architecture is the **Attention U-Net** from Oktay et al. (*Attention U-Net: Learning Where to Look for the Pancreas*, MIDL 2018), built on the original U-Net (Ronneberger et al., MICCAI 2015).

The network follows a **U-shaped** design:

- **Encoder** - 4 stages. Each stage applies a `DoubleConv` (Conv -> BatchNorm -> ReLU, twice) then `MaxPool2d(2)`. Channels: `3 -> 64 -> 128 -> 256 -> 512`. Spatial size halves each stage (512 -> 256 -> 128 -> 64 -> 32).
- **Bottleneck** - a `DoubleConv(512 -> 1024)` at the deepest, most abstract representation.
- **Decoder** - 4 stages. Each stage upsamples with `ConvTranspose2d`, applies an **attention gate** to the matching encoder skip connection, concatenates skip + upsampled features, and refines with `DoubleConv`. Channels reduce `1024 -> 512 -> 256 -> 128 -> 64`.
- **Output head** - a `1x1` convolution maps 64 channels to 1 logit channel (`[B, 1, H, W]`); sigmoid is applied at inference.
- **Skip connections** - encoder features (`s1...s4`) are concatenated into the decoder, recovering fine spatial detail lost during downsampling.
- **Parameter count** - approximately **31.4M trainable parameters** (measured by running the current source).
- **Initialization** - Kaiming-normal for Conv2d; BatchNorm initialized to weight=1, bias=0.

## 6. Attention Gate

A plain U-Net concatenates *all* encoder skip features into the decoder, including irrelevant background details. The `AttentionGate` in this project learns a **per-pixel importance weight**:

1. Gating signal `g` (decoder features) -> 1x1 conv -> `g1`
2. Skip features `x` (encoder) -> 1x1 conv -> `x1`
3. `alpha = Sigmoid( psi( ReLU(g1 + x1) ) )` - a 1x1 conv + BatchNorm + Sigmoid produce an attention map in `(0, 1)`
4. Output = `x * alpha` - **amplifies** flood-relevant features and **suppresses** background

Because `alpha` is learned from the decoder's semantic understanding, the network learns *where to look*: relevant regions keep their features, irrelevant regions are down-weighted - improving segmentation of small or degraded flooded areas with negligible added cost.

## 7. Training Pipeline

Documented training machinery (defaults in `src/flood_segmentation/config.py`):

| Component | Implementation |
|---|---|
| Data augmentation (train only) | `Resize(512)`, Horizontal/Vertical Flip (p=0.5), RandomRotate90 (0.5), Rotate +/-25 deg (0.5), RandomBrightnessContrast +/-0.15 (0.5), Gaussian Noise (0.2), ISO Noise (0.2), JPEG compression (p=0.12) |
| Validation transforms | Resize + ImageNet Normalize only |
| Normalization | ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` |
| Loss | Combined: `0.7 x Dice + 0.3 x BCE` (see section 8) |
| Optimizer | **AdamW**, lr `2e-4`, weight decay `2e-4` |
| Scheduler | **CosineAnnealingLR**, `T_max=40`, `eta_min=1e-6` |
| Mixed precision (AMP) | Enabled automatically when CUDA is available |
| Gradient clipping | `max_norm=1.0` |
| Early stopping | Patience `10` epochs (on validation loss) |
| Checkpointing | Every 5 epochs + best model (`weights/best_model.pth`) |
| Logging | TensorBoard + console/file logs |
| Seeding | `seed=42` for reproducibility |

Default batch size is `8`; input size is `512 x 512`; default epochs is `40`.

## 8. Loss Function

The default loss is a **weighted combination of Dice loss and BCE loss** (`CombinedLoss` in `src/flood_segmentation/losses/loss_functions.py`):

```
L_total = 0.7 x L_Dice + 0.3 x L_BCE
```

- **L_Dice** = `1 - (2*intersection + 1) / (pred_sum + target_sum + 1)` - a smooth, scale-invariant overlap loss designed for class-imbalanced masks (flood pixels are sparse).
- **L_BCE** = `BCEWithLogitsLoss` - stable, per-pixel binary cross-entropy; sigmoid is computed inside the loss for numerical stability.
- Because **BCEWithLogits** is used, the model outputs raw logits during training; sigmoid is applied only at inference.

`DiceLoss` and `BCELoss` are also available individually and can be selected with `--loss dice | bce | combined`.

## 9. Evaluation Metrics

Implemented in `src/flood_segmentation/metrics/segmentation_metrics.py`:

| Metric | Formula | Meaning |
|---|---|---|
| **IoU** (Jaccard) | TP / (TP + FP + FN) | overlap between prediction and ground truth |
| **Dice** | 2TP / (2TP + FP + FN) | F1-equivalent overlap score |
| **Precision** | TP / (TP + FP) | fraction of predicted flood pixels that are real |
| **Recall** | TP / (TP + FN) | fraction of real flood pixels recovered |
| **F1** | 2PR / (P + R) | harmonic mean of precision and recall |
| **Pixel Accuracy** | (TP + TN) / all | per-pixel classification accuracy |

All metrics are computed on **binary** predictions (single flood class); there is no multi-class mIoU.

## 10. Results

The repository intentionally does **not** commit trained weights, evaluation artifacts, or datasets, so the numbers below cannot be regenerated from this checkout. They are **documented in `docs/PROJECT_SUMMARY.md`** from a previous local training/evaluation run.

Documented outcome of that run:

- A **threshold sweep** found the best binarization threshold at **0.38**, which was persisted as the default `PREDICTION_THRESHOLD` in `config.py`.
- **Dataset-level metrics** (single global TP/FP/TN/FN count over the whole split) at threshold 0.38:

  | Metric | Score |
  |---|---|
  | Dice | 0.8833 |
  | IoU | 0.7910 |
  | Precision | 0.8688 |
  | Recall | 0.8983 |
  | Pixel Accuracy | 0.9402 |

- **Per-image averaged Dice** was approximately **0.793**.

**Why the two Dice values differ:** the dataset-level number aggregates all pixels into one confusion matrix, so high-coverage images dominate; the per-image average gives every image equal weight, so images containing few flood pixels drag the mean down. Both numbers were explicitly saved and documented in `docs/PROJECT_SUMMARY.md`; aggregation method matters.

> Note: an older, incomplete test-evaluation text file (`results/evaluation_test.txt`, covering only IoU/Dice) exists in earlier git history; it predates the threshold sweep and is superseded by the documented metrics above.

## 11. Inference

The inference path (`inference.py`, `predict.py`, `streamlit_app.py`):

```
input image -> Resize + ImageNet Normalize -> Attention U-Net forward
    -> sigmoid -> probability map [0,1] -> threshold (0.38) -> binary mask
    -> overlay (flood region tinted) -> save/show/download
```

- `inference.py` -- single image, saves a 4-panel figure (original / probability map / binary mask / overlay).
- `predict.py` -- directory batch prediction; writes `_mask.png`, `_prob.png`, and (optional) side-by-side overlay strips.
- The default prediction threshold everywhere is **0.38** (`config.PREDICTION_THRESHOLD`).

## 12. Streamlit Demo

Launch with:

```bash
streamlit run streamlit_app.py
```

The app loads a trained checkpoint, lets you upload a satellite image (and optionally a ground-truth mask), runs inference, and shows: probability map, binary mask, flood overlay, flood coverage %, inference time, per-image metrics (when GT is provided), and download buttons for the mask/overlay/heatmap/`.npy` probability map.

**Requires trained weights first** (`python train.py`). Without weights the app renders and shows a clear "No weights found. Run python train.py first." message.

## 13. Example Output

No screenshots or prediction images are committed in this repository (`assets/` and `screenshots/` contain only `.gitkeep` placeholders). Sample outputs can be produced with:

```bash
python inference.py --image data/test/images/sample.png --output results/inference_result.png
```

## 14. Project Structure

```
Flood-Segmentation-Attention-UNet/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- config.py / utils.py                 # thin wrappers over the src package
|-- train.py / evaluation.py / inference.py / predict.py / visualization.py / streamlit_app.py
|-- src/flood_segmentation/              # the application package
|   |-- config.py                        # paths + hyperparameters (source of truth)
|   |-- train.py                         # training loop, AMP, scheduling, checkpoints
|   |-- evaluation.py                    # val/test evaluation + JSON/TXT reports
|   |-- inference.py / predict.py        # single-image and batch inference
|   |-- visualization.py                 # galleries, heatmaps, difference maps
|   |-- streamlit_app.py                 # Streamlit demo
|   |-- utils.py                         # logging, seeding, checkpoints, overlays
|   |-- models/attention_unet.py         # Attention U-Net
|   |-- datasets/floodnet_dataset.py     # dataset + albumentations transforms
|   |-- losses/loss_functions.py         # Dice, BCE, combined loss
|   |-- metrics/segmentation_metrics.py  # IoU, Dice, Precision, Recall, F1, Acc
|-- scripts/
|   |-- verify_setup.py                  # environment integrity checker
|   |-- generate_synthetic_data.py       # synthetic flood data for smoke tests
|   |-- download_floodnet.py             # FloodNet download instructions
|   |-- run_pipeline.py                  # end-to-end demo driver
|-- docs/                                # architecture, explanation, Q&A, facts
|-- notebooks/                           # EDA and results notebooks
|-- data/                                # placeholder .gitkeep (dataset NOT included)
```

## 15. Installation

Requirements: **Python 3.9+**, plus the packages in `requirements.txt` (PyTorch >= 2.0, torchvision, Albumentations, OpenCV, NumPy, Pillow, scikit-learn, Matplotlib, tqdm, TensorBoard, Streamlit, pandas, seaborn, einops).

```bash
git clone <your-repo-url>
cd Flood-Segmentation-Attention-UNet

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install -r requirements.txt

# Optional: GPU build of PyTorch (see https://pytorch.org/get-started/locally/)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

python scripts/verify_setup.py
```

`verify_setup.py` performs an integrity check (Python version, packages, module imports, model forward-pass smoke test, dataset directory status).

## 16. Usage

All commands below are wired in the repository (CLI entry points and argparse). Inference/evaluation commands need trained weights and populated data directories.

```bash
# 1) Data
python scripts/download_floodnet.py                      # prints FloodNet setup instructions
python scripts/generate_synthetic_data.py --n 100 --size 256   # synthetic smoke-test data

# 2) Verify environment
python scripts/verify_setup.py

# 3) Train
python train.py --epochs 40 --batch 8                    # use --no-amp on CPU-only machines
python train.py --resume                                # resume from last checkpoint

# 4) Evaluate
python evaluation.py --split test --weights weights/best_model.pth

# 5) Inference
python inference.py --image data/test/images/sample.png --output results/inference_result.png
python predict.py --input data/test/images --output outputs --overlay

# 6) Visualize results
python visualization.py --split test --n 8

# 7) Streamlit demo
streamlit run streamlit_app.py
```

One-command end-to-end demo (generates synthetic data if none exists, then verifies, trains, evaluates, predicts, visualizes):

```bash
python scripts/run_pipeline.py --epochs 5 --n_synth 100
```

## 17. Limitations

- **Fixed input size** - model runs on 512 x 512; very large images would need tiling.
- **Binary segmentation only** - outputs flood vs. non-flood; does not estimate flood depth or severity.
- **No trained weights or dataset in the repository** - training must be run locally before inference/demo is fully functional.
- **Documented results are from a previous run** - the numbers in section 10 come from `docs/PROJECT_SUMMARY.md` and the original artifacts/weights were not committed here.
- **Dependence on GPU** - ~31.4M parameters; training is much slower on CPU (AMP is CPU-disabled in this environment).
- **Some internal docs are outdated** - e.g., `docs/ARCHITECTURE.md` and `docs/VIVA_QA.md` still mention older hyperparameters (lr 1e-4, early-stopping patience 20, loss 0.5:0.5) that differ from the current `config.py`; treat `config.py` as the source of truth.

## 18. Future Improvements

These are **planned work, not implemented features**:

- Multi-class segmentation (water depth levels, building damage severity).
- Pre-/post-disaster temporal change detection.
- Transformer-based encoder (e.g., Swin-T) for global context.
- ONNX/TensorRT export for real-time deployment on edge devices.
- Active learning to reduce labeling cost.
- Synthetic Aperture Radar (SAR) fusion for cloud-robust flooding.

## 19. Technologies

Python, PyTorch 2.0+, TorchVision, Albumentations, OpenCV, NumPy, Pillow, Matplotlib, scikit-learn, TensorBoard, Streamlit, tqdm, pandas, seaborn, einops, PyYAML.

## 20. Author

**Durgam Surya Prakash**

GitHub: [24211a6639-ops](https://github.com/24211a6639-ops)

---

*Note: To keep this portfolio repository honest and lightweight, model weights, checkpoints, evaluation artifacts, logs, and datasets are intentionally excluded from version control (see `.gitignore`).*