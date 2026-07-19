# Changelog

All notable changes to the Flood Segmentation Attention U-Net project.

---

## [1.0.0] — Initial Release

### Added
- **Attention U-Net** model (`models/attention_unet.py`)
  - AttentionGate, EncoderBlock, DecoderBlock, DoubleConv building blocks
  - Kaiming weight initialization
  - Configurable feature sizes
  - `build_model()` factory function

- **Dataset Pipeline** (`datasets/floodnet_dataset.py`)
  - `FloodNetDataset` PyTorch Dataset class
  - Albumentations v2.x augmentation pipeline (train/val)
  - Auto-validation split fallback
  - `build_dataloaders()` factory

- **Loss Functions** (`losses/loss_functions.py`)
  - `DiceLoss` — soft Dice loss for class imbalance
  - `BCELoss` — binary cross-entropy with logits
  - `CombinedLoss` — weighted Dice + BCE
  - `get_loss_function()` factory

- **Metrics** (`metrics/segmentation_metrics.py`)
  - IoU (Jaccard Index), Dice Score, Precision, Recall, F1, Pixel Accuracy
  - `SegmentationMetrics` accumulator class for epoch-level tracking

- **Training Pipeline** (`train.py`)
  - AdamW optimizer + CosineAnnealing scheduler
  - Mixed Precision Training (AMP)
  - Gradient clipping
  - Early stopping (patience=20)
  - TensorBoard logging
  - Periodic + best-model checkpointing
  - Resume from checkpoint

- **Inference** (`inference.py`)
  - Single-image inference with 4-panel figure output
  - Configurable threshold

- **Batch Prediction** (`predict.py`)
  - `FloodPredictor` class
  - Full directory batch prediction
  - Optional overlay visualization

- **Evaluation** (`evaluation.py`)
  - Full evaluation loop on val/test split
  - JSON + TXT report generation

- **Visualization** (`visualization.py`)
  - Training curve combined figure
  - Prediction gallery (5 rows: original, GT, probability, binary, overlay)
  - TP/FP/FN difference maps
  - Confidence probability heat-maps

- **Configuration** (`config.py`)
  - Central hyperparameter store
  - Auto directory creation

- **Utilities** (`utils.py`)
  - Logger, seed, device, checkpoint helpers
  - EarlyStopping, MetricTracker
  - `denormalize`, `overlay_mask`, `plot_training_curves`

- **Scripts**
  - `scripts/generate_synthetic_data.py` — synthetic test data generator
  - `scripts/verify_setup.py` — environment integrity checker
  - `scripts/download_floodnet.py` — dataset instructions
  - `scripts/run_pipeline.py` — one-command end-to-end demo

- **Notebooks**
  - `notebooks/01_EDA.ipynb` — Exploratory Data Analysis
  - `notebooks/02_Results_Analysis.ipynb` — Results Analysis

- **Documentation**
  - `README.md` — full project documentation
  - `QUICKSTART.md` — 5-minute setup guide
  - `docs/ARCHITECTURE.md` — detailed architecture reference
  - `docs/PROJECT_EXPLANATION.md` — faculty presentation guide
  - `docs/VIVA_QA.md` — 40+ viva questions with detailed answers
  - `LICENSE` — MIT License

### Fixed
- PyTorch 2.x AMP API (`torch.amp.GradScaler`, `torch.amp.autocast`)
- Albumentations v2.x `CoarseDropout` API
- `torch.load(weights_only=False)` for full checkpoint dicts
- Matplotlib `squeeze=False` for single-sample visualization
- Windows cp1252 Unicode encoding in console output
- `os.makedirs` edge case with empty dirname in inference

---

## [0.9.0] — Development Build
- Initial architecture and pipeline development
