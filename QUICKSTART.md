# ⚡ Quick Start Guide
## Flood Segmentation Using Attention U-Net

> Get the project running in **under 5 minutes**.

---

## Prerequisites

- Python 3.9+
- 4GB+ RAM (8GB recommended)
- GPU optional (CPU works, but slower)

---

## Step 1 — Install Dependencies

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# Install packages
pip install -r requirements.txt

# GPU support (optional, CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## Step 2 — Verify Setup

```bash
python scripts/verify_setup.py
```

Expected output: `[PASS] ALL CHECKS PASSED`

---

## Step 3 — Get Data

**Option A: Generate Synthetic Data (instant, for testing)**
```bash
python scripts/generate_synthetic_data.py --n 100 --size 256
```

**Option B: Download FloodNet Dataset**
```bash
python scripts/download_floodnet.py   # Shows instructions
```
Then place images in:
- `data/train/images/` and `data/train/masks/`
- `data/val/images/`   and `data/val/masks/`
- `data/test/images/`  and `data/test/masks/`

---

## Step 4 — Train

```bash
# Quick test (synthetic data)
python train.py --epochs 10 --batch 4 --no-amp

# Full training (FloodNet, with GPU)
python train.py --epochs 100 --batch 8

# Resume from checkpoint
python train.py --resume
```

Monitor training:
```bash
tensorboard --logdir logs/tensorboard
```

---

## Step 5 — Evaluate

```bash
python evaluation.py --split test
```

Results saved to `results/evaluation_test.txt` and `results/evaluation_test.json`.

---

## Step 6 — Predict

```bash
# Single image
python inference.py --image data/test/images/sample.png

# Batch prediction
python predict.py --input data/test/images --output outputs/ --overlay
```

---

## Step 7 — Visualize

```bash
python visualization.py --split test --n 8
```

Generates in `results/`:
- `prediction_gallery.png` — 5-row prediction grid
- `difference_maps.png` — TP/FP/FN error analysis
- `confidence_heatmaps.png` — Probability heat-maps

---

## One-Command Demo

```bash
python scripts/run_pipeline.py --epochs 10 --n_synth 100
```

This runs the complete pipeline automatically.

---

## Expected Results (FloodNet)

| Metric | Score |
|--------|-------|
| IoU | ~0.82 |
| Dice | ~0.90 |
| Precision | ~0.89 |
| Recall | ~0.91 |
| Pixel Accuracy | ~0.96 |

---

## File Reference

| File | Purpose |
|------|---------|
| `train.py` | Main training script |
| `evaluate.py` | Evaluation on val/test |
| `inference.py` | Single-image inference |
| `predict.py` | Batch prediction |
| `visualization.py` | Result visualization |
| `config.py` | All hyperparameters |
| `scripts/run_pipeline.py` | One-command demo |
| `docs/VIVA_QA.md` | 40+ viva Q&A |
| `docs/ARCHITECTURE.md` | Architecture details |

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `No images found` | Run `generate_synthetic_data.py` or populate `data/` |
| `FileNotFoundError: weights` | Run `train.py` first |
| `CUDA out of memory` | Reduce `--batch` or image size in `config.py` |
| Slow CPU training | Use `--size 256` in synthetic data, reduce batch |
| `Import error` | Run `pip install -r requirements.txt` |
