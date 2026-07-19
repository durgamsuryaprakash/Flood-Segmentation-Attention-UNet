"""
evaluation.py — Full Evaluation Pipeline
Flood Segmentation using Attention U-Net

Usage:
  python evaluation.py
  python evaluation.py --split test
  python evaluation.py --split val --weights weights/best_model.pth
"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

import config
from utils    import get_logger, get_device
from models   import build_model
from metrics  import SegmentationMetrics, compute_all_metrics
from datasets import build_dataloaders


# ─────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Attention U-Net on FloodNet")
    parser.add_argument("--split",     type=str,   default="test",
                        choices=["val", "test"], help="Dataset split to evaluate on")
    parser.add_argument("--weights",   type=str,   default=config.BEST_MODEL_PATH)
    parser.add_argument("--batch",     type=int,   default=config.BATCH_SIZE)
    parser.add_argument("--threshold", type=float, default=config.PREDICTION_THRESHOLD)
    parser.add_argument("--output",    type=str,   default=config.RESULTS_DIR)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# EVALUATION LOOP
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(
    model      : torch.nn.Module,
    loader     ,
    device     : torch.device,
    threshold  : float,
) -> dict:
    model.eval()
    metrics = SegmentationMetrics(threshold=threshold)

    for images, masks in tqdm(loader, desc="Evaluating", unit="batch"):
        images = images.to(device, non_blocking=True)
        masks  = masks .to(device, non_blocking=True)
        preds  = model(images)
        metrics.update(preds, masks)

    return metrics.compute()


# ─────────────────────────────────────────────────────────────
# REPORT GENERATION
# ─────────────────────────────────────────────────────────────
def generate_report(results: dict, split: str, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)

    # JSON report
    json_path = os.path.join(output_dir, f"evaluation_{split}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # Text report
    txt_path  = os.path.join(output_dir, f"evaluation_{split}.txt")
    lines = [
        "=" * 55,
        f"  Flood Segmentation — Evaluation Report ({split.upper()})",
        "=" * 55,
        "",
    ]
    for metric, value in results.items():
        lines.append(f"  {metric:<25s}: {value:.4f}  ({value*100:.2f}%)")
    lines += [
        "",
        "=" * 55,
        f"  Report saved to: {txt_path}",
        "=" * 55,
    ]
    report_str = "\n".join(lines)
    with open(txt_path, "w") as f:
        f.write(report_str)

    return report_str


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = get_device()
    logger = get_logger("evaluation",
                        log_file=os.path.join(config.LOGS_DIR, "evaluation.log"))

    logger.info("=" * 55)
    logger.info("  Flood Segmentation — Evaluation")
    logger.info("=" * 55)

    # ── Build dataloaders ─────────────────────────────────────
    loaders = build_dataloaders(
        train_img_dir  = config.TRAIN_IMG_DIR,
        train_mask_dir = config.TRAIN_MASK_DIR,
        val_img_dir    = config.VAL_IMG_DIR,
        val_mask_dir   = config.VAL_MASK_DIR,
        test_img_dir   = config.TEST_IMG_DIR,
        test_mask_dir  = config.TEST_MASK_DIR,
        img_h          = config.IMAGE_HEIGHT,
        img_w          = config.IMAGE_WIDTH,
        batch_size     = args.batch,
        num_workers    = config.NUM_WORKERS,
        pin_memory     = config.PIN_MEMORY,
    )

    if args.split not in loaders:
        logger.error(
            f"Split '{args.split}' not available. "
            f"Make sure data/{args.split}/ directories exist and contain images."
        )
        sys.exit(1)

    loader = loaders[args.split]

    # ── Load model ────────────────────────────────────────────
    model = build_model(
        in_channels  = config.IMAGE_CHANNELS,
        out_channels = config.NUM_CLASSES,
        features     = config.ENCODER_FEATURES,
        device       = str(device),
    )
    if not os.path.exists(args.weights):
        logger.error(f"Weights not found: {args.weights}")
        sys.exit(1)

    ckpt       = torch.load(args.weights, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    logger.info(f"Loaded weights: {args.weights}")

    # ── Evaluate ──────────────────────────────────────────────
    results = evaluate(model, loader, device, args.threshold)

    # ── Generate report ───────────────────────────────────────
    report = generate_report(results, args.split, args.output)
    print(report)
    logger.info("Evaluation complete ✓")


if __name__ == "__main__":
    main()
