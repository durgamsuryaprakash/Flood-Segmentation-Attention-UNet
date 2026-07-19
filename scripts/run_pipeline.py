"""
scripts/run_pipeline.py
────────────────────────────────────────────────────────────
Full end-to-end demo pipeline for the Flood Segmentation project.

Usage:
  python scripts/run_pipeline.py                 # uses synthetic data
  python scripts/run_pipeline.py --epochs 5      # quick test
  python scripts/run_pipeline.py --epochs 50     # proper training

Steps:
  1. Generate synthetic data (if data directories are empty)
  2. Verify environment
  3. Train model
  4. Evaluate on test set
  5. Batch predict on test images
  6. Visualise results
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

# ── Add project root to path ──────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config


def run(cmd: str, description: str) -> int:
    """Run a command and print its output live."""
    print(f"\n{'─'*60}")
    print(f"  STEP: {description}")
    print(f"  CMD : {cmd}")
    print(f"{'─'*60}\n")
    result = subprocess.run(cmd, shell=True, cwd=ROOT)
    return result.returncode


def count_images(directory: str) -> int:
    """Count image files in a directory."""
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    p = Path(directory)
    if not p.exists():
        return 0
    return len([f for f in p.iterdir() if f.suffix.lower() in exts])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Flood Segmentation — Full Pipeline Demo"
    )
    parser.add_argument("--epochs",    type=int, default=10,
                        help="Number of training epochs (default 10)")
    parser.add_argument("--batch",     type=int, default=4,
                        help="Batch size (default 4)")
    parser.add_argument("--n_synth",   type=int, default=100,
                        help="Synthetic samples per split (default 100)")
    parser.add_argument("--skip_synth", action="store_true",
                        help="Skip synthetic data generation (use existing data)")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training (use existing weights)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  Flood Segmentation — Attention U-Net Pipeline Demo")
    print("=" * 60)

    # ── Step 1: Synthetic data ────────────────────────────────
    if not args.skip_synth:
        n_train = count_images(config.TRAIN_IMG_DIR)
        if n_train == 0:
            rc = run(
                f"python scripts/generate_synthetic_data.py --n {args.n_synth} --size 256",
                "Generate synthetic flood data"
            )
            if rc != 0:
                print("[ERROR] Data generation failed.")
                sys.exit(rc)
        else:
            print(f"\n[INFO] Data already exists ({n_train} train images). Skipping generation.")

    # ── Step 2: Verify setup ──────────────────────────────────
    rc = run("python scripts/verify_setup.py", "Verify environment")
    if rc != 0:
        print("[WARN] Some checks failed — proceeding anyway.")

    # ── Step 3: Train ─────────────────────────────────────────
    if not args.skip_train:
        rc = run(
            f"python train.py --epochs {args.epochs} --batch {args.batch} --no-amp",
            f"Train Attention U-Net ({args.epochs} epochs)"
        )
        if rc != 0:
            print("[ERROR] Training failed.")
            sys.exit(rc)
    else:
        print("\n[INFO] Skipping training (--skip_train).")

    # ── Step 4: Evaluation ────────────────────────────────────
    if os.path.exists(config.BEST_MODEL_PATH):
        rc = run(
            f"python evaluation.py --split test --weights {config.BEST_MODEL_PATH}",
            "Evaluate on test set"
        )
    else:
        print(f"\n[WARN] No weights at {config.BEST_MODEL_PATH}. Skipping evaluation.")

    # ── Step 5: Batch predict ─────────────────────────────────
    if os.path.exists(config.BEST_MODEL_PATH):
        rc = run(
            f"python predict.py --input {config.TEST_IMG_DIR} --output {config.OUTPUT_DIR} --overlay",
            "Batch predict on test images"
        )

    # ── Step 6: Visualise ─────────────────────────────────────
    if os.path.exists(config.BEST_MODEL_PATH):
        rc = run(
            f"python visualization.py --split test --n 4 --output {config.RESULTS_DIR}",
            "Generate visualisations"
        )

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Best model  : {config.BEST_MODEL_PATH}")
    print(f"  Results     : {config.RESULTS_DIR}")
    print(f"  Predictions : {config.OUTPUT_DIR}")
    print(f"  Logs        : {config.LOGS_DIR}")
    print(f"\n  View training curves:")
    print(f"    tensorboard --logdir {config.TENSORBOARD_LOG_DIR}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
