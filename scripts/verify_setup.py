"""
scripts/verify_setup.py
Full environment and project integrity check.
Run before training to catch issues early.

Usage:
  python scripts/verify_setup.py
"""

import os
import sys
import importlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REQUIRED_PACKAGES = [
    "torch", "torchvision", "albumentations",
    "cv2", "numpy", "PIL", "sklearn",
    "matplotlib", "tqdm", "tensorboard",
    "pandas", "seaborn",
]

PROJECT_MODULES = [
    "config", "utils",
    "models.attention_unet",
    "losses.loss_functions",
    "metrics.segmentation_metrics",
    "datasets.floodnet_dataset",
]

PROJECT_FILES = [
    "config.py", "utils.py", "train.py", "predict.py",
    "inference.py", "evaluation.py", "visualization.py",
    "requirements.txt", "README.md", "LICENSE",
    os.path.join("docs", "PROJECT_EXPLANATION.md"),
    os.path.join("docs", "VIVA_QA.md"),
    os.path.join("docs", "ARCHITECTURE.md"),
    os.path.join("notebooks", "01_EDA.ipynb"),
    os.path.join("notebooks", "02_Results_Analysis.ipynb"),
]


def check(condition, ok_msg, fail_msg):
    if condition:
        print(f"  [OK]  {ok_msg}")
        return True
    else:
        print(f"  [FAIL]  {fail_msg}")
        return False


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    all_ok = True

    print("\n" + "=" * 55)
    print("  Flood Segmentation -- Setup Verification")
    print("=" * 55)

    # ── Python version ────────────────────────────────────────
    print("\n[1] Python Version")
    pv = sys.version_info
    all_ok &= check(
        pv.major == 3 and pv.minor >= 9,
        f"Python {pv.major}.{pv.minor}.{pv.micro} (>=3.9 required)",
        f"Python {pv.major}.{pv.minor} found -- 3.9+ required"
    )

    # ── Required packages ─────────────────────────────────────
    print("\n[2] Python Packages")
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "?")
            all_ok &= check(True, f"{pkg} ({ver})", "")
        except ImportError:
            all_ok &= check(False, "", f"{pkg} NOT installed — run: pip install -r requirements.txt")

    # ── PyTorch / CUDA ────────────────────────────────────────
    print("\n[3] PyTorch & CUDA")
    import torch
    all_ok &= check(True, f"PyTorch {torch.__version__}", "")
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        print(f"  [OK]  CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("  [INFO] CUDA not available -- will use CPU (slower but functional)")

    # ── Project modules ───────────────────────────────────────
    print("\n[4] Project Modules")
    for mod_name in PROJECT_MODULES:
        try:
            importlib.import_module(mod_name)
            all_ok &= check(True, f"import {mod_name}", "")
        except Exception as e:
            all_ok &= check(False, "", f"import {mod_name} FAILED: {e}")

    # ── Project files ─────────────────────────────────────────
    print("\n[5] Project Files")
    for fname in PROJECT_FILES:
        fpath = os.path.join(root, fname)
        all_ok &= check(
            os.path.exists(fpath),
            fname,
            f"{fname} MISSING"
        )

    # ── Model smoke test ──────────────────────────────────────
    print("\n[6] Model Smoke Test (forward pass)")
    try:
        from models import build_model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model  = build_model(device=device)
        dummy  = torch.randn(1, 3, 256, 256).to(device)
        out    = model(dummy)
        all_ok &= check(
            out.shape == (1, 1, 256, 256),
            f"Forward pass OK — output shape: {tuple(out.shape)}",
            f"Unexpected output shape: {tuple(out.shape)}"
        )
    except Exception as e:
        all_ok &= check(False, "", f"Model smoke test FAILED: {e}")

    # ── Dataset directories ───────────────────────────────────
    print("\n[7] Dataset Directories")
    import config
    dirs = {
        "Train images": config.TRAIN_IMG_DIR,
        "Train masks ": config.TRAIN_MASK_DIR,
        "Val images  ": config.VAL_IMG_DIR,
        "Val masks   ": config.VAL_MASK_DIR,
        "Test images ": config.TEST_IMG_DIR,
        "Test masks  ": config.TEST_MASK_DIR,
    }
    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    for label, d in dirs.items():
        if os.path.exists(d):
            files = [f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in img_exts]
            if files:
                print(f"  [OK]  {label}: {len(files)} images")
            else:
                print(f"  [WARN] {label}: directory exists but EMPTY -- populate with FloodNet data")
        else:
            print(f"  [WARN] {label}: directory created automatically -- populate with data")

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 55)
    if all_ok:
        print("  [PASS] ALL CHECKS PASSED -- Ready to train!")
        print("  Run: python train.py")
    else:
        print("  [FAIL] SOME CHECKS FAILED -- Fix issues above before training.")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
