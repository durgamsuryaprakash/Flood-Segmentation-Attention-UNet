"""
config.py — Central Configuration File
Flood Segmentation in Satellite Images Using Attention U-Net
"""

import os
import torch

# ─────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────────────────────
# RANDOM SEED
# ─────────────────────────────────────────────────────────────
SEED = 42

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
ROOT_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR    = os.path.join(ROOT_DIR, "outputs")
WEIGHTS_DIR   = os.path.join(ROOT_DIR, "weights")
LOGS_DIR      = os.path.join(ROOT_DIR, "logs")
CHECKPOINT_DIR= os.path.join(ROOT_DIR, "checkpoints")
RESULTS_DIR   = os.path.join(ROOT_DIR, "results")
IMAGES_DIR    = os.path.join(ROOT_DIR, "images")

# ─── Dataset folders ──────────────────────────────────────────
TRAIN_IMG_DIR   = os.path.join(DATA_DIR, "train", "images")
TRAIN_MASK_DIR  = os.path.join(DATA_DIR, "train", "masks")
VAL_IMG_DIR     = os.path.join(DATA_DIR, "val",   "images")
VAL_MASK_DIR    = os.path.join(DATA_DIR, "val",   "masks")
TEST_IMG_DIR    = os.path.join(DATA_DIR, "test",  "images")
TEST_MASK_DIR   = os.path.join(DATA_DIR, "test",  "masks")

# ─────────────────────────────────────────────────────────────
# IMAGE SETTINGS
# ─────────────────────────────────────────────────────────────
IMAGE_HEIGHT = 512
IMAGE_WIDTH  = 512
IMAGE_CHANNELS = 3

# ─────────────────────────────────────────────────────────────
# MODEL SETTINGS
# ─────────────────────────────────────────────────────────────
NUM_CLASSES    = 1          # Binary segmentation: flood / non-flood
ENCODER_FEATURES = [64, 128, 256, 512]
BOTTLENECK_FEATURES = 1024

# ─────────────────────────────────────────────────────────────
# TRAINING HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────
BATCH_SIZE          = 4
NUM_EPOCHS          = 100
LEARNING_RATE       = 1e-4
WEIGHT_DECAY        = 1e-5
GRADIENT_CLIP_VALUE = 1.0

# Scheduler
LR_SCHEDULER        = "cosine"   # "cosine" | "step" | "plateau"
T_MAX               = 100        # For CosineAnnealingLR
ETA_MIN             = 1e-7

# Early Stopping
EARLY_STOPPING_PATIENCE = 20

# ─────────────────────────────────────────────────────────────
# LOSS FUNCTION
# ─────────────────────────────────────────────────────────────
LOSS_TYPE = "combined"   # "dice" | "bce" | "combined"
DICE_WEIGHT = 0.5
BCE_WEIGHT  = 0.5

# ─────────────────────────────────────────────────────────────
# DATALOADER
# ─────────────────────────────────────────────────────────────
NUM_WORKERS  = 4 if os.name != "nt" else 0   # Windows: 0
PIN_MEMORY   = True if DEVICE == "cuda" else False
VAL_SPLIT    = 0.15    # fraction used for validation when auto-splitting

# ─────────────────────────────────────────────────────────────
# AUGMENTATION
# ─────────────────────────────────────────────────────────────
AUGMENT_TRAIN = True
HORIZONTAL_FLIP_P = 0.5
VERTICAL_FLIP_P   = 0.5
ROTATION_LIMIT    = 30
BRIGHTNESS_LIMIT  = 0.2
CONTRAST_LIMIT    = 0.2
NORMALIZE_MEAN    = (0.485, 0.456, 0.406)
NORMALIZE_STD     = (0.229, 0.224, 0.225)

# ─────────────────────────────────────────────────────────────
# THRESHOLD
# ─────────────────────────────────────────────────────────────
PREDICTION_THRESHOLD = 0.5

# ─────────────────────────────────────────────────────────────
# CHECKPOINT
# ─────────────────────────────────────────────────────────────
BEST_MODEL_PATH      = os.path.join(WEIGHTS_DIR, "best_model.pth")
LAST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pth")
SAVE_EVERY_N_EPOCHS  = 5

# ─────────────────────────────────────────────────────────────
# MIXED PRECISION
# ─────────────────────────────────────────────────────────────
USE_AMP = True if DEVICE == "cuda" else False

# ─────────────────────────────────────────────────────────────
# TENSORBOARD
# ─────────────────────────────────────────────────────────────
TENSORBOARD_LOG_DIR = os.path.join(LOGS_DIR, "tensorboard")

# ─────────────────────────────────────────────────────────────
# AUTO-CREATE DIRECTORIES
# ─────────────────────────────────────────────────────────────
_DIRS = [
    DATA_DIR, OUTPUT_DIR, WEIGHTS_DIR, LOGS_DIR, CHECKPOINT_DIR,
    RESULTS_DIR, IMAGES_DIR,
    TRAIN_IMG_DIR, TRAIN_MASK_DIR,
    VAL_IMG_DIR,   VAL_MASK_DIR,
    TEST_IMG_DIR,  TEST_MASK_DIR,
    TENSORBOARD_LOG_DIR,
    os.path.join(ROOT_DIR, "models"),
    os.path.join(ROOT_DIR, "datasets"),
    os.path.join(ROOT_DIR, "losses"),
    os.path.join(ROOT_DIR, "metrics"),
    os.path.join(ROOT_DIR, "notebooks"),
    os.path.join(ROOT_DIR, "scripts"),
    os.path.join(ROOT_DIR, "docs"),
]

for _d in _DIRS:
    os.makedirs(_d, exist_ok=True)
