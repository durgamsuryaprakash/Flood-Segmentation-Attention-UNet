"""Central project configuration for flood segmentation."""

import os
from pathlib import Path

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

# src/flood_segmentation/config.py -> repository root
ROOT_DIR = str(Path(__file__).resolve().parents[2])
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
WEIGHTS_DIR = os.path.join(ROOT_DIR, "weights")
LOGS_DIR = os.path.join(ROOT_DIR, "logs")
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
SCREENSHOTS_DIR = os.path.join(ROOT_DIR, "screenshots")

TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train", "images")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train", "masks")
VAL_IMG_DIR = os.path.join(DATA_DIR, "val", "images")
VAL_MASK_DIR = os.path.join(DATA_DIR, "val", "masks")
TEST_IMG_DIR = os.path.join(DATA_DIR, "test", "images")
TEST_MASK_DIR = os.path.join(DATA_DIR, "test", "masks")

IMAGE_HEIGHT = 512
IMAGE_WIDTH = 512
IMAGE_CHANNELS = 3

NUM_CLASSES = 1
ENCODER_FEATURES = [64, 128, 256, 512]
BOTTLENECK_FEATURES = 1024

BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 2e-4
GRADIENT_CLIP_VALUE = 1.0

LR_SCHEDULER = "cosine"
T_MAX = 40
ETA_MIN = 1e-6
EARLY_STOPPING_PATIENCE = 10

LOSS_TYPE = "combined"
DICE_WEIGHT = 0.7
BCE_WEIGHT = 0.3

NUM_WORKERS = 4 if os.name != "nt" else 0
PIN_MEMORY = DEVICE == "cuda"
VAL_SPLIT = 0.15

AUGMENT_TRAIN = True
HORIZONTAL_FLIP_P = 0.5
VERTICAL_FLIP_P = 0.5
ROTATION_LIMIT = 30
BRIGHTNESS_LIMIT = 0.2
CONTRAST_LIMIT = 0.2
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)

PREDICTION_THRESHOLD = 0.38

BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "best_model.pth")
LAST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pth")
SAVE_EVERY_N_EPOCHS = 5

USE_AMP = DEVICE == "cuda"
TENSORBOARD_LOG_DIR = os.path.join(LOGS_DIR, "tensorboard")

_DIRS = [
    DATA_DIR,
    OUTPUT_DIR,
    WEIGHTS_DIR,
    LOGS_DIR,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    ASSETS_DIR,
    SCREENSHOTS_DIR,
    TRAIN_IMG_DIR,
    TRAIN_MASK_DIR,
    VAL_IMG_DIR,
    VAL_MASK_DIR,
    TEST_IMG_DIR,
    TEST_MASK_DIR,
    TENSORBOARD_LOG_DIR,
]

for directory in _DIRS:
    os.makedirs(directory, exist_ok=True)
