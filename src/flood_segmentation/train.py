"""
train.py - Production Training Pipeline
Flood Segmentation in Satellite Images using Attention U-Net

Usage:
  python train.py
  python train.py --resume                  # resume from last checkpoint
  python train.py --epochs 50 --batch 8    # override config values
"""

import os
import sys
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from . import config
from .utils import (
    set_seed, get_device, get_logger,
    save_checkpoint, load_checkpoint,
    EarlyStopping, MetricTracker, count_parameters, plot_training_curves
)
from .models     import build_model
from .losses     import get_loss_function
from .metrics    import SegmentationMetrics
from .datasets   import build_dataloaders

# ARGUMENT PARSING

def parse_args():
    parser = argparse.ArgumentParser(description="Train Attention U-Net for Flood Segmentation")
    parser.add_argument("--epochs",    type=int,   default=config.NUM_EPOCHS)
    parser.add_argument("--batch",     type=int,   default=config.BATCH_SIZE)
    parser.add_argument("--lr",        type=float, default=config.LEARNING_RATE)
    parser.add_argument("--loss",      type=str,   default=config.LOSS_TYPE,
                        choices=["dice", "bce", "combined"])
    parser.add_argument("--resume",    action="store_true",
                        help="Resume training from last checkpoint")
    parser.add_argument("--no-amp",    action="store_true",
                        help="Disable mixed precision training")
    return parser.parse_args()

# ONE EPOCH TRAINING

def train_one_epoch(model, loader, optimizer, loss_fn, scaler, device, tracker):
    model.train()
    seg_metrics = SegmentationMetrics(threshold=config.PREDICTION_THRESHOLD)
    total_loss  = 0.0

    pbar = tqdm(loader, desc="  Train", leave=False, unit="batch")
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)
        if masks.ndim == 3:
            masks = masks.unsqueeze(1)

        optimizer.zero_grad()

        with autocast(device_type=device.type, enabled=scaler is not None):
            preds = model(images)
            loss  = loss_fn(preds, masks)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_VALUE)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_VALUE)
            optimizer.step()

        seg_metrics.update(preds.detach(), masks.detach())
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    metrics  = seg_metrics.compute()
    tracker.update(
        train_loss=avg_loss,
        train_iou=metrics["iou"],
        train_dice=metrics["dice"],
        train_precision=metrics["precision"],
        train_recall=metrics["recall"],
        train_f1=metrics["f1"],
        train_pixel_accuracy=metrics["pixel_accuracy"],
    )
    return avg_loss, metrics

# ONE EPOCH VALIDATION

@torch.no_grad()
def validate_one_epoch(model, loader, loss_fn, device, tracker):
    model.eval()
    seg_metrics = SegmentationMetrics(threshold=config.PREDICTION_THRESHOLD)
    total_loss  = 0.0

    pbar = tqdm(loader, desc="  Val  ", leave=False, unit="batch")
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)
        if masks.ndim == 3:
            masks = masks.unsqueeze(1)

        preds = model(images)
        loss  = loss_fn(preds, masks)

        seg_metrics.update(preds, masks)
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    metrics  = seg_metrics.compute()
    tracker.update(
        val_loss=avg_loss,
        val_iou=metrics["iou"],
        val_dice=metrics["dice"],
        val_precision=metrics["precision"],
        val_recall=metrics["recall"],
        val_f1=metrics["f1"],
        val_pixel_accuracy=metrics["pixel_accuracy"],
    )
    return avg_loss, metrics

def compute_positive_pixel_weight(loader, device):
    """Compute BCE pos_weight from training masks to address class imbalance."""
    positive = 0.0
    total = 0.0
    for _, masks in loader:
        masks = masks.view(-1).float()
        positive += masks.sum().item()
        total += masks.numel()
    if positive == 0 or total == 0:
        return None
    negative = total - positive
    weight = negative / positive if positive > 0 else None
    return torch.tensor(weight, device=device) if weight is not None else None

# MAIN TRAINING LOOP

def main():
    args = parse_args()

    #  Setup
    set_seed(config.SEED)
    device = get_device()
    logger = get_logger(
        "train",
        log_file=os.path.join(config.LOGS_DIR, "train.log")
    )
    writer = SummaryWriter(log_dir=config.TENSORBOARD_LOG_DIR)

    logger.info("=" * 60)
    logger.info("  Flood Segmentation - Attention U-Net Training")
    logger.info("=" * 60)
    logger.info(f"  Device  : {device}")
    logger.info(f"  Epochs  : {args.epochs}")
    logger.info(f"  Batch   : {args.batch}")
    logger.info(f"  LR      : {args.lr}")
    logger.info(f"  Loss    : {args.loss}")
    logger.info(f"  AMP     : {config.USE_AMP and not args.no_amp}")
    logger.info("=" * 60)

    #  Dataset
    logger.info("[1/5] Building dataloaders ...")
    try:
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
            val_split      = config.VAL_SPLIT,
        )
    except RuntimeError as e:
        logger.error(f"Dataset error: {e}")
        logger.error(
            "Please place your FloodNet data under:\n"
            f"  Train images : {config.TRAIN_IMG_DIR}\n"
            f"  Train masks  : {config.TRAIN_MASK_DIR}\n"
            f"  Val   images : {config.VAL_IMG_DIR}\n"
            f"  Val   masks  : {config.VAL_MASK_DIR}\n"
        )
        sys.exit(1)

    train_loader = loaders["train"]
    val_loader   = loaders["val"]

    #  Model
    logger.info("[2/5] Building model ...")
    model = build_model(
        in_channels  = config.IMAGE_CHANNELS,
        out_channels = config.NUM_CLASSES,
        features     = config.ENCODER_FEATURES,
        device       = str(device),
    )
    count_parameters(model)

    #  Loss / Optimizer / Scheduler
    logger.info("[3/5] Setting up loss, optimizer, scheduler ...")
    pos_weight = compute_positive_pixel_weight(train_loader, device)
    if pos_weight is not None:
        logger.info(f"  Class imbalance pos_weight = {pos_weight:.4f}")
    loss_fn = get_loss_function(
        args.loss, config.DICE_WEIGHT, config.BCE_WEIGHT,
        pos_weight=pos_weight,
    )
    optimizer = optim.AdamW(
        model.parameters(),
        lr           = args.lr,
        weight_decay = config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=config.ETA_MIN
    )

    # Mixed precision scaler
    use_amp = config.USE_AMP and not args.no_amp and device.type == "cuda"
    scaler  = GradScaler(device="cuda") if use_amp else None

    #  Resume
    start_epoch  = 0
    best_val_loss = float("inf")
    best_val_dice = float("-inf")

    if args.resume and os.path.exists(config.LAST_CHECKPOINT_PATH):
        logger.info(f"[Resume] Loading checkpoint: {config.LAST_CHECKPOINT_PATH}")
        ckpt = load_checkpoint(
            config.LAST_CHECKPOINT_PATH, model, optimizer, scheduler, device=str(device)
        )
        start_epoch   = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        best_val_dice = ckpt.get("best_val_dice", float("-inf"))
        logger.info(f"[Resume] Resuming from epoch {start_epoch}")

    #  Trackers
    tracker       = MetricTracker(
        "train_loss", "train_iou", "train_dice",
        "val_loss", "val_iou", "val_dice",
        "val_precision", "val_recall", "val_f1", "val_pixel_accuracy"
    )
    early_stop    = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE)

    #  Training loop
    logger.info("[4/5] Starting training ...\n")
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_loss, train_m = train_one_epoch(
            model, train_loader, optimizer, loss_fn, scaler, device, tracker
        )
        val_loss,   val_m   = validate_one_epoch(
            model, val_loader, loss_fn, device, tracker
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_avgs = tracker.epoch_end()
        elapsed    = time.time() - t0

        #  Logging
        logger.info(
            f"Epoch [{epoch+1:03d}/{args.epochs}] "
            f"| TrainLoss: {train_loss:.4f} "
            f"| ValLoss: {val_loss:.4f} "
            f"| Train Dice: {train_m['dice']:.4f} "
            f"| Val Dice: {val_m['dice']:.4f} "
            f"| Train IoU: {train_m['iou']:.4f} "
            f"| Val IoU: {val_m['iou']:.4f} "
            f"| Precision: {val_m['precision']:.4f} "
            f"| Recall: {val_m['recall']:.4f} "
            f"| F1: {val_m['f1']:.4f} "
            f"| Pixel Acc: {val_m['pixel_accuracy']:.4f} "
            f"| LR: {current_lr:.2e} "
            f"| {elapsed:.1f}s"
        )

        # TensorBoard
        writer.add_scalar("Loss/Train",    train_loss,          epoch + 1)
        writer.add_scalar("Loss/Val",      val_loss,            epoch + 1)
        writer.add_scalar("IoU/Train",     train_m["iou"],      epoch + 1)
        writer.add_scalar("IoU/Val",       val_m["iou"],        epoch + 1)
        writer.add_scalar("Dice/Train",    train_m["dice"],     epoch + 1)
        writer.add_scalar("Dice/Val",      val_m["dice"],       epoch + 1)
        writer.add_scalar("LR",            current_lr,          epoch + 1)

        #  Checkpoint
        is_best = val_m["dice"] > best_val_dice
        if is_best:
            best_val_dice = val_m["dice"]
            best_val_loss = val_loss

        state = {
            "epoch"                : epoch,
            "model_state_dict"     : model.state_dict(),
            "optimizer_state_dict" : optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss"        : best_val_loss,
            "best_val_dice"        : best_val_dice,
            "val_metrics"          : val_m,
        }
        save_checkpoint(
            state,
            filepath  = config.LAST_CHECKPOINT_PATH,
            is_best   = is_best,
            best_path = config.BEST_MODEL_PATH,
        )

        if (epoch + 1) % config.SAVE_EVERY_N_EPOCHS == 0:
            periodic_path = os.path.join(
                config.CHECKPOINT_DIR, f"checkpoint_epoch{epoch+1:03d}.pth"
            )
            torch.save(state, periodic_path)

        #  Early stopping
        if early_stop(val_loss):
            logger.info(f"Early stopping at epoch {epoch+1}.")
            break

    #  Post-training
    logger.info("\n[5/5] Training complete. Saving curves ...")
    writer.close()

    history = {k: tracker.get_history(k) for k in [
        "train_loss", "val_loss",
        "train_iou", "val_iou",
        "train_dice", "val_dice",
        "train_precision", "val_precision",
        "train_recall", "val_recall",
        "train_f1", "val_f1",
        "train_pixel_accuracy", "val_pixel_accuracy",
    ]}
    plot_training_curves(history, save_dir=config.RESULTS_DIR)

    logger.info(f"Best Val Dice : {best_val_dice:.6f}")
    logger.info(f"Best Val Loss : {best_val_loss:.6f}")
    logger.info(f"Best model    : {config.BEST_MODEL_PATH}")
    logger.info("Done OK")

if __name__ == "__main__":
    main()
