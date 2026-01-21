"""
Training script for CS-FFN

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/vit_base.yaml --compression_ratio 0.2
"""

import os
import sys
import argparse
import time
from datetime import datetime
from pathlib import Path

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from cs_ffn.models.vit import create_cs_vit, create_optimizer, CSViT
from cs_ffn.data.datasets import create_dataloaders, MixupCutmix


def parse_args():
    parser = argparse.ArgumentParser(description="Train CS-FFN model")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                       help="Path to config file")
    parser.add_argument("--data_dir", type=str, default=None,
                       help="Override data directory")
    parser.add_argument("--compression_ratio", type=float, default=None,
                       help="Override compression ratio")
    parser.add_argument("--measurement_type", type=str, default=None,
                       help="Override measurement type")
    parser.add_argument("--recovery_type", type=str, default=None,
                       help="Override recovery type")
    parser.add_argument("--epochs", type=int, default=None,
                       help="Override number of epochs")
    parser.add_argument("--batch_size", type=int, default=None,
                       help="Override batch size")
    parser.add_argument("--lr", type=float, default=None,
                       help="Override learning rate")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--no_wandb", action="store_true",
                       help="Disable wandb logging")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def update_config(config: dict, args) -> dict:
    """Update config with command line arguments"""
    if args.data_dir:
        config["data"]["data_dir"] = args.data_dir
    if args.compression_ratio:
        config["cs_ffn"]["compression_ratio"] = args.compression_ratio
    if args.measurement_type:
        config["cs_ffn"]["measurement_type"] = args.measurement_type
    if args.recovery_type:
        config["cs_ffn"]["recovery_type"] = args.recovery_type
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["base_lr"] = args.lr
    if args.no_wandb:
        config["logging"]["use_wandb"] = False
    return config


def setup_wandb(config: dict):
    """Setup Weights & Biases logging"""
    if not config["logging"]["use_wandb"]:
        return None

    try:
        import wandb
        run_name = config["logging"].get("run_name")
        if run_name is None:
            run_name = f"csffn_{config['cs_ffn']['compression_ratio']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        wandb.init(
            project=config["logging"]["project_name"],
            name=run_name,
            config=config,
        )
        return wandb
    except ImportError:
        print("wandb not installed, skipping logging")
        return None


def create_model(config: dict, device: torch.device) -> CSViT:
    """Create CS-ViT model from config"""
    cs_config = config["cs_ffn"]
    model_config = config["model"]

    model = create_cs_vit(
        model_name=model_config["name"],
        compression_ratio=cs_config["compression_ratio"],
        measurement_type=cs_config["measurement_type"],
        recovery_type=cs_config["recovery_type"],
        pretrained=model_config["pretrained"],
        num_classes=model_config["num_classes"],
        replace_layers=cs_config.get("replace_layers"),
        freeze_non_cs=config["training"].get("freeze_non_cs", False),
        activation=cs_config.get("activation", "gelu"),
        dropout=cs_config.get("dropout", 0.0),
        decoder_hidden_dims=cs_config.get("decoder_hidden_dims"),
        num_ista_iterations=cs_config.get("num_ista_iterations", 10),
        ista_lambda=cs_config.get("ista_lambda", 0.1),
    )

    return model.to(device)


def create_scheduler(optimizer, config: dict, steps_per_epoch: int):
    """Create learning rate scheduler"""
    training_config = config["training"]
    epochs = training_config["epochs"]
    warmup_epochs = training_config.get("warmup_epochs", 5)
    min_lr = training_config.get("min_lr", 1e-6)

    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        else:
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return max(min_lr / training_config["base_lr"],
                      0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item()))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: nn.Module,
    train_loader,
    optimizer,
    scheduler,
    criterion,
    device: torch.device,
    epoch: int,
    config: dict,
    scaler: GradScaler = None,
    mixup_fn = None,
    wandb_run = None,
):
    """Train for one epoch"""
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Apply mixup/cutmix
        if mixup_fn is not None:
            images, labels_mixed = mixup_fn(images, labels)
            use_soft_labels = True
        else:
            use_soft_labels = False

        optimizer.zero_grad()

        # Forward pass with AMP
        if scaler is not None:
            with autocast():
                outputs = model(images)
                if use_soft_labels:
                    loss = -torch.sum(F.log_softmax(outputs, dim=1) * labels_mixed, dim=1).mean()
                else:
                    loss = criterion(outputs, labels)

            scaler.scale(loss).backward()

            # Gradient clipping
            if config["training"].get("clip_grad_norm", 0) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config["training"]["clip_grad_norm"]
                )

            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if use_soft_labels:
                loss = -torch.sum(F.log_softmax(outputs, dim=1) * labels_mixed, dim=1).mean()
            else:
                loss = criterion(outputs, labels)

            loss.backward()

            if config["training"].get("clip_grad_norm", 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config["training"]["clip_grad_norm"]
                )

            optimizer.step()

        scheduler.step()

        # Statistics
        total_loss += loss.item()
        if not use_soft_labels:
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        # Update progress bar
        pbar.set_postfix({
            'loss': total_loss / (batch_idx + 1),
            'lr': scheduler.get_last_lr()[0],
        })

        # Log to wandb
        if wandb_run and batch_idx % config["logging"].get("log_freq", 100) == 0:
            wandb_run.log({
                "train/loss": loss.item(),
                "train/lr": scheduler.get_last_lr()[0],
                "train/step": epoch * len(train_loader) + batch_idx,
            })

    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total if total > 0 else 0

    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader,
    criterion,
    device: torch.device,
):
    """Evaluate model on validation set"""
    model.eval()

    total_loss = 0
    correct_top1 = 0
    correct_top5 = 0
    total = 0

    for images, labels in tqdm(val_loader, desc="Evaluating"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item()

        # Top-1 accuracy
        _, predicted = outputs.max(1)
        correct_top1 += predicted.eq(labels).sum().item()

        # Top-5 accuracy
        _, pred_top5 = outputs.topk(5, 1, True, True)
        correct_top5 += pred_top5.eq(labels.view(-1, 1).expand_as(pred_top5)).any(1).sum().item()

        total += labels.size(0)

    avg_loss = total_loss / len(val_loader)
    top1_acc = 100. * correct_top1 / total
    top5_acc = 100. * correct_top5 / total

    return avg_loss, top1_acc, top5_acc


def save_checkpoint(
    model: nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    best_acc: float,
    config: dict,
    filename: str,
):
    """Save training checkpoint"""
    checkpoint_dir = Path(config["logging"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_acc": best_acc,
        "config": config,
    }

    torch.save(checkpoint, checkpoint_dir / filename)


def main():
    args = parse_args()

    # Load and update config
    config = load_config(args.config)
    config = update_config(config, args)

    # Setup device
    device = torch.device(config["hardware"]["device"] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Set seed
    seed = config["hardware"]["seed"]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Setup wandb
    wandb_run = setup_wandb(config)

    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_dataloaders(config)
    print(f"Train: {len(train_loader)} batches, Val: {len(val_loader)} batches")

    # Create model
    print("Creating model...")
    model = create_model(config, device)

    # Print model info
    compression_stats = model.get_compression_stats()
    print(f"Compression stats: {compression_stats}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}, Trainable: {trainable_params:,}")

    # Create optimizer and scheduler
    optimizer = create_optimizer(
        model,
        base_lr=config["training"]["base_lr"],
        cs_lr_multiplier=config["training"]["cs_lr_multiplier"],
        weight_decay=config["training"]["weight_decay"],
    )

    scheduler = create_scheduler(optimizer, config, len(train_loader))

    # Loss function
    label_smoothing = config["training"].get("label_smoothing", 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # Mixup/Cutmix
    mixup_fn = None
    mixup_alpha = config["training"].get("mixup_alpha", 0)
    cutmix_alpha = config["training"].get("cutmix_alpha", 0)
    if mixup_alpha > 0 or cutmix_alpha > 0:
        mixup_fn = MixupCutmix(
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            num_classes=config["model"]["num_classes"],
        )

    # AMP scaler
    scaler = GradScaler() if config["hardware"].get("amp", True) else None

    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0
    if args.resume:
        print(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint["best_acc"]

    # Training loop
    print("Starting training...")
    epochs = config["training"]["epochs"]

    for epoch in range(start_epoch, epochs):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, epoch, config, scaler, mixup_fn, wandb_run
        )

        # Evaluate
        if (epoch + 1) % config["evaluation"]["eval_freq"] == 0:
            val_loss, top1_acc, top5_acc = evaluate(
                model, val_loader, criterion, device
            )

            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Top-1: {top1_acc:.2f}%, Top-5: {top5_acc:.2f}%")

            # Log to wandb
            if wandb_run:
                wandb_run.log({
                    "epoch": epoch + 1,
                    "val/loss": val_loss,
                    "val/top1_acc": top1_acc,
                    "val/top5_acc": top5_acc,
                })

            # Save best model
            if top1_acc > best_acc:
                best_acc = top1_acc
                if config["logging"]["save_best"]:
                    save_checkpoint(
                        model, optimizer, scheduler, epoch, best_acc, config,
                        "best_model.pth"
                    )

        # Save checkpoint
        if (epoch + 1) % config["evaluation"]["save_freq"] == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, best_acc, config,
                f"checkpoint_epoch_{epoch+1}.pth"
            )

    # Final save
    save_checkpoint(
        model, optimizer, scheduler, epochs - 1, best_acc, config,
        "final_model.pth"
    )

    print(f"\nTraining complete! Best accuracy: {best_acc:.2f}%")

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
