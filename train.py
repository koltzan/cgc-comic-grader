"""
Training script for CGC comic book grade regression.

Architecture: EfficientNet-B0 (ImageNet pretrained) with single regression head.
Loss: Huber (robust to rare extreme-grade outliers).
Metric: MAE in grade points; "within-0.5" accuracy.

Usage:
    python train.py \
        --processed-dir dataset/processed \
        --metadata-csv dataset/metadata.csv \
        --output-dir runs/v1
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from dataset import CGCDataset, make_weighted_sampler, split_dataset


def build_model(device: torch.device) -> nn.Module:
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 1),
    )
    return model.to(device)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_mae = 0.0
    n = 0

    for imgs, grades in loader:
        imgs, grades = imgs.to(device), grades.to(device)
        optimizer.zero_grad()
        preds = model(imgs).squeeze(1)
        loss = criterion(preds, grades)
        loss.backward()
        optimizer.step()

        batch = len(grades)
        total_loss += loss.item() * batch
        total_mae += torch.abs(preds.detach() - grades).sum().item()
        n += batch

    return total_loss / n, total_mae / n


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    within_half = 0
    n = 0

    for imgs, grades in loader:
        imgs, grades = imgs.to(device), grades.to(device)
        preds = model(imgs).squeeze(1)
        loss = criterion(preds, grades)

        batch = len(grades)
        total_loss += loss.item() * batch
        abs_err = torch.abs(preds - grades)
        total_mae += abs_err.sum().item()
        within_half += (abs_err <= 0.5).sum().item()
        n += batch

    return total_loss / n, total_mae / n, within_half / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/v1"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")

    print("Splitting dataset...")
    train_ds, val_ds, test_ds = split_dataset(
        args.processed_dir, args.metadata_csv, seed=args.seed
    )
    print(f"  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    pin = device.type == "cuda"
    sampler = make_weighted_sampler(train_ds)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.workers, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=pin,
    )

    model = build_model(device)
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_mae = math.inf
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_mae = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_mae, val_acc = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_mae": round(train_mae, 4),
            "val_loss": round(val_loss, 4),
            "val_mae": round(val_mae, 4),
            "val_within_0.5": round(val_acc, 4),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_mae={train_mae:.3f} | "
            f"val_mae={val_mae:.3f} | "
            f"within_0.5={val_acc:.1%}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), args.output_dir / "best.pt")
            print(f"  -> saved best (val_mae={best_val_mae:.3f})")

    # Save training history
    with open(args.output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Save config for reproducibility
    with open(args.output_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2, default=str)

    print(f"\nTraining complete. Best val MAE: {best_val_mae:.3f}")
    print(f"Checkpoint: {args.output_dir / 'best.pt'}")
    print(f"Run eval.py with --split test to get final test metrics.")


if __name__ == "__main__":
    main()
