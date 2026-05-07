"""
Evaluation script for the trained CGC grade regressor.

Produces:
  - Overall MAE and within-0.5-grade accuracy
  - Per-grade-bucket breakdown (good for spotting where the model struggles)
  - Confusion-style table: predicted bucket vs true bucket

Usage:
    python eval.py \
        --checkpoint runs/v1/best.pt \
        --processed-dir dataset/processed \
        --metadata-csv dataset/metadata.csv \
        --split test
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from dataset import CGCDataset, split_dataset


GRADE_BUCKETS = [
    (0.0, 2.0, "Poor/Fair (0.5–1.5)"),
    (2.0, 4.0, "Good (2.0–3.5)"),
    (4.0, 6.0, "Very Good (4.0–5.5)"),
    (6.0, 7.5, "Fine (6.0–7.0)"),
    (7.5, 8.5, "Very Fine (7.5–8.5)"),
    (8.5, 9.2, "Near Mint- (8.5–9.0)"),
    (9.2, 9.7, "Near Mint (9.2–9.6)"),
    (9.7, 10.1, "Gem Mint (9.8–10.0)"),
]


def bucket_label(grade: float) -> str:
    for lo, hi, label in GRADE_BUCKETS:
        if lo <= grade < hi:
            return label
    return "Unknown"


def load_model(checkpoint: Path, device: torch.device) -> nn.Module:
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 1),
    )
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    all_preds, all_true = [], []
    for imgs, grades in loader:
        imgs = imgs.to(device)
        preds = model(imgs).squeeze(1).cpu()
        all_preds.extend(preds.tolist())
        all_true.extend(grades.tolist())
    return all_preds, all_true


def print_report(preds: list[float], true: list[float]) -> dict:
    n = len(preds)
    abs_errors = [abs(p - t) for p, t in zip(preds, true)]
    mae = sum(abs_errors) / n
    within_half = sum(1 for e in abs_errors if e <= 0.5) / n
    within_one = sum(1 for e in abs_errors if e <= 1.0) / n

    print(f"\n{'='*55}")
    print(f"  Overall Results  (n={n})")
    print(f"{'='*55}")
    print(f"  MAE (grade points):    {mae:.3f}")
    print(f"  Within ±0.5:           {within_half:.1%}")
    print(f"  Within ±1.0:           {within_one:.1%}")

    # Per-bucket breakdown
    bucket_data: dict[str, dict] = defaultdict(lambda: {"errors": [], "preds": []})
    for p, t in zip(preds, true):
        label = bucket_label(t)
        bucket_data[label]["errors"].append(abs(p - t))
        bucket_data[label]["preds"].append(p)

    print(f"\n{'Bucket':<30} {'N':>5} {'MAE':>6} {'±0.5':>6}")
    print("-" * 55)
    results_by_bucket = {}
    for _, _, label in GRADE_BUCKETS:
        d = bucket_data.get(label)
        if not d or not d["errors"]:
            continue
        errors = d["errors"]
        bucket_mae = sum(errors) / len(errors)
        bucket_acc = sum(1 for e in errors if e <= 0.5) / len(errors)
        print(f"  {label:<28} {len(errors):>5} {bucket_mae:>6.3f} {bucket_acc:>5.1%}")
        results_by_bucket[label] = {"n": len(errors), "mae": bucket_mae, "within_0.5": bucket_acc}

    print(f"{'='*55}\n")

    return {
        "n": n,
        "mae": mae,
        "within_0.5": within_half,
        "within_1.0": within_one,
        "by_bucket": results_by_bucket,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None, help="Save JSON results here")
    args = parser.parse_args()

    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )

    train_ds, val_ds, test_ds = split_dataset(
        args.processed_dir, args.metadata_csv, seed=args.seed
    )
    ds = {"train": train_ds, "val": val_ds, "test": test_ds}[args.split]
    print(f"Evaluating on {args.split} split ({len(ds)} samples)")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    model = load_model(args.checkpoint, device)

    preds, true = run_inference(model, loader, device)
    results = print_report(preds, true)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
