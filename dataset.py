"""
PyTorch Dataset for CGC-graded comic book images.

Expects either:
  - processed/<grade>/image.jpg  folder structure, OR
  - metadata.csv with columns: processed_path, grade, era

Grade is treated as a continuous regression target (0.5–10.0).
"""

import csv
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image


# All valid CGC grades in ascending order
CGC_GRADES = [
    0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
    5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5,
    9.0, 9.2, 9.4, 9.6, 9.8, 10.0,
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.02, 0.02)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class CGCDataset(Dataset):
    """
    Load from metadata.csv (preferred) or from folder structure.

    metadata.csv columns: processed_path, grade, era (era optional)
    """

    def __init__(
        self,
        processed_dir: Path,
        metadata_csv: Optional[Path] = None,
        train: bool = True,
        indices: Optional[list] = None,
    ):
        self.transform = get_transforms(train)
        self.samples: list[tuple[Path, float]] = []

        if metadata_csv and metadata_csv.exists():
            self._load_from_csv(metadata_csv)
        else:
            self._load_from_folders(processed_dir)

        if not self.samples:
            raise ValueError(
                f"No samples loaded. Check processed_dir={processed_dir} or metadata_csv={metadata_csv}"
            )

        if indices is not None:
            self.samples = [self.samples[i] for i in indices]

    def _load_from_csv(self, csv_path: Path, base_dir: Optional[Path] = None) -> None:
        csv_base = base_dir or csv_path.parent
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Support both column name variants
                raw = row.get("processed_path") or row.get("proc_path") or ""
                if not raw:
                    continue
                path = Path(raw)
                if not path.is_absolute():
                    path = csv_base / path
                grade = float(row["grade"])
                if path.exists():
                    self.samples.append((path, grade))

    def _load_from_folders(self, root: Path) -> None:
        for grade_dir in sorted(root.iterdir()):
            if not grade_dir.is_dir():
                continue
            try:
                grade = float(grade_dir.name)
            except ValueError:
                continue
            for img_path in grade_dir.glob("*.jpg"):
                self.samples.append((img_path, grade))
            for img_path in grade_dir.glob("*.png"):
                self.samples.append((img_path, grade))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, grade = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(grade, dtype=torch.float32)

    def grades(self) -> list[float]:
        return [g for _, g in self.samples]


def make_weighted_sampler(dataset: CGCDataset) -> WeightedRandomSampler:
    """
    Inverse-frequency sampling to counteract the heavy 9.4–9.8 skew.
    """
    grades = dataset.grades()
    grade_counts: dict[float, int] = {}
    for g in grades:
        grade_counts[g] = grade_counts.get(g, 0) + 1

    weights = [1.0 / grade_counts[g] for g in grades]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def split_dataset(
    processed_dir: Path,
    metadata_csv: Optional[Path] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple["CGCDataset", "CGCDataset", "CGCDataset"]:
    """
    Stratified split by grade bucket to preserve distribution across splits.
    """
    import random
    from collections import defaultdict

    full = CGCDataset(processed_dir, metadata_csv, train=False)
    n = len(full)

    # Group indices by grade
    grade_to_indices: dict[float, list[int]] = defaultdict(list)
    for i, (_, g) in enumerate(full.samples):
        grade_to_indices[g].append(i)

    rng = random.Random(seed)
    train_idx, val_idx, test_idx = [], [], []

    for indices in grade_to_indices.values():
        rng.shuffle(indices)
        n_train = max(1, int(len(indices) * train_ratio))
        n_val = max(1, int(len(indices) * val_ratio))
        train_idx.extend(indices[:n_train])
        val_idx.extend(indices[n_train: n_train + n_val])
        test_idx.extend(indices[n_train + n_val:])

    train_ds = CGCDataset(processed_dir, metadata_csv, train=True, indices=train_idx)
    val_ds = CGCDataset(processed_dir, metadata_csv, train=False, indices=val_idx)
    test_ds = CGCDataset(processed_dir, metadata_csv, train=False, indices=test_idx)

    return train_ds, val_ds, test_ds
