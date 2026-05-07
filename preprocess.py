"""
Image preprocessing for CGC slab photos.

CGC slabs have a colored label band (showing the grade) that must be removed
before training so the model learns from comic condition, not the label text.

Label position varies by slab generation:
  - Older slabs: label at bottom
  - Newer slabs: label at top
Run with --sanity-check first on 20 images to confirm which crop to use.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


TARGET_WIDTH = 512


def detect_label_boundary(img_array: np.ndarray, from_top: bool = True) -> int:
    """
    Find where the solid-color CGC label ends by scanning row variance.

    The label is a uniform-color band; comic art has high pixel variance.
    Returns the row index where the label/cover boundary is.
    """
    gray = np.mean(img_array, axis=2)  # H x W
    h = gray.shape[0]
    row_variance = np.var(gray, axis=1)  # variance per row

    # Smooth to reduce noise
    window = max(1, h // 50)
    smoothed = np.convolve(row_variance, np.ones(window) / window, mode="same")

    threshold = np.percentile(smoothed, 30)  # label rows are low-variance

    scan_range = range(h // 4) if from_top else range(h - 1, 3 * h // 4, -1)
    for i in scan_range:
        if smoothed[i] > threshold:
            return i

    # Fallback: fixed 18% crop
    return int(h * 0.18) if from_top else int(h * 0.82)


def crop_slab(img: Image.Image, label_at_top: bool = True) -> Image.Image:
    """
    Remove the CGC grade label from a slab photo and return the comic cover crop.
    Also removes bottom barcode strip (~4%).
    """
    arr = np.array(img)
    h, w = arr.shape[:2]

    if label_at_top:
        top = detect_label_boundary(arr, from_top=True)
        bottom = int(h * 0.96)  # trim barcode at bottom
    else:
        top = 0
        label_row = detect_label_boundary(arr, from_top=False)
        bottom = label_row

    cropped = img.crop((0, top, w, bottom))
    return cropped


def resize(img: Image.Image, width: int = TARGET_WIDTH) -> Image.Image:
    ratio = width / img.width
    height = int(img.height * ratio)
    return img.resize((width, height), Image.LANCZOS)


def process_image(
    src_path: Path,
    dst_path: Path,
    label_at_top: bool = True,
    width: int = TARGET_WIDTH,
) -> None:
    img = Image.open(src_path).convert("RGB")
    img = crop_slab(img, label_at_top=label_at_top)
    img = resize(img, width=width)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst_path, quality=90)


def sanity_check(raw_dir: Path, n: int = 20, label_at_top: bool = True) -> None:
    """
    Print crop boundaries for the first N images so you can confirm orientation
    before running the full dataset.
    """
    images = list(raw_dir.rglob("*.jpg"))[:n] + list(raw_dir.rglob("*.png"))[:n]
    images = images[:n]

    if not images:
        print(f"No images found in {raw_dir}")
        return

    print(f"Sanity check — label_at_top={label_at_top}")
    print(f"{'File':<50} {'H':>5} {'crop_start':>10} {'crop_end':>8}")
    print("-" * 75)

    for p in images:
        img = Image.open(p).convert("RGB")
        arr = np.array(img)
        h, w = arr.shape[:2]

        if label_at_top:
            top = detect_label_boundary(arr, from_top=True)
            bottom = int(h * 0.96)
        else:
            top = 0
            bottom = detect_label_boundary(arr, from_top=False)

        print(f"{p.name:<50} {h:>5} {top:>10} {bottom:>8}")

    print("\nIf crop_start values look wrong, flip --label-position.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess CGC slab images")
    parser.add_argument("--raw-dir", type=Path, required=True, help="dataset/raw/")
    parser.add_argument("--processed-dir", type=Path, required=True, help="dataset/processed/")
    parser.add_argument(
        "--label-position",
        choices=["top", "bottom"],
        default="top",
        help="Where the CGC label sits in the photo",
    )
    parser.add_argument("--width", type=int, default=TARGET_WIDTH)
    parser.add_argument(
        "--sanity-check",
        action="store_true",
        help="Print crop boundaries for 20 images then exit",
    )
    args = parser.parse_args()

    label_at_top = args.label_position == "top"

    if args.sanity_check:
        sanity_check(args.raw_dir, label_at_top=label_at_top)
    else:
        # Process all images maintaining grade subfolder structure
        raw_images = list(args.raw_dir.rglob("*.jpg")) + list(args.raw_dir.rglob("*.png"))
        print(f"Processing {len(raw_images)} images...")
        for i, src in enumerate(raw_images):
            rel = src.relative_to(args.raw_dir)
            dst = args.processed_dir / rel
            process_image(src, dst, label_at_top=label_at_top, width=args.width)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(raw_images)}")
        print("Done.")
