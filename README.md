# CGC Comic Book Grade Regressor

EfficientNet-B0 regression model trained to predict CGC comic book grades (0.5–10.0) from slab photos.

## Dataset

Images sourced from the [CGC Gallery](https://www.cgccomics.com/gallery-comics/). Each slab photo is preprocessed by cropping out the CGC label band (top 18%) and barcode strip (bottom 5%) so the model learns from comic condition, not the label text. Grade labels are parsed from the image filenames — no OCR required.

`sample_dataset/` contains up to 5 representative images per grade for reference. Run the full scraper to collect the complete dataset (~80K images).

## Setup

```bash
pip install -r requirements.txt
```

Requirements: Python 3.10+, PyTorch 2.2+, torchvision 0.17+, Pillow, NumPy.

## Usage

### 1. Preprocessing (sanity check first)

```bash
# Confirm label crop orientation on 20 images before full run
python preprocess.py --raw-dir dataset/raw --processed-dir dataset/processed \
  --label-position top --sanity-check

# Process all raw images
python preprocess.py --raw-dir dataset/raw --processed-dir dataset/processed \
  --label-position top
```

### 2. Training

```bash
python train.py \
  --processed-dir dataset/processed \
  --metadata-csv dataset/metadata.csv \
  --output-dir runs/v1 \
  --epochs 30 \
  --batch-size 16 \
  --workers 0
```

Checkpoints saved to `runs/v1/best.pt`. Training history written to `runs/v1/history.json`.

### 3. Evaluation

```bash
python eval.py \
  --checkpoint runs/v1/best.pt \
  --processed-dir dataset/processed \
  --metadata-csv dataset/metadata.csv \
  --split test
```

Outputs MAE, within-±0.5 accuracy, and a per-grade-bucket breakdown.

## Results (210-image pilot)

| Metric | Value |
|---|---|
| Test MAE | 1.255 grade points |
| Within ±0.5 | 25.6% |
| Within ±1.0 | 46.2% |

Trained on 142 images, validated on 29, tested on 39. Performance is expected to improve substantially with the full dataset (~80K images).

## Files

| File | Purpose |
|---|---|
| `preprocess.py` | Crop label band, resize images |
| `dataset.py` | PyTorch Dataset class, stratified split, weighted sampler |
| `train.py` | Training loop — EfficientNet-B0, Huber loss, cosine LR |
| `eval.py` | Evaluation with per-grade-bucket metrics |
| `sample_dataset/` | Up to 5 sample images per grade |
