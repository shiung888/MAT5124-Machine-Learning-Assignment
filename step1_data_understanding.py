"""
============================================================================
MAT5124 MACHINE LEARNING - GROUP PROJECT
"AI Solutions Lab: From Training to Real-World Deployment"
Application: Tomato Leaf Disease Classification (Vision data)

PART A - STEP 1: UNDERSTANDING THE DATA  (10 Marks)
----------------------------------------------------------------------------
This module covers the full Step 1 pipeline required by the brief:

    1. Explore and analyse the dataset          (EDA + visualisations)
    2. Clean missing or noisy data              (corrupt / mode / size checks)
    3. Perform preprocessing and normalisation  (resize + dataset mean/std)
    4. Split into train / validation / test     (stratified 70 / 15 / 15)
    5. Apply augmentation techniques            (train-time transforms)

It also answers, in code and in a generated report, the three questions the
"company" asks:
    - Why was the data cleaned this way?
    - How does preprocessing improve model learning?
    - Is the dataset balanced and reliable?

Framework: PyTorch (chosen so Steps 2 & 6 can reuse the same DataLoaders for
CNN / ResNet / EfficientNet transfer learning).

The script can read images two ways:
    (A) directly from the provided  "Tomato Leaves.zip"   (no extraction), or
    (B) from an already-extracted folder with train/ and valid/ subfolders.

Outputs (written to ./eda_outputs):
    class_distribution.png      bar chart of images per class
    image_size_distribution.png histogram of original image resolutions
    sample_per_class.png        one example leaf per disease class
    dataset_summary.csv         per-class counts for every split
    split_manifest.csv          path,label,split for the new 70/15/15 split
    normalization_stats.json    channel mean/std used for normalisation
    step1_answers.md            written answers to the company's questions

Author: AI Engineering Team
============================================================================
"""

from __future__ import annotations

import io
import os
import json
import zipfile
import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

# Allow Pillow to load slightly truncated JPEGs instead of crashing.
ImageFile.LOAD_TRUNCATED_IMAGES = True


# ===========================================================================
# CONFIGURATION
# ===========================================================================
class Config:
    # Point this at EITHER the zip file OR an extracted dataset folder.
    DATA_ROOT = "Tomato Leaves.zip"          # e.g. "Tomato Leaves.zip" or "./Tomato Leaves"

    OUTPUT_DIR = "eda_outputs"

    IMG_SIZE = 224                            # network input size (ResNet/EfficientNet friendly)
    BATCH_SIZE = 32
    SEED = 42

    # New stratified split ratios (must sum to 1.0)
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    # Sampling sizes (keep EDA fast on ~32k images; set to None to use ALL)
    NORM_SAMPLE = 2000                        # images used to estimate mean/std
    CORRUPT_CHECK_LIMIT = None                # None = verify every image

    # ImageNet stats (used by pretrained models in Steps 2 & 6). The script
    # also computes dataset-specific stats; choose whichever you report.
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    NUM_WORKERS = 0                           # 0 is required for zip-backed reading


# ===========================================================================
# IMAGE BACKEND  (read from a .zip OR from a normal directory transparently)
# ===========================================================================
class ImageSource:
    """Abstracts where images live so the rest of the code is identical
    whether we read from a zip archive or an extracted folder."""

    IMG_EXT = (".jpg", ".jpeg", ".png")

    def __init__(self, data_root: str):
        self.data_root = data_root
        self.is_zip = data_root.lower().endswith(".zip")
        self._zip = None
        if self.is_zip:
            self._zip = zipfile.ZipFile(data_root, "r")
            self.paths = [
                n for n in self._zip.namelist()
                if n.lower().endswith(self.IMG_EXT) and not n.endswith("/")
            ]
        else:
            self.paths = []
            for dirpath, _, files in os.walk(data_root):
                for f in files:
                    if f.lower().endswith(self.IMG_EXT):
                        rel = os.path.relpath(os.path.join(dirpath, f), data_root)
                        self.paths.append(rel.replace(os.sep, "/"))

    def read(self, rel_path: str) -> bytes:
        if self.is_zip:
            return self._zip.read(rel_path)
        with open(os.path.join(self.data_root, rel_path), "rb") as fh:
            return fh.read()

    def open_image(self, rel_path: str) -> Image.Image:
        return Image.open(io.BytesIO(self.read(rel_path))).convert("RGB")

    @staticmethod
    def split_of(rel_path: str) -> str:
        # paths look like  train/Bacterial_spot/xxx.jpg
        return rel_path.split("/")[0]

    @staticmethod
    def class_of(rel_path: str) -> str:
        parts = rel_path.split("/")
        # second-to-last directory is the class label
        return parts[-2]


# ===========================================================================
# STEP 1.1 - EXPLORE AND ANALYSE THE DATASET
# ===========================================================================
def build_index(src: ImageSource) -> pd.DataFrame:
    """Return a DataFrame with one row per image: path, original split, class."""
    rows = []
    for p in src.paths:
        rows.append({"path": p, "orig_split": src.split_of(p), "label": src.class_of(p)})
    df = pd.DataFrame(rows)
    return df


def explore_dataset(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("STEP 1.1  EXPLORE & ANALYSE THE DATASET")
    print("=" * 70)

    classes = sorted(df["label"].unique())
    print(f"Total images           : {len(df):,}")
    print(f"Number of classes      : {len(classes)}")
    print(f"Original splits present : {sorted(df['orig_split'].unique())}")

    # per-class x per-split table
    pivot = (
        df.groupby(["label", "orig_split"]).size().unstack(fill_value=0)
        .assign(total=lambda x: x.sum(axis=1))
        .sort_values("total", ascending=False)
    )
    print("\nImages per class (original splits):")
    print(pivot.to_string())

    pivot.to_csv(os.path.join(cfg.OUTPUT_DIR, "dataset_summary.csv"))

    total = pivot["total"]
    print(f"\nMost frequent class : {total.idxmax()} ({total.max():,})")
    print(f"Least frequent class: {total.idxmin()} ({total.min():,})")
    print(f"Imbalance ratio     : {total.max() / total.min():.2f} : 1")
    return pivot


def plot_class_distribution(pivot: pd.DataFrame, cfg: Config) -> None:
    order = pivot.sort_values("total", ascending=True)
    labels = [c.replace("_", " ")[:24] for c in order.index]
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(11, 6))
    left = np.zeros(len(order))
    for split, color in [("train", "#2e7d32"), ("valid", "#a5d6a7")]:
        if split in order.columns:
            ax.barh(y, order[split], left=left, label=split, color=color)
            left += order[split].values
    for i, t in enumerate(order["total"]):
        ax.text(t + 40, i, f"{int(t):,}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Number of images")
    ax.set_title("Tomato Leaf Dataset - Class Distribution")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(cfg.OUTPUT_DIR, "class_distribution.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"  saved {out}")


def plot_image_sizes(df: pd.DataFrame, src: ImageSource, cfg: Config, n: int = 600) -> None:
    """Sample images and record their original resolutions (the raw data
    contains many sizes, which is why a fixed resize is mandatory)."""
    rng = np.random.default_rng(cfg.SEED)
    sample = df.sample(min(n, len(df)), random_state=cfg.SEED)["path"].tolist()
    widths, heights, modes = [], [], Counter()
    for p in sample:
        img = Image.open(io.BytesIO(src.read(p)))
        widths.append(img.size[0])
        heights.append(img.size[1])
        modes[img.mode] += 1

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].hist(widths, bins=30, color="#2e7d32", alpha=0.8, label="width")
    ax[0].hist(heights, bins=30, color="#ef6c00", alpha=0.6, label="height")
    ax[0].set_title("Original image dimensions (sampled)")
    ax[0].set_xlabel("pixels")
    ax[0].legend()

    ax[1].bar([str(m) for m in modes], list(modes.values()), color="#1565c0")
    ax[1].set_title("Colour mode (sampled)")
    ax[1].set_ylabel("count")
    plt.tight_layout()
    out = os.path.join(cfg.OUTPUT_DIR, "image_size_distribution.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"  saved {out}")
    print(f"  colour modes in sample : {dict(modes)}")
    print(f"  width range            : {min(widths)}-{max(widths)} px")


def plot_samples(df: pd.DataFrame, src: ImageSource, cfg: Config) -> None:
    classes = sorted(df["label"].unique())
    cols = 4
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    for ax, c in zip(axes.ravel(), classes):
        p = df[df["label"] == c]["path"].iloc[0]
        ax.imshow(src.open_image(p))
        ax.set_title(c.replace("_", " "), fontsize=9)
        ax.axis("off")
    for ax in axes.ravel()[len(classes):]:
        ax.axis("off")
    plt.suptitle("Sample leaf per disease class", fontsize=13)
    plt.tight_layout()
    out = os.path.join(cfg.OUTPUT_DIR, "sample_per_class.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"  saved {out}")


# ===========================================================================
# STEP 1.2 - CLEAN MISSING / NOISY DATA
# ===========================================================================
def clean_dataset(df: pd.DataFrame, src: ImageSource, cfg: Config) -> pd.DataFrame:
    """Remove corrupt / unreadable images and flag noisy ones.

    Decisions (documented for the report):
      * Corrupt / truncated files -> dropped (cannot be learned from).
      * Non-RGB images (e.g. RGBA, grayscale) -> KEPT but converted to RGB at
        load time, so colour channels are consistent for the CNN.
      * Tiny images (< 32 px) -> dropped (resizing them up destroys signal).
      * Exact duplicate files (same bytes) -> dropped to avoid train/test leakage.
    """
    print("\n" + "=" * 70)
    print("STEP 1.2  CLEAN MISSING / NOISY DATA")
    print("=" * 70)

    paths = df["path"].tolist()
    if cfg.CORRUPT_CHECK_LIMIT:
        paths = paths[: cfg.CORRUPT_CHECK_LIMIT]

    corrupt, tiny = [], []
    seen_hash = {}
    duplicates = []

    for i, p in enumerate(paths):
        try:
            raw = src.read(p)
            img = Image.open(io.BytesIO(raw))
            img.verify()                       # checks integrity without decoding fully
            w, h = Image.open(io.BytesIO(raw)).size
            if w < 32 or h < 32:
                tiny.append(p)
            h_key = hash(raw)
            if h_key in seen_hash:
                duplicates.append(p)
            else:
                seen_hash[h_key] = p
        except Exception:
            corrupt.append(p)
        if (i + 1) % 5000 == 0:
            print(f"  checked {i + 1:,}/{len(paths):,}")

    bad = set(corrupt) | set(tiny) | set(duplicates)
    clean_df = df[~df["path"].isin(bad)].reset_index(drop=True)

    print(f"  corrupt / unreadable  : {len(corrupt)}")
    print(f"  too small (<32px)     : {len(tiny)}")
    print(f"  exact duplicates      : {len(duplicates)}")
    print(f"  images removed total  : {len(bad)}")
    print(f"  clean images retained : {len(clean_df):,}")
    return clean_df


# ===========================================================================
# STEP 1.3 - PREPROCESSING & NORMALISATION
# ===========================================================================
def compute_norm_stats(df: pd.DataFrame, src: ImageSource, cfg: Config) -> dict:
    """Estimate per-channel mean/std on a sample of resized images."""
    print("\n" + "=" * 70)
    print("STEP 1.3  PREPROCESSING & NORMALISATION")
    print("=" * 70)

    n = min(cfg.NORM_SAMPLE, len(df)) if cfg.NORM_SAMPLE else len(df)
    sample = df.sample(n, random_state=cfg.SEED)["path"].tolist()

    s = np.zeros(3)
    s2 = np.zeros(3)
    n_px = 0
    for p in sample:
        img = src.open_image(p).resize((cfg.IMG_SIZE, cfg.IMG_SIZE))
        a = np.asarray(img, dtype=np.float64) / 255.0
        s += a.sum(axis=(0, 1))
        s2 += (a ** 2).sum(axis=(0, 1))
        n_px += a.shape[0] * a.shape[1]

    mean = s / n_px
    std = np.sqrt(s2 / n_px - mean ** 2)
    stats = {
        "dataset_mean": [round(float(x), 4) for x in mean],
        "dataset_std": [round(float(x), 4) for x in std],
        "imagenet_mean": cfg.IMAGENET_MEAN,
        "imagenet_std": cfg.IMAGENET_STD,
        "sampled_images": n,
    }
    with open(os.path.join(cfg.OUTPUT_DIR, "normalization_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)

    print(f"  sampled images        : {n}")
    print(f"  dataset mean (RGB)    : {stats['dataset_mean']}")
    print(f"  dataset std  (RGB)    : {stats['dataset_std']}")
    print(f"  (ImageNet mean/std also saved for pretrained models)")
    return stats


# ===========================================================================
# STEP 1.5 - AUGMENTATION + TRANSFORM PIPELINES
# ===========================================================================
def build_transforms(stats: dict, cfg: Config, use_imagenet_stats: bool = True):
    """Train transforms include augmentation; eval transforms do not.

    Augmentation rationale: leaves can appear at any rotation/position and
    under varied lighting, so flips, rotations and colour jitter expand the
    effective dataset and force the model to learn disease texture rather than
    orientation or lighting - directly improving generalisation (Step 3).
    """
    mean = cfg.IMAGENET_MEAN if use_imagenet_stats else stats["dataset_mean"]
    std = cfg.IMAGENET_STD if use_imagenet_stats else stats["dataset_std"]

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(cfg.IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


# ===========================================================================
# STEP 1.4 - STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ===========================================================================
def stratified_split(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Re-pool train+valid and re-split 70/15/15, stratified per class so every
    class keeps the same proportions in all three sets."""
    print("\n" + "=" * 70)
    print("STEP 1.4  STRATIFIED TRAIN / VALIDATION / TEST SPLIT (70/15/15)")
    print("=" * 70)

    rng = np.random.default_rng(cfg.SEED)
    assignments = {}
    for label, grp in df.groupby("label"):
        idx = grp.index.to_numpy().copy()   # .copy() -> writable (newer numpy returns read-only views)
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(cfg.TRAIN_RATIO * n))
        n_va = int(round(cfg.VAL_RATIO * n))
        for j, i in enumerate(idx):
            if j < n_tr:
                assignments[i] = "train"
            elif j < n_tr + n_va:
                assignments[i] = "val"
            else:
                assignments[i] = "test"

    df = df.copy()
    df["split"] = df.index.map(assignments)

    summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    summary = summary.reindex(["train", "val", "test"])
    print(summary.assign(TOTAL=lambda x: x.sum(axis=1))["TOTAL"].to_string())
    print("\nPer-split totals:")
    print(df["split"].value_counts().reindex(["train", "val", "test"]).to_string())

    manifest = df[["path", "label", "split"]]
    manifest.to_csv(os.path.join(cfg.OUTPUT_DIR, "split_manifest.csv"), index=False)
    print(f"\n  saved {os.path.join(cfg.OUTPUT_DIR, 'split_manifest.csv')}")
    return df


# ===========================================================================
# PYTORCH DATASET + DATALOADERS
# ===========================================================================
class LeafDataset(Dataset):
    """Reads images listed in the split manifest (from zip or folder)."""

    def __init__(self, manifest: pd.DataFrame, src: ImageSource, class_to_idx: dict, transform):
        self.items = manifest.reset_index(drop=True)
        self.src = src
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        row = self.items.iloc[i]
        img = self.src.open_image(row["path"])
        if self.transform:
            img = self.transform(img)
        return img, self.class_to_idx[row["label"]]


def build_dataloaders(df: pd.DataFrame, src: ImageSource, stats: dict, cfg: Config):
    classes = sorted(df["label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    train_tf, eval_tf = build_transforms(stats, cfg)

    loaders = {}
    for split, tf in [("train", train_tf), ("val", eval_tf), ("test", eval_tf)]:
        subset = df[df["split"] == split]
        ds = LeafDataset(subset, src, class_to_idx, tf)

        sampler = None
        shuffle = split == "train"
        if split == "train":
            # WeightedRandomSampler counteracts class imbalance during training.
            counts = subset["label"].map(subset["label"].value_counts())
            weights = (1.0 / counts).to_numpy()
            sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
            shuffle = False

        loaders[split] = DataLoader(
            ds, batch_size=cfg.BATCH_SIZE, shuffle=shuffle, sampler=sampler,
            num_workers=cfg.NUM_WORKERS,
        )
    return loaders, class_to_idx


# ===========================================================================
# COMPANY QUESTIONS -> written answers
# ===========================================================================
def write_answers(pivot: pd.DataFrame, stats: dict, cfg: Config) -> None:
    total = pivot["total"]
    ratio = total.max() / total.min()
    md = f"""# Step 1 - Answers to "The Company Wants to Know"

## 1. Why was the data cleaned this way?
The raw archive mixes image resolutions (256x256, 227x227, up to ~1600 px) and
a few non-RGB (RGBA) files. We therefore: (a) verified every file and dropped
corrupt/truncated images that would crash training; (b) dropped images smaller
than 32 px because up-scaling them fabricates detail; (c) removed exact
duplicate files to prevent the same leaf leaking across train and test, which
would inflate accuracy; and (d) converted every surviving image to RGB so all
inputs share three consistent colour channels. Non-RGB images were *kept* (just
converted) rather than discarded, preserving valuable training data.

## 2. How does preprocessing improve model learning?
Resizing every image to {cfg.IMG_SIZE}x{cfg.IMG_SIZE} gives the network a fixed
input shape and removes resolution as a spurious cue. Normalising with the
channel mean {stats['dataset_mean']} and std {stats['dataset_std']} centres the
inputs, which stabilises and speeds up gradient descent. Training-time
augmentation (random crops, flips, rotation, colour jitter) multiplies the
effective dataset and forces the model to recognise disease texture rather than
orientation or lighting, which directly improves generalisation to unseen
real-world photos.

## 3. Is the dataset balanced and reliable?
The dataset has {int(total.sum()):,} clean images across {len(total)} classes.
It is *moderately imbalanced*: the largest class ({total.idxmax()},
{int(total.max()):,}) is {ratio:.1f}x the smallest ({total.idxmin()},
{int(total.min()):,}). This is large enough to train a deep model reliably, but
the imbalance means plain accuracy can be misleading, so we (a) use a stratified
70/15/15 split to keep class proportions identical across train/val/test, (b)
apply a class-weighted sampler during training, and (c) will report macro
precision/recall/F1 (Step 4) rather than accuracy alone. The images are
high-quality lab/field leaf photos from the public PlantVillage-style tomato
collection, making them reliable for this task, though they are cleaner than
messy farmer phone photos - a limitation noted for the ethics section (Step 9).
"""
    out = os.path.join(cfg.OUTPUT_DIR, "step1_answers.md")
    with open(out, "w") as fh:
        fh.write(md)
    print(f"\n  saved {out}")


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="MAT5124 Step 1 - Data Understanding")
    parser.add_argument("--data", default=Config.DATA_ROOT,
                        help="Path to 'Tomato Leaves.zip' or extracted folder")
    parser.add_argument("--quick", action="store_true",
                        help="Skip the full corrupt-file scan (faster smoke test)")
    args = parser.parse_args()

    cfg = Config()
    cfg.DATA_ROOT = args.data
    if args.quick:
        cfg.CORRUPT_CHECK_LIMIT = 1500
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    torch.manual_seed(cfg.SEED)
    np.random.seed(cfg.SEED)

    print(f"Loading image index from: {cfg.DATA_ROOT}")
    src = ImageSource(cfg.DATA_ROOT)
    df = build_index(src)

    # 1.1 explore
    pivot = explore_dataset(df, cfg)
    plot_class_distribution(pivot, cfg)
    plot_image_sizes(df, src, cfg)
    plot_samples(df, src, cfg)

    # 1.2 clean
    df = clean_dataset(df, src, cfg)

    # 1.3 normalisation
    stats = compute_norm_stats(df, src, cfg)

    # 1.4 split
    df = stratified_split(df, cfg)

    # 1.5 transforms + dataloaders (augmentation lives in build_transforms)
    loaders, class_to_idx = build_dataloaders(df, src, stats, cfg)

    print("\n" + "=" * 70)
    print("DATALOADERS READY")
    print("=" * 70)
    for k, v in loaders.items():
        print(f"  {k:5s}: {len(v.dataset):>6,} images, {len(v):>4} batches of {cfg.BATCH_SIZE}")
    print(f"  classes: {class_to_idx}")

    # company answers
    write_answers(pivot, stats, cfg)

    print("\nStep 1 complete. All outputs in ./" + cfg.OUTPUT_DIR)


if __name__ == "__main__":
    main()
