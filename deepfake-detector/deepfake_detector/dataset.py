"""PyTorch dataset and transforms over the face-crop manifest."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(size: int = 224, train: bool = False):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((size, size)), *norm])
    # Geometric augmentation is shift-only (pad + crop, no rescaling): resampling
    # with interpolation smooths away the high-frequency blending/up-sampling
    # traces that separate fakes from reals, and test images are never rescaled.
    return T.Compose([
        T.Resize((size, size)),
        T.RandomCrop(size, padding=size // 16, padding_mode="reflect"),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.02)], p=0.5),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),  # mimics re-compression softening
        T.RandomGrayscale(p=0.05),
        *norm,
    ])


class FaceCrops(Dataset):
    """Rows of a manifest -> (image tensor, label float, row index)."""

    def __init__(self, df: pd.DataFrame, root: str | Path, transform=None):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform or build_transforms()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.root / row["path"]).convert("RGB")
        return self.transform(img), torch.tensor(float(row["label"])), i


def balanced_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    """Sample so that each class - and each video within a class - is seen
    about equally often. Without the per-video term, a long video (or a fake
    with many crops) would dominate its class."""
    per_video = df.groupby("video_id")["path"].transform("count")
    per_class_videos = df.groupby("label")["video_id"].transform("nunique")
    w = 1.0 / (per_video * per_class_videos)
    return WeightedRandomSampler(torch.tensor(w.to_numpy(), dtype=torch.double), num_samples=len(df), replacement=True)
