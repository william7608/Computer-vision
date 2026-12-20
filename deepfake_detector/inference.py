"""Batch inference over a manifest, and single-video/image prediction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .dataset import FaceCrops, build_transforms
from .faces import FaceDetector, faces_from_image, faces_from_video
from .temporal import longest_run, video_score
from .utils import is_video


@torch.no_grad()
def predict_manifest(model, df: pd.DataFrame, root: str | Path, size: int = 224,
                     batch_size: int = 64, workers: int = 2, device=None) -> np.ndarray:
    """Fake-probability for every row of ``df`` (same order)."""
    device = device or next(model.parameters()).device
    ds = FaceCrops(df, root, build_transforms(size, train=False))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                    pin_memory=device.type == "cuda")
    model.eval()
    probs = np.empty(len(ds), dtype=np.float32)
    for x, _, idx in dl:
        logits = model(x.to(device, non_blocking=True)).squeeze(1)
        probs[idx.numpy()] = torch.sigmoid(logits.float()).cpu().numpy()
    return probs


@torch.no_grad()
def predict_crops(model, crops_bgr: list[np.ndarray], size: int = 224, device=None) -> np.ndarray:
    if not crops_bgr:
        return np.empty(0, dtype=np.float32)
    device = device or next(model.parameters()).device
    tf = build_transforms(size, train=False)
    x = torch.stack([tf(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops_bgr])
    model.eval()
    return torch.sigmoid(model(x.to(device)).squeeze(1).float()).cpu().numpy()


def predict_file(model, path: str | Path, detector: FaceDetector, n_frames: int = 32,
                 size: int = 224, threshold: float = 0.5) -> dict:
    """Video or image -> per-frame probabilities and a video-level verdict."""
    if is_video(path):
        faces = faces_from_video(path, detector, n_frames=n_frames, size=size)
    else:
        faces = faces_from_image(path, detector, size=size)
    return verdict_from_faces(model, faces, size, threshold)


def verdict_from_faces(model, faces: list[tuple[int, np.ndarray]], size: int = 224,
                       threshold: float = 0.5) -> dict:
    if not faces:
        return {"verdict": "no face found", "n_frames": 0}
    idx, crops = zip(*faces)
    p = predict_crops(model, list(crops), size)
    vote = float((p >= threshold).mean())
    return {
        "verdict": "FAKE" if vote >= 0.5 else "REAL",
        "fake_vote_fraction": round(vote, 4),
        "mean_fake_prob": round(float(p.mean()), 4),
        "peak_window_prob": round(video_score(p, "window_peak"), 4),   # strongest 3-frame stretch
        "longest_suspicious_run": longest_run(p >= threshold),          # consecutive frames called fake
        "n_frames": len(p),
        "frames": [{"frame": int(i), "fake_prob": round(float(q), 4)} for i, q in zip(idx, p)],
        "_crops": list(crops),  # stripped before printing; used by the demo app
    }
