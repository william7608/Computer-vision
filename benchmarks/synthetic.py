"""Controllable synthetic real/fake data for benchmarking.

No real deepfake data can be bundled (licences), so the experiments use the
generator in ``tests/synth.py`` and add two dials that real data does not offer:

* ``strength`` - blends the manipulated frame back towards its real twin
  (1.0 = full up-sampling trace, 0.25 = barely there), so detectors can be
  compared on easy *and* hard problems;
* ``frac_fake`` - the share of a fake video's frames that are manipulated
  (a contiguous stretch, like a face swap that only covers part of a clip).

Real and fake clips are generated in *pairs* that share their content frame by
frame, mirroring DFDC's original/fake pairs; each pair is one split group.

These are sanity/ablation experiments on a toy cue, NOT deepfake-detection
accuracy. Real numbers need DFDC / FaceForensics++ (see README).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synth import _frame  # noqa: E402

from deepfake_detector.data import split_by_group  # noqa: E402


def manipulated_mask(n_frames: int, frac_fake: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask with one contiguous manipulated stretch covering ``frac_fake`` of the frames."""
    n_bad = n_frames if frac_fake >= 1 else max(1, int(round(frac_fake * n_frames)))
    start = int(rng.integers(0, n_frames - n_bad + 1))
    mask = np.zeros(n_frames, bool)
    mask[start:start + n_bad] = True
    return mask


def make_pair(pair_seed: int, n_frames: int, size: int, strength: float = 1.0, frac_fake: float = 1.0):
    """(real_frames, fake_frames, manipulated_mask); both clips share their content."""
    mask = manipulated_mask(n_frames, frac_fake, np.random.default_rng((pair_seed, 999)))
    real, fake = [], []
    for t in range(n_frames):
        r = _frame(np.random.default_rng((pair_seed, t)), False, size=size)
        f = _frame(np.random.default_rng((pair_seed, t)), True, size=size)
        real.append(r)
        fake.append(cv2.addWeighted(f, strength, r, 1 - strength, 0) if mask[t] else r.copy())
    return real, fake, mask


def build_dataset(out_dir: str | Path, n_pairs: int = 40, n_frames: int = 8, size: int = 96,
                  strength: float = 1.0, frac_fake: float = 1.0, seed: int = 0,
                  val: float = 0.2, test: float = 0.25) -> tuple[Path, pd.DataFrame]:
    """Write JPEG-95 face crops + a manifest the real pipeline can read; return (manifest path, df)."""
    out = Path(out_dir)
    rows = []
    for g in range(n_pairs):
        real, fake, _ = make_pair(seed * 100_000 + g, n_frames, size, strength, frac_fake)
        for label, frames in ((0, real), (1, fake)):
            name = "fake" if label else "real"
            vid = f"{name}/p{g:03d}"
            d = out / "faces" / name / f"p{g:03d}"
            d.mkdir(parents=True, exist_ok=True)
            for t, img in enumerate(frames):  # same JPEG-95 crops that main.py prepare writes
                cv2.imwrite(str(d / f"{t:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({"path": f"faces/{name}/p{g:03d}/{t:05d}.jpg", "label": label,
                             "video_id": vid, "group": f"p{g:03d}", "source": "synthetic"})
    df = split_by_group(pd.DataFrame(rows), val, test, seed)
    manifest = out / "manifest.csv"
    df.to_csv(manifest, index=False)
    return manifest, df


# --------------------------------------------------------------------------- #
# Ground-truth-localised cue for the explainability experiment
# --------------------------------------------------------------------------- #
def make_patch_dataset(out_dir: str | Path, n_videos: int = 30, n_frames: int = 6, size: int = 96,
                       patch: int = 20, seed: int = 0) -> tuple[Path, pd.DataFrame]:
    """Fakes carry a red square at a KNOWN random place on the face; ``boxes.csv`` stores it."""
    out = Path(out_dir)
    rng = np.random.default_rng(seed)
    rows, boxes = [], []
    for v in range(n_videos):
        for label in (0, 1):
            name = "fake" if label else "real"
            d = out / "faces" / name / f"v{v:03d}"
            d.mkdir(parents=True, exist_ok=True)
            for t in range(n_frames):
                img = _frame(np.random.default_rng((seed, v, t)), False, size=size)
                rel = f"faces/{name}/v{v:03d}/{t:05d}.jpg"
                if label:
                    x = int(rng.integers(size // 2 - 26, size // 2 + 8))
                    y = int(rng.integers(size // 2 - 26, size // 2 + 8))
                    cv2.rectangle(img, (x, y), (x + patch - 1, y + patch - 1), (0, 0, 255), -1)
                    boxes.append({"path": rel, "x": x, "y": y, "w": patch, "h": patch})
                cv2.imwrite(str(d / f"{t:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({"path": rel, "label": label, "video_id": f"{name}/v{v:03d}",
                             "group": f"v{v:03d}", "source": "synthetic-patch"})
    df = split_by_group(pd.DataFrame(rows), 0.2, 0.25, seed)
    manifest = out / "manifest.csv"
    df.to_csv(manifest, index=False)
    pd.DataFrame(boxes).to_csv(out / "boxes.csv", index=False)
    return manifest, df


# --------------------------------------------------------------------------- #
# Degradations used by the robustness experiment
# --------------------------------------------------------------------------- #
def degrade(img: np.ndarray, kind: str, level: float, seed: int = 0) -> np.ndarray:
    if kind == "clean":
        return img
    if kind == "jpeg":
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), level)
    if kind == "rescale":  # down then back up: what a low-resolution upload does
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(8, int(w * level)), max(8, int(h * level))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "noise":
        rng = np.random.default_rng(seed)
        return np.clip(img.astype(np.float32) + rng.normal(0, level, img.shape), 0, 255).astype(np.uint8)
    raise ValueError(kind)


DEGRADATIONS = [("clean", 0)] + [("jpeg", q) for q in (95, 75, 50, 30, 15)] \
    + [("blur", s) for s in (0.5, 1.0, 1.5, 2.5)] \
    + [("rescale", f) for f in (0.75, 0.5, 0.35)] \
    + [("noise", s) for s in (2, 5, 10)]
