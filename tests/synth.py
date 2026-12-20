"""Tiny synthetic real/fake dataset for tests (no real faces needed).

"Real" frames: smooth random background + a skin-coloured ellipse.
"Fake" frames: the same, but the face region is re-rendered at half resolution
and nearest-neighbour up-sampled - the kind of up-sampling trace a face-swap
leaves - plus a faint checkerboard. Both the FFT baseline and the CNN should
be able to learn this, which is all the tests need.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _frame(rng: np.random.Generator, fake: bool, size: int = 160, cue: str = "upsample") -> np.ndarray:
    bg = cv2.resize(rng.integers(0, 255, (6, 6, 3), dtype=np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(bg, (0, 0), 3)
    c = (size // 2 + int(rng.integers(-8, 9)), size // 2 + int(rng.integers(-8, 9)))
    axes = (int(size * 0.22), int(size * 0.3))
    skin = tuple(int(v) for v in rng.integers([60, 100, 150], [120, 170, 230]))
    cv2.ellipse(img, c, axes, 0, 0, 360, skin, -1)
    cv2.circle(img, (c[0] - 12, c[1] - 10), 5, (40, 40, 40), -1)
    cv2.circle(img, (c[0] + 12, c[1] - 10), 5, (40, 40, 40), -1)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    if fake and cue == "square":  # obvious cue: a red patch somewhere on the face
        x, y = c[0] + int(rng.integers(-25, 8)), c[1] + int(rng.integers(-25, 15))
        cv2.rectangle(img, (x, y), (x + 18, y + 18), (0, 0, 255), -1)
    elif fake:
        x0, y0 = c[0] - axes[0], c[1] - axes[1]
        x1, y1 = c[0] + axes[0], c[1] + axes[1]
        roi = img[y0:y1, x0:x1]
        small = cv2.resize(roi, (roi.shape[1] // 2, roi.shape[0] // 2), interpolation=cv2.INTER_AREA)
        up = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        checker = ((np.indices(up.shape[:2]).sum(0) % 2) * 10 - 5)[..., None]
        img[y0:y1, x0:x1] = np.clip(up.astype(np.int16) + checker, 0, 255).astype(np.uint8)
    return img


def make_dataset(root: str | Path, n_videos: int = 8, n_frames: int = 6, n_images: int = 4, seed: int = 0,
                 cue: str = "upsample") -> Path:
    """root/real|fake/ with ``n_videos`` .avi videos and ``n_images`` loose images each.

    ``cue="upsample"`` is the subtle up-sampling trace; ``cue="square"`` is an
    obvious red patch, used to check that the CNN training loop learns at all.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    for label in ("real", "fake"):
        d = root / label
        d.mkdir(parents=True, exist_ok=True)
        for v in range(n_videos):
            w = cv2.VideoWriter(str(d / f"vid{v:02d}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 160))
            if not w.isOpened():
                raise RuntimeError("OpenCV cannot write MJPG .avi here")
            for _ in range(n_frames):
                w.write(_frame(rng, label == "fake", cue=cue))
            w.release()
        for i in range(n_images):
            cv2.imwrite(str(d / f"img{i:02d}.png"), _frame(rng, label == "fake", cue=cue))
    return root
