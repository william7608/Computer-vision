"""Word images composed of single handwritten letters, written apart from right to left."""
from pathlib import Path

import cv2
import numpy as np

from .alphabet import LETTERS, normalise_word

# letters whose tail goes below the line, and how far (share of their height)
DROP = {**dict.fromkeys("جحخعغ", 0.5), **dict.fromkeys("رزو", 0.45), **dict.fromkeys("سشصضنقي", 0.4), "م": 0.5, "ل": 0.3}


def word_list(path):
    words = [normalise_word(w.strip()) for w in Path(path).read_text(encoding="utf-8").splitlines() if w.strip()]
    return sorted(set(w for w in words if 3 <= len(w) <= 7))


def compose(word, X, y, rng, scale=2.0):
    """Place one random sample of each letter on a common baseline, then add paper,
    uneven light, a slight rotation, blur and noise. Returns a gray image."""
    H, parts = 150, []
    for c in word:
        img = X[rng.choice(np.flatnonzero(y == LETTERS.index(c)))]
        ys, xs = np.nonzero(img > 60)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        s = scale * rng.uniform(0.9, 1.1)
        parts.append((c, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)))
    gaps = rng.integers(5, 14, len(parts))
    W = int(sum(p.shape[1] for _, p in parts) + gaps.sum() + 60)
    ink, x = np.zeros((H, W), np.float32), W - 30
    for (c, p), g in zip(parts, gaps):
        h, w = p.shape
        y0 = int(np.clip(95 - h * (1 - DROP.get(c, 0)) + rng.integers(-3, 4), 2, H - h - 2))
        ink[y0:y0 + h, x - w:x] = np.maximum(ink[y0:y0 + h, x - w:x], p)
        x -= w + g
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-2.5, 2.5), 1)
    ink = cv2.GaussianBlur(cv2.warpAffine(ink, M, (W, H)), (0, 0), rng.uniform(0.5, 1.0)) / 255
    gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    paper = rng.uniform(190, 240) + rng.uniform(-28, 28) * gx + rng.uniform(-15, 15) * gy
    img = paper * (1 - ink) + rng.uniform(30, 80) * ink + rng.normal(0, rng.uniform(1, 5), (H, W))
    return np.clip(img, 0, 255).astype(np.uint8)
