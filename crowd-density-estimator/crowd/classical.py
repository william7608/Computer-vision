"""Baseline: edges and texture as a stand-in for people."""
import cv2
import numpy as np

BLOCK = 64


def block_features(bgr):
    """One row of 9 features per 64 x 64 block, and the grid size."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    f = g.astype(np.float32) / 255
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1)
    mean = cv2.blur(f, (9, 9))
    maps = [cv2.Canny(g, 50, 150) / 255, cv2.Canny(g, 100, 250) / 255, np.hypot(gx, gy), np.abs(cv2.Laplacian(f, cv2.CV_32F)),
            np.sqrt(np.maximum(cv2.blur(f * f, (9, 9)) - mean ** 2, 0)), np.abs(gx) - np.abs(gy), (f < 0.25).astype(np.float32)]
    h, w = -(-g.shape[0] // BLOCK), -(-g.shape[1] // BLOCK)
    pad = lambda m: cv2.copyMakeBorder(np.float32(m), 0, h * BLOCK - g.shape[0], 0, w * BLOCK - g.shape[1], cv2.BORDER_CONSTANT)
    F = np.stack([pad(m).reshape(h, BLOCK, w, BLOCK).mean((1, 3)) for m in maps], -1)
    row = np.repeat(((np.arange(h) + 0.5) / h)[:, None], w, 1)
    return np.concatenate([F, row[..., None], (row * F[..., 0])[..., None]], -1).reshape(h * w, -1), (h, w)


def block_counts(pts, grid):
    h, w = grid
    if not len(pts):
        return np.zeros(h * w)
    x, y = np.clip(pts[:, 0] // BLOCK, 0, w - 1).astype(int), np.clip(pts[:, 1] // BLOCK, 0, h - 1).astype(int)
    return np.bincount(y * w + x, minlength=h * w).astype(float)
