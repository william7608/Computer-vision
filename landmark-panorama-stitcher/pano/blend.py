"""Exposure compensation and multi-band (Laplacian pyramid) blending."""
import cv2
import numpy as np


def gains(images, masks):
    """One gain per image so that overlapping areas have equal mean brightness
    (Brown & Lowe 2007, eq. 29). The prior keeps all gains near 1."""
    n = len(images)
    grays = [cv2.cvtColor(i.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64) for i in images]
    A, b = np.zeros((n, n)), np.zeros(n)
    sn, sg = 10.0, 0.1
    for i in range(n):
        for j in range(n):
            both = (masks[i] > 0) & (masks[j] > 0)
            N = both.sum()
            if i == j or N < 100:
                continue
            Iij, Iji = grays[i][both].mean(), grays[j][both].mean()
            A[i, i] += N * (Iij ** 2 / sn ** 2 + 1 / sg ** 2)
            A[i, j] -= N * Iij * Iji / sn ** 2
            b[i] += N / sg ** 2
        if A[i, i] == 0:
            A[i, i] = b[i] = 1
    return np.linalg.solve(A, b)


def feather_weights(masks):
    """Distance of each pixel to its own image border."""
    return [cv2.distanceTransform((cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT) > 0).astype(np.uint8),
                                  cv2.DIST_L2, 5)[1:-1, 1:-1] for m in masks]


def feather(images, masks):
    w = feather_weights(masks)
    total = np.maximum(sum(w), 1e-6)[..., None]
    return np.clip(sum(i.astype(np.float32) * k[..., None] for i, k in zip(images, w)) / total, 0, 255).astype(np.uint8)


def multiband(images, masks, levels=5):
    """Blend low frequencies over wide areas and fine detail over narrow ones, so
    brightness changes fade slowly while edges are never averaged (no ghosting)."""
    h, w = masks[0].shape
    levels = min(levels, int(np.log2(min(h, w))) - 3)
    pad = 2 ** levels
    H, W = (h + pad - 1) // pad * pad, (w + pad - 1) // pad * pad
    weights = np.stack(feather_weights(masks))
    owner = weights.argmax(0)                    # each pixel belongs to the image it is most central in
    covered = weights.max(0) > 0
    num = [0] * (levels + 1)
    den = [0] * (levels + 1)
    for k, (img, mask) in enumerate(zip(images, masks)):
        m = ((owner == k) & covered).astype(np.float32)
        # Extend the image past its border so the pyramid never mixes in black.
        img = _extend(img, mask)
        img = cv2.copyMakeBorder(img, 0, H - h, 0, W - w, cv2.BORDER_REPLICATE).astype(np.float32)
        m = cv2.copyMakeBorder(m, 0, H - h, 0, W - w, cv2.BORDER_CONSTANT)
        g, gm = img, m
        for lv in range(levels + 1):
            if lv < levels:
                down = cv2.pyrDown(g)
                lap = g - cv2.pyrUp(down, dstsize=(g.shape[1], g.shape[0]))
                down_m = cv2.pyrDown(gm)
            else:
                lap = g
            num[lv] = num[lv] + lap * gm[..., None]
            den[lv] = den[lv] + gm
            if lv < levels:
                g, gm = down, down_m
    out = None
    for lv in range(levels, -1, -1):
        band = num[lv] / np.maximum(den[lv], 1e-6)[..., None]
        out = band if out is None else cv2.pyrUp(out, dstsize=(band.shape[1], band.shape[0])) + band
    out = np.clip(out[:h, :w], 0, 255).astype(np.uint8)
    out[~covered] = 0
    return out


def _extend(img, mask):
    """Fill pixels outside the mask with the value of the nearest valid pixel."""
    if (mask > 0).all():
        return img
    _, lab = cv2.distanceTransformWithLabels((mask == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(mask)
    lut = np.zeros((lab.max() + 1, 3), img.dtype)
    lut[lab[ys, xs]] = img[ys, xs]
    return np.where(mask[..., None] > 0, img, lut[lab])
