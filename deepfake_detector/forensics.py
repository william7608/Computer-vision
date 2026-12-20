"""Classical forensic cues that go beyond the Fourier spectrum.

Each function maps one BGR (or grey) face crop to a short, scale-free feature
vector, using nothing but NumPy and OpenCV. They target different traces a
face-swap pipeline can leave behind:

* ``noise_residual_stats`` - sensor noise is replaced by the generator's own
  (smoother, more correlated) noise.
* ``ela_stats``            - Error Level Analysis: a pasted face has a different
  compression history from the frame around it.
* ``blockiness``           - the 8x8 JPEG grid is broken where pixels were warped.
* ``lbp_hist``             - micro-texture (Local Binary Patterns) of skin.

They are combined with the spectrum features in :mod:`deepfake_detector.baseline`
(``feature_set="forensic"`` / ``"all"``) so each cue can be ablated.
"""

from __future__ import annotations

import cv2
import numpy as np

_EPS = 1e-6


def to_gray(bgr: np.ndarray) -> np.ndarray:
    return bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def noise_residual_stats(gray: np.ndarray) -> np.ndarray:
    """[log std, skew, log kurtosis, lag-1 autocorr (x), lag-1 autocorr (y)].

    The residual is the image minus its 3x3 median: what is left once the scene
    content is removed. Real sensor noise is almost white (autocorrelation near
    0); up-sampled or smoothed regions give a positively correlated residual.
    """
    g = to_gray(gray)
    resid = g.astype(np.float32) - cv2.medianBlur(g, 3).astype(np.float32)
    sd = float(resid.std()) + _EPS
    z = (resid - resid.mean()) / sd
    return np.array([
        np.log(sd),
        float((z ** 3).mean()),
        np.log(float((z ** 4).mean()) + _EPS),
        float((z[:, :-1] * z[:, 1:]).mean()),
        float((z[:-1] * z[1:]).mean()),
    ], dtype=np.float32)


def ela_stats(bgr: np.ndarray, quality: int = 90) -> np.ndarray:
    """Error Level Analysis: re-save at ``quality`` and look at what changed.

    Returns [mean, std, p95, p99, log(centre / border)] of the absolute
    difference. The last entry asks whether the middle of the crop (the face)
    reacts to re-compression differently from its surroundings.
    """
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    again = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    diff = np.abs(bgr.astype(np.float32) - again.astype(np.float32)).mean(axis=2)
    h, w = diff.shape
    inner = np.zeros_like(diff, dtype=bool)
    inner[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    centre, border = diff[inner].mean(), diff[~inner].mean()
    return np.array([
        diff.mean(), diff.std(), np.percentile(diff, 95), np.percentile(diff, 99),
        np.log((centre + _EPS) / (border + _EPS)),
    ], dtype=np.float32)


def blockiness(gray: np.ndarray) -> np.ndarray:
    """log-ratio of gradient energy ON the 8-pixel grid vs OFF it (x and y).

    ~0 for an image with no block structure; clearly positive for a JPEG that
    was never resampled. Warping a face onto a frame smears the grid.
    """
    g = to_gray(gray).astype(np.float32)
    out = []
    for axis in (1, 0):
        d = np.abs(np.diff(g, axis=axis))
        pos = np.arange(d.shape[axis]) % 8 == 7
        d_on = d[:, pos] if axis == 1 else d[pos, :]
        d_off = d[:, ~pos] if axis == 1 else d[~pos, :]
        out.append(np.log((d_on.mean() + _EPS) / (d_off.mean() + _EPS)))
    return np.array(out, dtype=np.float32)


def lbp_hist(gray: np.ndarray) -> np.ndarray:
    """Rotation-invariant uniform LBP histogram (10 bins, sums to 1).

    Bins 0-8 count the "uniform" 8-neighbour patterns by their number of ones;
    bin 9 collects every other (noisy) pattern.
    """
    g = to_gray(gray).astype(np.int16)
    c = g[1:-1, 1:-1]
    neighbours = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:],
                  g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    bits = np.stack([n >= c for n in neighbours]).astype(np.uint8)          # 8,H,W
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(axis=0)
    code = np.where(transitions <= 2, bits.sum(axis=0), 9)
    return (np.bincount(code.ravel(), minlength=10) / code.size).astype(np.float32)
