"""White balance, colour matrix and tone curve."""
import numpy as np


def gains(rgb, method, as_shot=None):
    """White-balance gains normalised to green = 1."""
    if method == "none":
        return np.ones(3)
    if method == "as shot" and as_shot is not None:
        return np.asarray(as_shot, float)
    px = rgb.reshape(-1, 3)
    px = px[(px.max(1) < 0.98) & (px.max(1) > 0.02)]        # clipped and black pixels carry no colour
    if len(px) < 100:
        return np.ones(3)
    if method == "white patch":
        est = np.percentile(px, 99, axis=0)
    elif method == "shades of gray":                        # Minkowski mean, p = 6
        est = (px.astype(np.float64) ** 6).mean(0) ** (1 / 6)
    else:                                                   # gray world
        est = px.mean(0)
    est = np.maximum(est, 1e-6)
    return est[1] / est


def angular_error(g1, g2):
    """Angle in degrees between two illuminant estimates (gains are 1 / illuminant)."""
    a, b = 1 / np.asarray(g1, float), 1 / np.asarray(g2, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def apply_ccm(rgb, M):
    """Camera RGB -> sRGB. Rows are normalised so that gray stays gray."""
    M = M / M.sum(1, keepdims=True)
    return np.clip(rgb @ M.T.astype(np.float32), 0, None)


def auto_exposure(rgb, target=0.18):
    """Gain that moves the average (log) brightness to middle gray, limited so that
    at most 1% of the pixels clip by more than a factor of two."""
    lum = rgb @ np.float32([0.2126, 0.7152, 0.0722])
    g = target / np.exp(np.log(lum + 1e-3).mean())
    return float(np.clip(g, 0.5, max(1.0, 2.0 / max(np.percentile(lum, 99), 1e-3))))


def shoulder(x, knee=0.8):
    """Compress highlights above the knee smoothly instead of clipping them."""
    return np.where(x > knee, knee + (1 - knee) * (1 - np.exp(-(x - knee) / (1 - knee))), x)


def encode(x, gamma=2.2):
    """Display gamma. 2.2 selects the exact sRGB curve."""
    x = np.clip(x, 0, 1)
    if abs(gamma - 2.2) < 1e-6:
        return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return x ** (1 / gamma)
