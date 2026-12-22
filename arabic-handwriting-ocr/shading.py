"""
Lens-shading (vignetting) correction.

Real lenses let less light through at the corners than the centre. This stage
builds a per-pixel gain map and multiplies it in, before gamma (linear light),
so the brightening is physically correct rather than a cosmetic tweak on
already gamma-encoded pixels.

Two ways to get the gain map:
  - fit_from_flat_field(): the right way, from a shot of a flat, evenly lit
    surface — any real darkening in that shot is the lens, not the scene.
  - default_gain_map(): a smooth radial fallback when no flat-field shot is
    available, tuned to roughly match typical phone-lens falloff.
"""

import numpy as np


def _radial_distance(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return r / r.max()  # 0 at centre, 1 at the farthest corner


def fit_from_flat_field(flat_field_linear, degree=4):
    """
    flat_field_linear: HxW or HxWx3 linear-light image of a flat, evenly lit
    surface (e.g. a wall, out of focus). Returns a gain map that flattens it.
    """
    gray = flat_field_linear.mean(axis=2) if flat_field_linear.ndim == 3 else flat_field_linear
    h, w = gray.shape
    r = _radial_distance(h, w).ravel()
    falloff = gray.ravel() / (gray.max() + 1e-8)

    coeffs = np.polyfit(r, falloff, degree)
    fitted = np.polyval(coeffs, _radial_distance(h, w))
    fitted = np.clip(fitted, 0.05, 1.0)  # avoid huge gains at the extreme corner
    return 1.0 / fitted


def default_gain_map(h, w, strength=0.35):
    """Smooth radial fallback: ~1.0 at centre, up to 1/(1-strength) at corners."""
    r = _radial_distance(h, w)
    falloff = 1.0 - strength * (r ** 2)
    falloff = np.clip(falloff, 0.1, 1.0)
    return 1.0 / falloff


def apply(image_linear, gain_map):
    """Multiply the gain map into a linear-light image (HxW or HxWx3)."""
    if image_linear.ndim == 3:
        gain_map = gain_map[:, :, None]
    return np.clip(image_linear * gain_map, 0.0, None)
