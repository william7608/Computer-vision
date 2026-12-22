"""
pano/creative.py
-----------------
Two optional, purely cosmetic post-processing steps for a finished panorama.
They never touch alignment, warping or blending — they just make the result
more fun to look at and easier to share.

1. tiny_planet(panorama)
   Re-projects the stitched panorama into a "little planet" image: a
   stereographic (polar) remap that curls a wide panorama into a circle,
   as if the horizon had been wrapped around a tiny world. Built from
   scratch with NumPy (bilinear sampling, no cv2.remap), in the same spirit
   as the rest of the project.

2. make_share_card(...)
   Composes a square, Instagram/LinkedIn-ready card: a cropped thumbnail of
   the panorama, the project title, and the one-line key result (e.g.
   "Median alignment error 0.07 px at 40% overlap"), with a thin border and
   a hashtag footer. Meant to be the image you drop straight into the
   "short LinkedIn post (2-3 sentences + the demo GIF)" the course guide
   recommends after each milestone.

Usage (mirrors stitch.py's CLI style):

    python -m pano.creative tiny-planet \
        --input results/giza.jpg --out docs/giza_planet.jpg --size 900

    python -m pano.creative share-card \
        --input results/giza.jpg --out docs/share_card.jpg \
        --title "Giza Pyramid Panorama" \
        --stat "Median alignment error: 0.07 px at 40% overlap" \
        --tag "#CSE381 #ComputerVision #MSAUniversity"

Both functions take/return either a NumPy array (H, W, 3) uint8 or a file
path, so they can be called directly from stitcher.py right after blending,
with no extra I/O round-trip:

    from pano.creative import tiny_planet, make_share_card
    planet = tiny_planet(panorama_array)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ArrayOrPath = Union[str, Path, np.ndarray]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _load_array(img: ArrayOrPath) -> np.ndarray:
    """Accept a file path or an array and always return an (H, W, 3) uint8 array."""
    if isinstance(img, np.ndarray):
        arr = img
    else:
        arr = np.array(Image.open(img).convert("RGB"))
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr


def _bilinear_sample(src: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """
    Vectorised bilinear sampling of src (H, W, C) at floating point
    coordinates xs, ys (same shape, broadcastable). Out-of-range samples
    are returned as black. Written from scratch (no cv2.remap) to match
    the rest of the pipeline's "nothing hides inside a library call" style.
    """
    h, w = src.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)

    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y1, 0, h - 1)

    wx = (xs - x0).astype(np.float32)
    wy = (ys - y0).astype(np.float32)

    top = src[y0c, x0c].astype(np.float32) * (1 - wx)[..., None] + \
          src[y0c, x1c].astype(np.float32) * wx[..., None]
    bot = src[y1c, x0c].astype(np.float32) * (1 - wx)[..., None] + \
          src[y1c, x1c].astype(np.float32) * wx[..., None]
    out = top * (1 - wy)[..., None] + bot * wy[..., None]

    out[~valid] = 0
    return out


# --------------------------------------------------------------------------- #
# 1. tiny planet
# --------------------------------------------------------------------------- #

def tiny_planet(
    panorama: ArrayOrPath,
    size: int = 900,
    rotation_deg: float = 0.0,
    invert: bool = False,
) -> np.ndarray:
    """
    Stereographic "little planet" remap of a panorama.

    The panorama is treated as an equirectangular strip wrapped once around
    the horizon (its width = 360 degrees, whatever the true field of view
    actually was — this is a deliberately playful, not metrically correct,
    projection). Each output pixel (ox, oy) at radius r and angle phi from
    the centre of a `size` x `size` circular canvas samples the source at:

        source_x = phi / (2*pi) * W            (angle  -> horizontal position)
        source_y = (1 - r / R) * H              (radius -> vertical position,
                                                   so the horizon sits at the
                                                   outer rim and the panorama's
                                                   bottom collapses to a point
                                                   in the centre)

    Parameters
    ----------
    panorama : array or path
        The finished, blended panorama (output of stitcher.py).
    size : int
        Width and height of the square output canvas, in pixels.
    rotation_deg : float
        Rotate the planet so a chosen part of the panorama faces "up".
    invert : bool
        If True, produce a "tunnel" instead of a "planet" (horizon at the
        centre, ground/sky at the rim) — the other classic variant of the
        same remap.

    Returns
    -------
    np.ndarray, (size, size, 3) uint8
    """
    src = _load_array(panorama)
    h, w = src.shape[:2]

    yy, xx = np.meshgrid(
        np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij"
    )
    cx, cy = size / 2.0, size / 2.0
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    r_max = math.hypot(cx, cy)
    r_norm = np.clip(r / r_max, 0.0, 1.0)
    if invert:
        r_norm = 1.0 - r_norm

    phi = np.arctan2(dy, dx) + math.radians(rotation_deg)
    phi = np.mod(phi, 2 * math.pi)

    src_x = (phi / (2 * math.pi)) * w
    src_y = (1.0 - r_norm) * (h - 1)

    out = _bilinear_sample(src, src_x, src_y)

    # Fade the very centre (the point every column of the panorama collapses
    # into) to a soft average colour instead of a sampling artifact.
    centre_mask = r < max(2.0, 0.015 * r_max)
    if centre_mask.any():
        avg = src[-1 if not invert else 0].mean(axis=0)
        out[centre_mask] = avg

    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 2. share card
# --------------------------------------------------------------------------- #

def _fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, start_size: int) -> ImageFont.ImageFont:
    """Shrink a default PIL font until `text` fits inside `max_width`."""
    size = start_size
    while size > 10:
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            # Pillow < 10.1 load_default() has no `size` kwarg.
            font = ImageFont.load_default()
            return font
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= max_width:
            return font
        size -= 2
    return ImageFont.load_default()


def make_share_card(
    panorama: ArrayOrPath,
    title: str,
    stat: str,
    out_path: Optional[ArrayOrPath] = None,
    tag: str = "#CSE381 #ComputerVision #MSAUniversity",
    size: int = 1080,
    accent: tuple = (255, 183, 3),
) -> Image.Image:
    """
    Build a square, ready-to-post share card for a finished panorama.

    Layout (top to bottom), sized for `size` x `size`:
      - a centre-cropped thumbnail of the panorama (top ~68%)
      - a thin accent rule
      - the project title (bold-ish, auto-shrunk to fit)
      - the one-line key result/metric
      - a muted hashtag footer

    Parameters
    ----------
    panorama : array or path
        The finished panorama image to crop a thumbnail from.
    title : str
        e.g. "Giza Pyramid Panorama".
    stat : str
        The single headline metric, e.g.
        "Median alignment error 0.07 px at 40% overlap".
    out_path : optional path
        If given, the card is also saved there (format from the extension).
    tag : str
        Footer hashtag line.
    size : int
        Output card is `size` x `size` pixels (1080 suits Instagram/LinkedIn).
    accent : (r, g, b)
        Colour of the rule under the thumbnail and the border.

    Returns
    -------
    PIL.Image.Image
    """
    src = Image.fromarray(_load_array(panorama))

    thumb_h = int(size * 0.68)
    thumb = ImageOps.fit(src, (size, thumb_h), method=Image.LANCZOS)

    card = Image.new("RGB", (size, size), (18, 18, 20))
    card.paste(thumb, (0, 0))

    draw = ImageDraw.Draw(card)
    border = max(4, size // 180)
    draw.rectangle([0, 0, size - 1, size - 1], outline=accent, width=border)
    draw.rectangle([0, thumb_h, size, thumb_h + border], fill=accent)

    pad = int(size * 0.06)
    title_font = _fit_font(draw, title, size - 2 * pad, start_size=int(size * 0.055))
    stat_font = _fit_font(draw, stat, size - 2 * pad, start_size=int(size * 0.032))
    tag_font = _fit_font(draw, tag, size - 2 * pad, start_size=int(size * 0.024))

    y = thumb_h + int(size * 0.045)
    draw.text((pad, y), title, font=title_font, fill=(245, 245, 245))
    y += draw.textbbox((0, 0), title, font=title_font)[3] + int(size * 0.02)
    draw.text((pad, y), stat, font=stat_font, fill=accent)
    y = size - pad - draw.textbbox((0, 0), tag, font=tag_font)[3]
    draw.text((pad, y), tag, font=tag_font, fill=(150, 150, 155))

    if out_path is not None:
        card.save(out_path)
    return card


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _main() -> None:
    parser = argparse.ArgumentParser(description="Creative post-processing for a finished panorama.")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("tiny-planet", help="Render a little-planet / tunnel warp of the panorama.")
    p1.add_argument("--input", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--size", type=int, default=900)
    p1.add_argument("--rotation", type=float, default=0.0)
    p1.add_argument("--invert", action="store_true", help="Render a tunnel instead of a planet.")

    p2 = sub.add_parser("share-card", help="Build a square social share card.")
    p2.add_argument("--input", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--title", required=True)
    p2.add_argument("--stat", required=True)
    p2.add_argument("--tag", default="#CSE381 #ComputerVision #MSAUniversity")
    p2.add_argument("--size", type=int, default=1080)

    args = parser.parse_args()

    if args.command == "tiny-planet":
        result = tiny_planet(args.input, size=args.size, rotation_deg=args.rotation, invert=args.invert)
        Image.fromarray(result).save(args.out)
        print(f"Saved tiny planet render -> {args.out}")
    elif args.command == "share-card":
        make_share_card(args.input, args.title, args.stat, out_path=args.out, tag=args.tag, size=args.size)
        print(f"Saved share card -> {args.out}")


if __name__ == "__main__":
    _main()
