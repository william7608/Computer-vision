"""RAW containers: phone DNG files, the bundled 16-bit samples, or a Bayer
mosaic simulated from an ordinary photo."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Raw:
    mosaic: np.ndarray                  # H x W sensor values, one colour per pixel
    pattern: str                        # colours of the top-left 2x2 block, e.g. "RGGB"
    black: np.ndarray                   # black level per position of the 2x2 block
    white: float
    as_shot: np.ndarray | None = None   # white-balance gains chosen by the camera (R, G, B)
    ccm: np.ndarray = field(default_factory=lambda: np.eye(3))      # camera RGB -> linear sRGB
    phone_jpeg: np.ndarray | None = None        # what the phone itself made of the shot (BGR)
    name: str = ""


def load(path):
    """Read a .dng (needs rawpy), a bundled sample (.json next to a .png) or any photo."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        return _load_sample(p)
    if p.suffix.lower() in {".dng", ".cr2", ".nef", ".arw", ".raw"}:
        return _load_dng(p)
    img = cv2.imread(str(p))
    if img is None:
        raise ValueError(f"cannot read {p.name}")
    s = 1200 / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return simulate_bayer(img, name=p.stem)


def _load_dng(p):
    import rawpy
    with rawpy.imread(str(p)) as r:
        if r.raw_pattern is None or r.raw_pattern.shape != (2, 2) or r.raw_image_visible.ndim != 2:
            raise ValueError("only 2x2 Bayer RAW files are supported")
        letters = r.color_desc.decode()
        pattern = "".join(letters[i] for i in r.raw_pattern.ravel())
        black = np.array([r.black_level_per_channel[i] for i in r.raw_pattern.ravel()], float)
        wb = np.array(r.camera_whitebalance[:3], float)
        ccm = np.array(r.color_matrix)[:, :3]
        jpeg = None
        try:
            t = r.extract_thumb()
            if t.format == rawpy.ThumbFormat.JPEG:
                jpeg = cv2.imdecode(np.frombuffer(t.data, np.uint8), cv2.IMREAD_COLOR)
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            pass
        return Raw(r.raw_image_visible.astype(np.float32), pattern, black, float(r.white_level),
                   wb / wb[1] if wb[1] > 0 else None, ccm if abs(ccm).sum() > 0 else np.eye(3), jpeg, p.stem)


def bin_bayer(raw, k):
    """Shrink k times by averaging same-colour pixels, which keeps the Bayer pattern valid."""
    h, w = [v // (2 * k) * (2 * k) for v in raw.mosaic.shape]
    m = raw.mosaic[:h, :w]
    out = np.empty((h // k, w // k), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            plane = m[dy::2, dx::2]
            out[dy::2, dx::2] = plane.reshape(h // 2 // k, k, w // 2 // k, k).mean((1, 3))
    return out


def save_sample(raw, stem):
    stem = Path(stem)
    cv2.imwrite(str(stem.with_suffix(".png")), np.round(raw.mosaic).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if raw.phone_jpeg is not None:
        cv2.imwrite(str(stem.with_suffix(".phone.jpg")), raw.phone_jpeg, [cv2.IMWRITE_JPEG_QUALITY, 92])
    meta = {"pattern": raw.pattern, "black": raw.black.tolist(), "white": raw.white,
            "as_shot": None if raw.as_shot is None else raw.as_shot.tolist(), "ccm": raw.ccm.tolist(), "name": raw.name}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def _load_sample(p):
    d = json.loads(p.read_text(encoding="utf-8"))
    mosaic = cv2.imread(str(p.with_suffix(".png")), cv2.IMREAD_UNCHANGED).astype(np.float32)
    return Raw(mosaic, d["pattern"], np.array(d["black"]), d["white"],
               None if d["as_shot"] is None else np.array(d["as_shot"]), np.array(d["ccm"]),
               cv2.imread(str(p.with_suffix(".phone.jpg"))), d["name"])


def simulate_bayer(bgr, pattern="RGGB", illuminant=(0.52, 1.0, 0.66), black=64, white=1023, noise=2.0, seed=0, name="photo"):
    """Undo gamma, tint the light, sample one colour per pixel, add black level and noise."""
    h, w = [v // 2 * 2 for v in bgr.shape[:2]]
    lin = srgb_to_linear(bgr[:h, :w, ::-1].astype(np.float32) / 255) * np.float32(illuminant)
    m = mosaic(lin, pattern) * (white - black) + black
    m = np.clip(m + np.random.default_rng(seed).normal(0, noise, m.shape), 0, white) if noise else m
    return Raw(m.astype(np.float32), pattern, np.full(4, float(black)), float(white),
               1 / np.array(illuminant), phone_jpeg=bgr[:h, :w], name=name)


def mosaic(rgb, pattern):
    out = np.empty(rgb.shape[:2], rgb.dtype)
    for i, c in enumerate(pattern):
        out[i // 2::2, i % 2::2] = rgb[i // 2::2, i % 2::2, "RGB".index(c)]
    return out


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
