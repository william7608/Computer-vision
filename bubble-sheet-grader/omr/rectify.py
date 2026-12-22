"""Find the four corner markers in a photo and warp the sheet flat."""
from itertools import combinations

import cv2
import numpy as np

from . import layout as L


MAX_QUADS = 6


class MarkerNotFound(RuntimeError):
    pass


def normalize_illumination(gray: np.ndarray, kernel: int) -> np.ndarray:
    """Divide by a background estimate so paper ~1.0 and ink ~0 regardless
    of shadows or lighting gradients. Morphological closing removes dark
    structures smaller than `kernel`, leaving only the paper/background."""
    kernel = max(3, kernel | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k)
    bg = cv2.GaussianBlur(bg, (0, 0), kernel / 4)
    norm = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
    return np.clip(norm, 0.0, 1.0)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (valid for rotations < 45 deg)."""
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def find_markers(img: np.ndarray, work_size: int = 1200):
    """Return (corners[4,2] ordered TL,TR,BR,BL in original pixel coords,
    debug dict). Raises MarkerNotFound."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    f = work_size / max(h, w)
    small = cv2.resize(gray, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else gray.copy()
    f = min(f, 1.0)
    sh, sw = small.shape

    small = cv2.GaussianBlur(small, (5, 5), 0)
    norm = normalize_illumination(small, int(0.07 * max(sh, sw)))
    binary = (norm < 0.45).astype(np.uint8) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (0.012 * max(sh, sw)) ** 2
    max_area = (0.12 * max(sh, sw)) ** 2
    cands = []
    for c in contours:
        a = cv2.contourArea(c)
        if not (min_area < a < max_area):
            continue
        hull = cv2.convexHull(c)
        solidity = a / max(cv2.contourArea(hull), 1e-6)
        # A projected square stays a convex 4-gon; a disk (filled bubble) needs 5+ vertices
        # at this tolerance, so filled bubbles are rejected here.
        approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
        if len(approx) != 4 or solidity < 0.9:
            continue
        quad_fill = a / max(cv2.contourArea(approx), 1e-6)
        sides = np.linalg.norm(approx[:, 0] - np.roll(approx[:, 0], 1, axis=0), axis=1)
        if quad_fill > 0.88 and sides.max() / max(sides.min(), 1e-6) < 2.0:
            m = cv2.moments(c)
            cands.append((a, m["m10"] / m["m00"], m["m01"] / m["m00"]))

    if len(cands) < 4:
        raise MarkerNotFound(f"only {len(cands)} marker candidates found")

    cands.sort(reverse=True)
    cands = cands[:12]
    quads = []
    ref_w = L.MARKER_CENTERS[1, 0] - L.MARKER_CENTERS[0, 0]
    ref_h = L.MARKER_CENTERS[3, 1] - L.MARKER_CENTERS[0, 1]
    for combo in combinations(cands, 4):
        areas = [c[0] for c in combo]
        if max(areas) / min(areas) > 3.0:          # markers should be similar size
            continue
        pts = _order_corners(np.array([[c[1], c[2]] for c in combo], np.float32))
        if len({tuple(p) for p in pts.tolist()}) < 4 or not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
            continue
        # geometry must match the template: quad aspect and marker size relative to the quad
        wq = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
        hq = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
        if not (0.7 < (hq / wq) / (ref_h / ref_w) < 1.4):
            continue
        side_ratio = np.sqrt(np.mean(areas)) / (wq * L.MARKER_SIZE / ref_w)
        if not (0.6 < side_ratio < 1.6):
            continue
        qa = cv2.contourArea(pts)
        if qa >= 0.08 * sh * sw:
            quads.append((qa, pts))
    if not quads:
        raise MarkerNotFound("no plausible quadrilateral of markers")

    # Largest plausible quad first; the caller verifies each against the
    # printed bubble grid and falls back to the next one if it does not fit.
    quads.sort(key=lambda t: -t[0])
    ranked = [q[1] / f for q in quads[:MAX_QUADS]]
    return ranked[0], {"binary": binary, "norm": norm, "scale": f,
                       "n_candidates": len(cands), "alternatives": ranked[1:]}


def rectify(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Warp so the marker centers land on their template positions."""
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), L.MARKER_CENTERS)
    return cv2.warpPerspective(img, H, (L.SHEET_W, L.SHEET_H),
                               flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
