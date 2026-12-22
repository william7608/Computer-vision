"""Locate bubbles on the rectified sheet, measure how filled each one is,
and turn the measurements into per-question decisions."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import layout as L
from .rectify import normalize_illumination

# Decision thresholds on the inner-disk measurements (see README).
INK_LEVEL = 0.5        # a pixel is "ink" if it is < 50% of local paper brightness
FILLED_INK = 0.45      # >= 45% of the inner disk is ink  -> filled
FAINT_INK = 0.15       # some ink but not enough          -> faint / partial
FAINT_DARK = 0.22      # or mean darkness this high       -> faint (light pencil)
INNER_R = 0.72         # measure inside 72% of the radius, away from the printed ring

STATUS_OK, STATUS_BLANK, STATUS_MULTI, STATUS_REVIEW = "OK", "BLANK", "MULTI", "REVIEW"


@dataclass
class Decision:
    status: str                 # OK | BLANK | MULTI | REVIEW
    choice: str | None          # selected option when OK, else None
    ink: list = field(default_factory=list)       # per option ink ratio
    dark: list = field(default_factory=list)      # per option mean darkness
    marked: list = field(default_factory=list)    # options considered filled
    faint: list = field(default_factory=list)     # options with faint marks


def prepare(rect_bgr: np.ndarray):
    """Return (gray, norm, binary) for a rectified sheet."""
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY) if rect_bgr.ndim == 3 else rect_bgr
    norm = normalize_illumination(gray, 4 * L.BUBBLE_R + 9)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)          # suppress sensor/JPEG noise
    binary = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 51, 6)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,   # reconnect broken rings
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return gray, norm, binary


def detect_bubble_contours(binary: np.ndarray) -> np.ndarray:
    """Find circular contours of bubble size (printed rings or filled disks)."""
    # RETR_LIST, not EXTERNAL: the ID bubbles sit inside the ID-block frame
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    r_min, r_max = 0.7 * L.BUBBLE_R, 1.45 * L.BUBBLE_R
    centers = []
    for c in contours:
        a = cv2.contourArea(c)
        p = cv2.arcLength(c, True)
        if p == 0:
            continue
        r_eq = np.sqrt(a / np.pi)
        circ = 4 * np.pi * a / (p * p)
        if r_min <= r_eq <= r_max and circ > 0.7:
            m = cv2.moments(c)
            centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return np.array(centers, np.float32).reshape(-1, 2)


def snap_to_detected(expected: np.ndarray, detected: np.ndarray, tol: float = 0.6 * L.BUBBLE_R):
    """Move each expected center onto the nearest detected bubble contour.
    Unmatched centers get the median offset of the matched ones, which
    corrects small residual homography errors. Returns (refined, n_matched)."""
    flat = expected.reshape(-1, 2)
    if len(detected) == 0:
        return expected.copy(), 0
    d = np.linalg.norm(flat[:, None, :] - detected[None, :, :], axis=2)
    j = d.argmin(axis=1)
    ok = d[np.arange(len(flat)), j] < tol
    refined = flat.copy()
    refined[ok] = detected[j[ok]]
    if ok.any():
        refined[~ok] += np.median(detected[j[ok]] - flat[ok], axis=0)
    return refined.reshape(expected.shape), int(ok.sum())


_DISK_CACHE = {}


def _disk_offsets(r: float):
    key = round(r, 2)
    if key not in _DISK_CACHE:
        ri = int(np.ceil(r))
        yy, xx = np.mgrid[-ri:ri + 1, -ri:ri + 1]
        m = xx ** 2 + yy ** 2 <= r * r
        _DISK_CACHE[key] = (yy[m], xx[m])
    return _DISK_CACHE[key]


def measure(norm: np.ndarray, centers: np.ndarray):
    """Return (ink_ratio, darkness) arrays with the shape of centers[..., 0]."""
    dy, dx = _disk_offsets(INNER_R * L.BUBBLE_R)
    flat = centers.reshape(-1, 2)
    h, w = norm.shape
    ink = np.zeros(len(flat), np.float32)
    dark = np.zeros(len(flat), np.float32)
    for i, (cx, cy) in enumerate(flat):
        ys = np.clip(np.round(cy).astype(int) + dy, 0, h - 1)
        xs = np.clip(np.round(cx).astype(int) + dx, 0, w - 1)
        v = norm[ys, xs]
        ink[i] = (v < INK_LEVEL).mean()
        dark[i] = (1.0 - v).mean()
    shape = centers.shape[:-1]
    return ink.reshape(shape), dark.reshape(shape)


def decide(ink_row, dark_row, labels) -> Decision:
    """Turn one row of bubble measurements into a decision.

    Policy (never silently mis-grade):
      - 2+ filled bubbles          -> MULTI  (scored 0, listed)
      - exactly 1 filled, no faint -> OK
      - any faint / partial mark   -> REVIEW (sent to a human)
      - nothing                    -> BLANK
    """
    filled = [labels[i] for i, v in enumerate(ink_row) if v >= FILLED_INK]
    faint = [labels[i] for i, (v, dk) in enumerate(zip(ink_row, dark_row))
             if v < FILLED_INK and (v >= FAINT_INK or dk >= FAINT_DARK)]
    common = dict(ink=[round(float(v), 3) for v in ink_row],
                  dark=[round(float(v), 3) for v in dark_row],
                  marked=filled, faint=faint)
    if len(filled) >= 2:
        return Decision(STATUS_MULTI, None, **common)
    if len(filled) == 1 and not faint:
        return Decision(STATUS_OK, filled[0], **common)
    if faint:
        return Decision(STATUS_REVIEW, None, **common)
    return Decision(STATUS_BLANK, None, **common)


def read_sheet(rect_bgr: np.ndarray):
    """Full read of a rectified sheet.

    Returns dict with answers (list[Decision]), student_id (str, '?' for
    unreadable digits), id_decisions, centers and diagnostics."""
    gray, norm, binary = prepare(rect_bgr)
    detected = detect_bubble_contours(binary)

    q_exp = L.question_bubble_centers()
    id_exp = L.id_bubble_centers()
    q_c, q_hit = snap_to_detected(q_exp, detected)
    id_c, id_hit = snap_to_detected(id_exp, detected)

    q_ink, q_dark = measure(norm, q_c)
    id_ink, id_dark = measure(norm, id_c)

    answers = [decide(q_ink[q], q_dark[q], L.OPTIONS) for q in range(L.NUM_QUESTIONS)]
    digits = "0123456789"
    id_dec = [decide(id_ink[d], id_dark[d], digits) for d in range(L.ID_DIGITS)]
    student_id = "".join(d.choice if d.status == STATUS_OK else "?" for d in id_dec)

    n_total = q_exp.size // 2 + id_exp.size // 2
    return {
        "answers": answers,
        "student_id": student_id,
        "id_decisions": id_dec,
        "q_centers": q_c,
        "id_centers": id_c,
        "bubbles_matched": q_hit + id_hit,
        "bubbles_total": n_total,
        "norm": norm,
        "binary": binary,
    }
