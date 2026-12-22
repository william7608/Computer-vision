"""Synthetic "phone photos" of filled answer sheets with exact ground truth.

Used to measure accuracy and robustness reproducibly. Every hard case the
grader must handle is generated on purpose: blank answers, double marks,
faint pencil, half-filled bubbles and erased-then-changed answers, under
perspective, rotation, uneven light, shadows, blur, noise and JPEG.
"""
import cv2
import numpy as np

from . import layout as L
from .template import render_template

RENDER_SCALE = 2.0

# mark type -> (probability, expected grader status)
MARK_TYPES = {
    "single":  (0.84, "OK"),
    "erased":  (0.04, "OK"),      # cleanly erased old answer + new dark mark
    "blank":   (0.04, "BLANK"),
    "multi":   (0.03, "MULTI"),
    "faint":   (0.03, "REVIEW"),  # light pencil only
    "partial": (0.02, "REVIEW"),  # bubble only partly filled
}

DIFFICULTY = {
    #          rot  persp  light_min shadow_p blur        noise      jpeg       fill        photo_wh
    "easy":   (4,   0.015, 0.85,     0.0,     (0.0, 0.6), (2, 4),    (85, 95), (0.80, 0.92), (1200, 1600)),
    "medium": (10,  0.04,  0.65,     0.4,     (0.4, 1.1), (3, 6),    (70, 90), (0.72, 0.88), (1200, 1600)),
    "hard":   (18,  0.07,  0.45,     0.8,     (0.8, 1.6), (5, 9),    (55, 75), (0.65, 0.85), (900, 1200)),
}


def _mark(page, center, rng, level, coverage=None):
    """Paint a pen/pencil mark into the grayscale page (in place)."""
    s = RENDER_SCALE
    r = L.BUBBLE_R * s
    cx, cy = center[0] * s, center[1] * s
    pad = int(r * 2)
    x0, y0 = int(cx) - pad, int(cy) - pad
    size = 2 * pad + 1
    mask = np.zeros((size, size), np.float32)
    off = rng.uniform(-0.12, 0.12, 2) * r
    axes = (int(r * rng.uniform(0.85, 1.05)), int(r * rng.uniform(0.85, 1.05)))
    ctr = (int(cx - x0 + off[0]), int(cy - y0 + off[1]))
    cv2.ellipse(mask, ctr, axes, rng.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA)
    if coverage is not None:                       # keep one side of a chord
        th = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        u = (xx - (cx - x0)) * np.cos(th) + (yy - (cy - y0)) * np.sin(th)
        mask *= (u < coverage * r)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.8)
    tex = level + rng.normal(0, 10, (size, size)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 0.7)
    roi = page[y0:y0 + size, x0:x0 + size].astype(np.float32)
    ink = roi * (1 - mask) + np.minimum(roi, tex) * mask
    page[y0:y0 + size, x0:x0 + size] = np.clip(ink, 0, 255).astype(np.uint8)


def _sample_mark_type(rng):
    names = list(MARK_TYPES)
    p = np.array([MARK_TYPES[n][0] for n in names])
    return names[rng.choice(len(names), p=p / p.sum())]


def fill_sheet(rng, intended, student_id):
    """Render a filled sheet.

    intended: list of letters the student means to answer (one per question).
    Returns (page_gray, ground_truth_answers) where each GT entry is
    {"status": OK|BLANK|MULTI|REVIEW, "choice": letter|None, "type": str}.
    """
    page = render_template(RENDER_SCALE)
    page = np.minimum(page, 252).astype(np.uint8)   # paper is never pure white
    qc = L.question_bubble_centers()
    gt = []
    for q, letter in enumerate(intended):
        t = _sample_mark_type(rng)
        oi = L.OPTIONS.index(letter)
        others = [i for i in range(len(L.OPTIONS)) if i != oi]
        dark = rng.uniform(25, 90)
        if t == "single":
            _mark(page, qc[q, oi], rng, dark)
        elif t == "erased":
            _mark(page, qc[q, rng.choice(others)], rng, rng.uniform(215, 232))
            _mark(page, qc[q, oi], rng, dark)
        elif t == "multi":
            _mark(page, qc[q, oi], rng, dark)
            _mark(page, qc[q, rng.choice(others)], rng, rng.uniform(25, 90))
        elif t == "faint":
            _mark(page, qc[q, oi], rng, rng.uniform(150, 178))
        elif t == "partial":
            _mark(page, qc[q, oi], rng, dark, coverage=rng.uniform(-0.35, -0.1))
        status = MARK_TYPES[t][1]
        gt.append({"status": status, "choice": letter if status == "OK" else None, "type": t})

    idc = L.id_bubble_centers()
    for d, ch in enumerate(student_id):
        _mark(page, idc[d, int(ch)], rng, rng.uniform(25, 90))
    return page, gt


def _background(rng, w, h):
    base = rng.uniform(40, 170, 3)
    noise = rng.normal(0, 1, (h // 8 + 1, w // 64 + 1)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)       # wood-like streaks
    fine = rng.normal(0, 6, (h, w)).astype(np.float32)
    bg = base[None, None, :] + (noise * 14 + fine)[..., None]
    return np.clip(bg, 0, 255).astype(np.float32)


def photograph(page_gray, rng, difficulty="medium"):
    """Simulate a phone photo of a page. Returns (bgr_uint8, marker_corners_gt)."""
    rot, persp, lmin, shadow_p, blur, noise, jpeg, fill, (W, H) = DIFFICULTY[difficulty]
    ph, pw = page_gray.shape
    tint = np.array([rng.uniform(0.90, 0.97), rng.uniform(0.95, 1.0), 1.0], np.float32)  # warm paper
    page = page_gray.astype(np.float32)[..., None] * tint[None, None, :]

    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    for _ in range(100):
        sc = rng.uniform(*fill) * H / ph
        hw, hh = pw * sc / 2, ph * sc / 2
        a = np.deg2rad(rng.uniform(-rot, rot))
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        ctr = np.array([W / 2, H / 2]) + rng.uniform(-0.06, 0.06, 2) * (W, H)
        dst = (np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]) @ R.T) + ctr
        dst += rng.uniform(-persp, persp, (4, 2)) * (W, H)
        if dst[:, 0].min() > 5 and dst[:, 1].min() > 5 and dst[:, 0].max() < W - 5 and dst[:, 1].max() < H - 5:
            break
    dst = dst.astype(np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(page, Hm, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((ph, pw), np.float32), Hm, (W, H))[..., None]
    img = _background(rng, W, H) * (1 - mask) + warped * mask

    # uneven light: linear gradient + optional soft shadow
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = rng.normal(0, 1, 2)
    field = (xx / W - 0.5) * g[0] + (yy / H - 0.5) * g[1]
    field = (field - field.min()) / max(np.ptp(field), 1e-6)
    light = lmin + (1 - lmin) * field
    if rng.random() < shadow_p:
        sh = np.zeros((H, W), np.float32)
        c = (int(rng.uniform(0, W)), int(rng.uniform(0, H)))
        ax = (int(rng.uniform(0.2, 0.5) * W), int(rng.uniform(0.15, 0.4) * H))
        cv2.ellipse(sh, c, ax, rng.uniform(0, 180), 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 0.06 * W)
        light *= 1 - rng.uniform(0.25, 0.45) * sh
    img *= light[..., None]

    sigma = rng.uniform(*blur)
    if sigma > 0.1:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += rng.normal(0, rng.uniform(*noise), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(*jpeg))])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    markers = cv2.perspectiveTransform((L.MARKER_CENTERS * RENDER_SCALE).reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return img, markers


def simulate_class(rng, key, n_students, miskeyed=None):
    """Item-response style simulation: P(correct) = sigmoid(ability - difficulty).

    miskeyed: optional 0-based question index where most strong students
    pick a different 'true' answer than the key, so item analysis can catch
    a wrong key."""
    nq = len(key)
    diff = rng.normal(0, 1.1, nq)
    abilities = rng.normal(0.6, 1.0, n_students)
    out = []
    for th in abilities:
        ans = []
        for q, k in enumerate(key):
            truth = k
            if miskeyed is not None and q == miskeyed:
                truth = L.OPTIONS[(L.OPTIONS.index(k) + 1) % len(L.OPTIONS)]
            p = 1 / (1 + np.exp(-(th - diff[q])))
            if rng.random() < p:
                ans.append(truth)
            else:
                ans.append(rng.choice([o for o in L.OPTIONS if o != truth]))
        out.append(ans)
    return out
