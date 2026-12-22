"""Classical preprocessing: binarisation and connected components grouped into letters."""
import cv2
import numpy as np

SIZE = 32


def binarize(gray):
    """Ink = 255 on 0. Division by the estimated paper removes shadows before Otsu."""
    k = max(15, min(gray.shape[:2]) // 3) | 1
    paper = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), min(k, 99))
    flat = cv2.divide(gray, paper, scale=255)
    flat = cv2.GaussianBlur(flat, (3, 3), 0)
    t, ink = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if t > 235:                     # almost uniform page: Otsu would split the paper noise
        ink = np.where(flat < 200, 255, 0).astype(np.uint8)
    return ink


def segment(ink):
    """Boxes (x0, y0, x1, y1) of letters from right to left.

    Arabic letters are often several components: a body plus one to three dots or a
    hamza. Large components are bodies. Every small one joins the body it overlaps
    horizontally, or the nearest one if it overlaps none.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    comp = [(x, y, x + w, y + h, a) for x, y, w, h, a in stats[1:] if a >= 4]
    if not comp:
        return []
    size = np.array([max(c[2] - c[0], c[3] - c[1]) for c in comp])
    ref = np.percentile(size, 80)
    body = [list(c[:4]) for c, s in zip(comp, size) if s > 0.42 * ref]
    small = [c for c, s in zip(comp, size) if s <= 0.42 * ref]
    # two bodies on top of each other (the stroke of kaf, a broken letter) are one letter
    body.sort(key=lambda b: b[0])
    merged = [body[0]]
    for b in body[1:]:
        m = merged[-1]
        inter = min(m[2], b[2]) - max(m[0], b[0])
        if inter > 0.6 * min(m[2] - m[0], b[2] - b[0]):
            merged[-1] = [min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])]
        else:
            merged.append(b)
    bodies = [tuple(m) for m in merged]
    out = [list(m) for m in merged]
    for x0, y0, x1, y1, _ in small:
        def gap(b):
            inter = min(b[2], x1) - max(b[0], x0)
            dx = -min(1.0, inter / (x1 - x0)) * 10 if inter > 0 else -inter
            dy = max(b[1] - y1, y0 - b[3], 0)
            return dx + 0.3 * dy
        k = min(range(len(bodies)), key=lambda i: gap(bodies[i]))
        if gap(bodies[k]) > 0.6 * ref:
            continue                # far from everything: a speck, not a dot
        o = out[k]
        out[k] = [min(o[0], x0), min(o[1], y0), max(o[2], x1), max(o[3], y1)]
    return sorted((tuple(o) for o in out), key=lambda b: -(b[0] + b[2]))


def normalise(ink, box=None):
    """Crop to the ink, scale the longer side to 24 px and centre it in 32 x 32."""
    if box is not None:
        ink = ink[box[1]:box[3], box[0]:box[2]]
    ys, xs = np.nonzero(ink > 60)
    if len(ys) == 0:
        return np.zeros((SIZE, SIZE), np.uint8)
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = 24 / max(crop.shape)
    w, h = max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))
    crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.zeros((SIZE, SIZE), np.uint8)
    y, x = (SIZE - h) // 2, (SIZE - w) // 2
    out[y:y + h, x:x + w] = crop
    return out
