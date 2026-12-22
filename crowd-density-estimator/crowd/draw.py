"""Heat map, level colours and the count-over-time chart."""
import cv2
import numpy as np

from .levels import LEVELS, level_map

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = np.array([(90, 180, 80), (40, 190, 245), (50, 50, 225)], np.uint8)        # BGR: green, amber, red


def _scale_to(m, img, interpolation=cv2.INTER_CUBIC):
    """Cells to pixels, without the padding at the right and bottom."""
    big = cv2.resize(m.astype(np.float32), (m.shape[1] * 8, m.shape[0] * 8), interpolation=interpolation)
    return big[:img.shape[0], :img.shape[1]]


def heat(img, density, top=None):
    """Density as a transparent colour map."""
    d = np.maximum(_scale_to(cv2.GaussianBlur(density, (0, 0), 1.2), img), 0)
    v = np.clip(d / (top or max(np.percentile(d, 99.5), 1e-3)), 0, 1)
    color = cv2.applyColorMap(np.uint8(v * 255), cv2.COLORMAP_JET)
    a = np.clip(v * 2.2, 0, 0.6)[..., None]
    return np.uint8(img * (1 - a) + color * a)


def levels(img, per_m2, limits, floor=0.25):
    """Green, amber or red wherever there are people."""
    m = _scale_to(per_m2, img, cv2.INTER_LINEAR)
    a = np.where(m > floor, 0.45, 0)[..., None]
    return np.uint8(img * (1 - a) + COLORS[level_map(m, limits)] * a)


def banner(img, text, level=None):
    bar = np.full((36, img.shape[1], 3), 35, np.uint8)
    x = 12
    if level is not None:
        cv2.circle(bar, (20, 18), 9, COLORS[level].tolist(), -1, cv2.LINE_AA)
        text, x = f"{LEVELS[level].upper()}   {text}", 38
    cv2.putText(bar, text, (x, 24), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def chart(times, counts, alarms, size, t_max, c_max, title="people in view over time, red = growth alarm"):
    """Count over time; alarm periods in red."""
    w, h = size
    img = np.full((h, w, 3), 250, np.uint8)
    X = lambda t: int(44 + (w - 56) * t / max(t_max, 1e-6))
    Y = lambda c: int(h - 24 - (h - 40) * c / max(c_max, 1))
    for v in np.linspace(0, c_max, 4):
        cv2.line(img, (44, Y(v)), (w - 12, Y(v)), (225, 225, 225), 1)
        cv2.putText(img, f"{v:.0f}", (8, Y(v) + 4), FONT, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    for t, on in zip(times, alarms):
        if on:
            cv2.line(img, (X(t), 14), (X(t), h - 24), (205, 205, 250), 2)
    if len(times) > 1:
        cv2.polylines(img, [np.int32([(X(t), Y(c)) for t, c in zip(times, counts)]).reshape(-1, 1, 2)], False, (180, 110, 40), 1, cv2.LINE_AA)
    cv2.putText(img, title, (44, h - 7), FONT, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    return img
