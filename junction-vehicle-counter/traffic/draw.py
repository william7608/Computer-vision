"""Overlay: boxes, trails, counting lines and the table of counts."""
import cv2
import numpy as np

from .classifier import CLASSES, is_vehicle, label

COLORS = {"car": (235, 170, 60), "van": (90, 200, 120), "bus": (60, 130, 245), "truck": (200, 90, 200), None: (200, 200, 200)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def overlay(frame, monitor, flash=()):
    """flash: names of lines crossed a moment ago; they are drawn thicker."""
    img = frame.copy()
    for t in monitor.tracks:
        if not t.confirmed or t.missed > 2 or not is_vehicle(t):
            continue
        kind = label(t)
        c = COLORS[kind]
        x0, y0, x1, y1 = t.box.astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 2, cv2.LINE_AA)
        cv2.polylines(img, [np.int32(t.path[-25:]).reshape(-1, 1, 2)], False, c, 2, cv2.LINE_AA)
        if kind and x1 - x0 > 34:
            cv2.rectangle(img, (x0, y0 - 17), (x0 + 11 * len(kind) + 6, y0), c, -1)
            cv2.putText(img, kind, (x0 + 3, y0 - 4), FONT, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    for name, a, b in monitor.counter.lines:
        on = name in flash
        cv2.line(img, tuple(a.astype(int).tolist()), tuple(b.astype(int).tolist()), (80, 255, 255) if on else (60, 60, 240), 6 if on else 3, cv2.LINE_AA)
    return table(img, monitor.tally())


def table(img, tally):
    cols = CLASSES[:4]
    w, h = 130 + 58 * (len(cols) + 1), 30 + 24 * len(tally)
    img[8:8 + h, 8:8 + w] = (img[8:8 + h, 8:8 + w] * 0.25).astype(np.uint8)
    put = lambda s, x, y, c=(255, 255, 255): cv2.putText(img, s, (x, y), FONT, 0.5, c, 1, cv2.LINE_AA)
    for k, c in enumerate(cols):
        put(c, 140 + 58 * k, 28, COLORS[c])
    put("all", 140 + 58 * len(cols), 28)
    for r, (name, n) in enumerate(tally.items()):
        y = 52 + 24 * r
        put(name, 18, y)
        for k, c in enumerate(cols):
            put(str(n[c]), 140 + 58 * k, y)
        put(str(sum(n.values())), 140 + 58 * len(cols), y)
    return img
